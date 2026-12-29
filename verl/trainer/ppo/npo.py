# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Nesterov Policy Optimization (NPO).

Per response token, with sampler ``mu``, policy ``pi`` and anchor ``phi``:

    h    = log(pi / phi)(a) + KL(mu || pi) - KL(mu || phi)
    loss = -A * h + Var_{v ~ mu}[log(pi / phi)(v)] / 2            (mean over response tokens)

The KL terms and the variance are taken on the sampler's recorded partition of the vocabulary: its
top-k tokens (``rollout.topk_log_probs``) plus one bucket for the rest. A slow FP32 average ``m``
of the local parameter shards is kept on CPU and updated after every finite optimizer step of
``theta``; before each batch's anchor forward, the actor's weights are temporarily swapped to the
Nesterov lookahead anchor ``phi`` so policy and anchor run through the exact same forward path:

    m   <- beta * m + (1 - beta) * theta
    phi <- alpha * theta + (1 - alpha) * m

Select it with ``actor_rollout_ref.actor.policy_loss.loss_mode=npo``; see docs/algo/npo.md.
"""

import math
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from verl.trainer.ppo.core_algos import agg_loss
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.workers.engine.fsdp.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

# Rows per chunk of the full-vocabulary workspace; it is recomputed in backward instead of stored.
CHUNK_SIZE = 256


def _local_shard(param: torch.nn.Parameter) -> torch.Tensor:
    """Local tensor backing ``param`` (the rank's shard for DTensor/FSDP2, or ``param.data``)."""
    data = param.data
    return getattr(data, "_local_tensor", data)


@torch.no_grad()
def init_slow_average(policy: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot the initial policy shards into CPU FP32 as ``m_0 = theta_0``."""
    return {
        name: _local_shard(param).detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, param in policy.named_parameters()
    }


@torch.no_grad()
def update_slow_average(policy: torch.nn.Module, slow: dict[str, torch.Tensor], beta: float) -> None:
    """Advance the CPU FP32 slow average ``m <- beta * m + (1 - beta) * theta`` after an optimizer step."""
    for name, param in policy.named_parameters():
        theta = _local_shard(param).detach().to(device="cpu", dtype=torch.float32)
        if name not in slow:
            slow[name] = theta.clone()
        slow[name].mul_(beta).add_(theta, alpha=1.0 - beta)


def _reshard_fsdp2(module: torch.nn.Module) -> None:
    """Reshard every FSDP2 submodule so all parameters are back in their sharded local layout."""
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        return
    for sub in module.modules():
        if isinstance(sub, FSDPModule):
            sub.reshard()


def _gather_errors(error: str | None) -> list[str]:
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        return [err for err in errors if err is not None]
    return [error] if error is not None else []


def save_slow_average(slow: dict[str, torch.Tensor], local_path: str, rank: int) -> None:
    """Atomically write every rank's FP32 slow-average shard; abort cleanly without partial overwrites."""
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    tmp_path = f"{path}.tmp"
    error = None
    try:
        os.makedirs(local_path, exist_ok=True)
        torch.save(slow, tmp_path)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    failed = _gather_errors(error)
    if failed:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError("Failed to save NPO slow average: " + "; ".join(failed))
    replace_error = None
    try:
        os.replace(tmp_path, path)
    except Exception as exc:
        replace_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    replace_failed = _gather_errors(replace_error)
    if replace_failed:
        raise RuntimeError("Failed to publish NPO slow average: " + "; ".join(replace_failed))


def load_slow_average(policy: torch.nn.Module, local_path: str, rank: int) -> dict[str, torch.Tensor] | None:
    """Load and validate this rank's slow-average shard, or return None if every rank lacks one.

    Raises RuntimeError on partial presence (some ranks missing a shard) or key/shape/dtype mismatch.
    """
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    exists = os.path.exists(path)
    if dist.is_available() and dist.is_initialized():
        flags = [None] * dist.get_world_size()
        dist.all_gather_object(flags, exists)
        if any(flags) and not all(flags):
            missing = [r for r, ok in enumerate(flags) if not ok]
            raise RuntimeError(f"Incomplete NPO slow-average checkpoint in {local_path!r}: missing ranks {missing}.")
    if not exists:
        return None
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name: _local_shard(param).shape for name, param in policy.named_parameters()}
    if not isinstance(loaded, dict) or set(loaded.keys()) != set(expected.keys()):
        raise RuntimeError(f"NPO slow-average keys in {path!r} do not match the policy parameters.")
    for name, shape in expected.items():
        tensor = loaded[name]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.shape != shape:
            raise RuntimeError(
                f"NPO slow-average mismatch for {name} in {path!r}: "
                f"expected FP32 {shape}, got {getattr(tensor, 'dtype', type(tensor))} {getattr(tensor, 'shape', None)}."
            )
    return loaded


@contextmanager
def anchor_weights(policy: torch.nn.Module, slow: dict[str, torch.Tensor], alpha: float):
    """Temporarily replace ``policy``'s local shards with ``phi = alpha * theta + (1 - alpha) * m``."""
    saved: dict[str, torch.Tensor] = {}
    _reshard_fsdp2(policy)
    try:
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if name not in slow:
                    continue
                local = _local_shard(param)
                if local.shape != slow[name].shape:
                    raise RuntimeError(
                        f"NPO anchor shard shape mismatch on {name}: expected {slow[name].shape}, got {local.shape}."
                    )
                saved[name] = local.detach().to(device="cpu", copy=True)
                theta_fp32 = saved[name].to(dtype=torch.float32)
                phi = slow[name].mul(1.0 - alpha).add(theta_fp32, alpha=alpha)
                local.copy_(phi.to(dtype=local.dtype))
        yield
    finally:
        _reshard_fsdp2(policy)
        with torch.no_grad():
            for name, param in policy.named_parameters():
                if name in saved:
                    local = _local_shard(param)
                    if local.shape != saved[name].shape:
                        raise RuntimeError(
                            f"NPO restore shape mismatch on {name}: expected {saved[name].shape}, got {local.shape}."
                        )
                    local.copy_(saved[name])


def validate_no_dropout(module: torch.nn.Module) -> None:
    """The policy (train mode) and the anchor (eval mode) must be the same function of their weights."""
    for path, child in module.named_modules():
        if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
            raise ValueError(f"NPO requires zero dropout: {path}.p={child.p}.")
        for name, value in vars(child).items():  # functional dropout driven by a numeric attribute
            if "dropout" in name and isinstance(value, float | int) and value != 0:
                raise ValueError(f"NPO requires zero dropout: {path}.{name}={value}.")


def _partition_stats(logits, ids, log_mu, mu_tail, sampled_ids, anchor_head=None, anchor_tail=None):
    """Statistics of one chunk of rows on the partition {head tokens, tail bucket} of the sampler.

    The full-vocabulary workspace is FP32 (or wider); the reductions are accumulated in FP64. The
    tail of the model is a logsumexp over its tail logits, so that a small tail is not lost.
    """
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    work = work - work.max(-1, keepdim=True).values.detach()
    log_z = work.logsumexp(-1).double()
    head = work.gather(-1, ids).double() - log_z.unsqueeze(-1)
    sampled = work.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1).double() - log_z
    has_tail = mu_tail > 0
    if ids.shape[-1] == work.shape[-1]:  # the head is the whole vocabulary: no tail
        log_tail = torch.zeros_like(log_z)
    else:
        # Rows with zero sampler tail mass do not use the tail; give them finite dummy logits
        # before logsumexp so all-(-inf) tail logits cannot produce NaN gradients in backward.
        tail_work = torch.where(has_tail.unsqueeze(-1), work.scatter(-1, ids, float("-inf")), 0.0)
        log_tail = torch.where(has_tail, tail_work.logsumexp(-1).double() - log_z, 0.0)

    w_head, w_tail = log_mu.exp(), mu_tail
    has_head = w_head > 0
    # KL(mu || model); categories without sampler mass contribute zero
    kl = (w_head * torch.where(has_head, log_mu - head, 0.0)).sum(-1)
    kl = kl + w_tail * torch.where(has_tail, w_tail.clamp_min(torch.finfo(torch.float64).tiny).log() - log_tail, 0.0)
    if anchor_head is None:
        return sampled, kl, head.float(), log_tail.float()

    # Var_{v ~ mu}[log model(v) - log anchor(v)]
    d_head = torch.where(has_head, head - anchor_head.double(), 0.0)
    d_tail = torch.where(has_tail, log_tail - anchor_tail.double(), 0.0)
    mean = (w_head * d_head).sum(-1) + w_tail * d_tail
    var = (w_head * torch.where(has_head, d_head - mean.unsqueeze(-1), 0.0).square()).sum(-1)
    var = var + w_tail * torch.where(has_tail, d_tail - mean, 0.0).square()
    return sampled, kl, var


def partition_statistics(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    sampled_ids: torch.Tensor,
    support_complete: torch.Tensor | None = None,
    anchor_head_log_probs: torch.Tensor | None = None,
    anchor_tail_log_prob: torch.Tensor | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, torch.Tensor]:
    """Sampled-token log-probability, KL to the sampler and NPO variance of a model, per row.

    Args:
        logits: Model logits, shape (N, V), with or without gradient.
        topk_ids: Sampler head token ids, shape (N, K), unique per row.
        topk_log_probs: Sampler log-probabilities of ``topk_ids``, shape (N, K); -inf is allowed.
        sampled_ids: The token each row predicts, shape (N,).
        support_complete: Rows whose head holds all of the sampler's mass, shape (N,), bool.
        anchor_head_log_probs: Anchor log-probabilities of ``topk_ids``, shape (N, K).
        anchor_tail_log_prob: Anchor log-probability of the tail bucket, shape (N,).

    Returns:
        ``log_probs`` and ``kl`` (FP64, shape (N,)). With the anchor, ``var`` (FP64, shape (N,));
        without it, ``head_log_probs`` (N, K) and ``tail_log_prob`` (N,) of the model in FP32,
        which is what a later call takes as the anchor.
    """
    n, vocab = logits.shape
    if topk_ids.shape != topk_log_probs.shape or topk_ids.shape[0] != n or not 0 < topk_ids.shape[1] <= vocab:
        raise ValueError("NPO needs logits (N, V) and sampler heads (N, K) with K <= V.")
    ids, sampled_ids = topk_ids.long(), sampled_ids.long()
    log_mu = topk_log_probs.detach().double()
    log_mass = log_mu.logsumexp(-1)
    if not torch.isfinite(log_mass).all() or (log_mass > math.log1p(1e-4)).any():
        raise ValueError("The sampler head must have positive probability mass, at most one.")
    # A head that holds the whole mass is normalized (recorded FP32 probabilities sum to about one).
    whole = log_mass > 0
    if topk_ids.shape[1] == vocab:
        whole = torch.ones_like(whole)
    elif support_complete is not None:
        whole = whole | support_complete.bool()
    log_mu = log_mu - torch.where(whole, log_mass, 0.0).unsqueeze(-1)
    mu_tail = torch.where(whole, 0.0, -torch.expm1(log_mass))

    with_anchor = anchor_head_log_probs is not None
    outputs = []
    if n > 0:
        tensors = [logits, ids, log_mu, mu_tail, sampled_ids]
        if with_anchor:
            tensors += [anchor_head_log_probs.detach(), anchor_tail_log_prob.detach()]
        chunks = zip(*(t.split(chunk_size, dim=0) for t in tensors), strict=True)
        for args in chunks:
            if torch.is_grad_enabled() and logits.requires_grad:
                outputs.append(checkpoint(_partition_stats, *args, use_reentrant=False))
            else:
                outputs.append(_partition_stats(*args))
    names = ("log_probs", "kl", "var") if with_anchor else ("log_probs", "kl", "head_log_probs", "tail_log_prob")
    if not outputs:
        zero = logits.sum(-1, dtype=torch.float64) * 0
        return {
            name: zero.new_zeros((0, topk_ids.shape[1]), dtype=torch.float32)
            if name == "head_log_probs"
            else (zero.new_zeros((0,), dtype=torch.float32) if name == "tail_log_prob" else zero)
            for name in names
        }
    return {name: torch.cat(values) for name, values in zip(names, zip(*outputs, strict=True), strict=True)}


def npo_logits_processor(student_logits: torch.Tensor, data: TensorDict) -> dict[str, torch.Tensor]:
    """NPO statistics from the logits of a micro-batch, in the engine's logits-processor slot.

    For the anchor (``npo_capture`` set on the batch, a no-grad forward before the updates) it
    returns the anchor's side of the loss; for the policy, the terms that carry its gradient.

    Args:
        student_logits: Temperature-scaled logits of this sequence-parallel rank, shape (1, nnz/sp, V).
        data: Micro-batch with the sampler heads ``rollout_topk_ids`` / ``rollout_topk_log_probs``
            and, for the policy, the anchor's ``npo_ref_head_log_probs`` / ``npo_ref_tail_log_prob``.

    Returns:
        Tensors of shape (1, nnz/sp) or (1, nnz/sp, K): ``log_probs`` and either ``npo_kl`` and
        ``npo_var`` (policy) or ``npo_ref_kl``, ``npo_ref_head_log_probs`` and
        ``npo_ref_tail_log_prob`` (anchor).
    """
    if "rollout_topk_ids" not in data:
        raise RuntimeError("NPO needs the sampler's top-k log-probabilities (rollout.topk_log_probs > 0).")
    capture = tu.get_non_tensor_data(data=data, key="npo_capture", default=False)
    ids = data["rollout_topk_ids"].values().unsqueeze(0)
    log_mu = data["rollout_topk_log_probs"].values().unsqueeze(0)
    real = torch.ones(ids.shape[:2], dtype=torch.bool, device=ids.device)
    receipt = data.get("rollout_support_complete", None)
    complete = receipt.values().unsqueeze(0) if receipt is not None else torch.zeros_like(real)
    # the token a row predicts; the last row of a sequence is outside the response mask
    sampled_ids = data["input_ids"].values().roll(-1).unsqueeze(0)
    rows = [ids, log_mu, real, complete, sampled_ids]
    if not capture:
        if "npo_ref_head_log_probs" not in data:
            raise RuntimeError("NPO needs the anchor forward of this batch before the policy update.")
        rows += [
            data["npo_ref_head_log_probs"].values().unsqueeze(0),
            data["npo_ref_tail_log_prob"].values().unsqueeze(0),
        ]
    if get_ulysses_sequence_parallel_world_size() > 1:
        rows = [slice_input_tensor(row, dim=1) for row in rows]
    ids, log_mu, real, complete, sampled_ids, *anchor = (row.squeeze(0) for row in rows)
    # Rows added by the sequence-parallel padding get a uniform dummy head; the engine drops them.
    k = ids.shape[-1]
    ids = torch.where(real.unsqueeze(-1), ids, torch.arange(k, device=ids.device, dtype=ids.dtype))
    log_mu = torch.where(real.unsqueeze(-1), log_mu, -math.log(k))
    if anchor:
        anchor = [torch.where(real.unsqueeze(-1), anchor[0], -math.log(k)), torch.where(real, anchor[1], 0.0)]
    stats = partition_statistics(student_logits.squeeze(0), ids, log_mu, sampled_ids, complete | ~real, *anchor)
    if capture:
        stats = {
            "log_probs": stats["log_probs"],
            "npo_ref_kl": stats["kl"],
            "npo_ref_head_log_probs": stats["head_log_probs"],
            "npo_ref_tail_log_prob": stats["tail_log_prob"],
        }
    else:
        stats = {"log_probs": stats["log_probs"], "npo_kl": stats["kl"], "npo_var": stats["var"]}
    return {name: value.unsqueeze(0) for name, value in stats.items()}


def npo_ppo_loss(
    model_output: dict | None = None,
    data: TensorDict | None = None,
    dp_group=None,
    student_logits: torch.Tensor | None = None,
    data_format: str = "thd",
):
    """Actor loss function of NPO, used both as the logits processor and as the loss.

    Args:
        model_output: Engine outputs with ``log_probs``, ``npo_kl`` and ``npo_var`` of the policy.
        data: Micro-batch; for the loss it holds ``advantages``, ``response_mask`` and the anchor's
            ``ref_log_prob`` and ``npo_ref_kl`` of this batch.
        dp_group: Unused.
        student_logits: Logits of the micro-batch; when given, the call is the logits processor.
        data_format: "thd" only.

    Returns:
        With ``student_logits``: the dict of :func:`npo_logits_processor`. Otherwise ``(loss, metrics)``.
    """
    if student_logits is not None:
        if data_format != "thd":
            raise NotImplementedError("NPO supports the thd (remove padding) format only.")
        return npo_logits_processor(student_logits, data)
    if tu.get_non_tensor_data(data=data, key="npo_capture", default=False):
        return model_output["npo_ref_kl"].values().new_zeros(()), {}  # the anchor forward has no loss
    if "npo_var" not in model_output:
        raise RuntimeError("The NPO logits processor did not run (it needs the v1 trainer with an FSDP engine).")

    log_prob = no_padding_2_padding(model_output["log_probs"], data).double()
    kl = no_padding_2_padding(model_output["npo_kl"], data).double()
    var = no_padding_2_padding(model_output["npo_var"], data).double()
    anchor_kl = no_padding_2_padding(data["npo_ref_kl"], data).double()
    fields = data.select("response_mask", "advantages", "ref_log_prob").to_padded_tensor()
    mask = fields["response_mask"].bool()
    advantages = fields["advantages"].double()
    log_ratio = log_prob - fields["ref_log_prob"].double()

    h = log_ratio + kl - anchor_kl
    token_loss = torch.where(mask, -advantages * h + var / 2, 0.0)
    if not torch.isfinite(token_loss).all():
        raise ValueError("The NPO loss is not finite on a response token.")
    dp_size, batch_num_tokens = data["dp_size"], data["batch_num_tokens"]
    loss = agg_loss(token_loss, mask, "token-mean", dp_size=dp_size, batch_num_tokens=batch_num_tokens)

    # loss and metrics are normalized over the global mini-batch so micro-batch parts sum to the global token mean
    summed = dp_size > 1 or batch_num_tokens is not None
    metric_agg = AggregationType.SUM if summed else AggregationType.MEAN
    metrics = {"actor/pg_loss": Metric(value=loss, aggregation=metric_agg)}
    for name, value in (
        ("npo_var", var),
        ("npo_kl", kl),
        ("npo_anchor_kl", anchor_kl),
        ("npo_log_ratio", log_ratio),
        ("npo_log_ratio_abs", log_ratio.abs()),
    ):
        token_mean = agg_loss(value.detach(), mask, "token-mean", dp_size=dp_size, batch_num_tokens=batch_num_tokens)
        metrics[f"actor/{name}"] = Metric(value=token_mean, aggregation=metric_agg)
    return loss, metrics
