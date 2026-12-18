# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-ascend tests/e2e/common/rlhf/weight_transfer/
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Run the same prompt batch on cold-loaded and live-updated vLLM engines."""

import hashlib
import math
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple


class Reference(NamedTuple):
    generation: list
    weights: dict


class WeightInspector:
    """Run on each vLLM worker after sharding, packing and weight postprocessing."""

    def weight_digests(self, *, scales_only=False):
        import torch

        model = self.get_model()
        tensors = model.state_dict()
        if scales_only:
            # Dummy initialization randomizes these runtime buffers. The BF16
            # checkpoints never supply them. Keep aliases from the state dict.
            scales = {"_k_scale", "_v_scale", "_q_scale", "_prob_scale"}
            tensors = {
                name: buf
                for name, buf in model.named_buffers(remove_duplicate=False)
                if name in tensors
                and name.rsplit(".", 1)[-1] in scales
                and buf.ndim == 0
                and buf.dtype == torch.float32
            }

        # Read the full logical contents, including fused experts never routed to
        # by our prompts. Only small per-tensor fingerprints cross the RPC boundary.
        digests = {}
        for name, tensor in tensors.items():
            data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digests[name] = (str(tensor.dtype), list(tensor.shape), hashlib.sha256(data.numpy()).hexdigest())
        return self.rank, digests


class OfflineWeightSyncClient:
    """Adapt vLLM's offline LLM request envelopes to its VLLMWeightSyncClient protocol."""

    def __init__(self, llm, *, total_workers: int):
        self.llm = llm
        self.total_workers = total_workers

    def init_weight_transfer_engine(self, init_info):
        self.llm.init_weight_transfer_engine({"init_info": init_info})

    def start_weight_update(self):
        self.llm.start_weight_update()

    def update_weights(self, update_info):
        self.llm.update_weights({"update_info": update_info})

    def finish_weight_update(self, weight_version=None):
        self.llm.finish_weight_update(weight_version)

    def shutdown_weight_transfer_engine(self):
        self.llm.shutdown_weight_transfer_engine()


@contextmanager
def rollout(
    path: Path, *, tensor_parallel_size: int, backend: str | None = None, max_model_len: int = 1024, **model_kwargs
):
    from vllm import LLM

    from verl.plugin.platform import get_platform

    # Match verl's Ascend RL defaults even on cold loads so both engines retain
    # the same parameters after weight postprocessing.
    if get_platform().device_name == "npu":
        additional_config = dict(model_kwargs.get("additional_config") or {})
        additional_config["rl_config"] = {"enabled": True, **(additional_config.get("rl_config") or {})}
        model_kwargs["additional_config"] = additional_config

    llm = LLM(
        model=str(path),
        load_format="dummy" if backend else "safetensors",
        weight_transfer_config={"backend": backend} if backend else None,
        worker_extension_cls=f"{__name__}.WeightInspector",
        skip_tokenizer_init=True,
        generation_config="vllm",
        tensor_parallel_size=tensor_parallel_size,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        enable_sleep_mode=backend in ("ipc", "npu_ipc"),
        enforce_eager=True,
        gpu_memory_utilization=0.45,
        **model_kwargs,
    )
    try:
        yield llm
    finally:
        # Ascend teardown can exceed vLLM's five-second default. Let workers
        # release shared memory before the next engine starts.
        llm.llm_engine.engine_core.shutdown(timeout=30)


def weight_snapshot(llm, tp_size, *, scales_only=False):
    results = llm.collective_rpc("weight_digests", kwargs={"scales_only": scales_only})
    ranks = dict(results)
    assert len(results) == tp_size and set(ranks) == set(range(tp_size)), "Missing or duplicate TP ranks"
    if not scales_only:
        assert all(ranks.values()), "Empty worker state dict"
    return ranks


def check_update(llm, reference, step, dummy_scales):
    expected, weights = reference
    actual = weight_snapshot(llm, len(weights))
    for rank, tensors in weights.items():
        prefix = f"Update {step}, TP rank {rank}"
        assert actual[rank].keys() == tensors.keys(), f"{prefix}: tensor names differ"
        for name, digest in tensors.items():
            if name in dummy_scales[rank]:
                assert actual[rank][name] == dummy_scales[rank][name], f"{prefix}: {name} changed from Dummy"
            else:
                assert actual[rank][name] == digest, f"{prefix}: {name} differs from cold loading"
    assert signature(llm) == expected, f"Update {step}: generation differs from cold loading"


def cold_signatures(paths: tuple[Path, Path], *, tensor_parallel_size: int, **kwargs):
    references = {}
    for path in paths:
        with rollout(path, tensor_parallel_size=tensor_parallel_size, **kwargs) as reference:
            weights = weight_snapshot(reference, tensor_parallel_size)
            expected = signature(reference)
            assert all(math.isfinite(logprob) for seq in expected for _, logprob in seq)
            references[path] = Reference(expected, weights)
    a, b = paths
    assert references[a].generation != references[b].generation, "The prompts cannot distinguish checkpoints A and B"
    return references


def signature(llm):
    from vllm import SamplingParams

    sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=1, detokenize=False)
    prompts = [{"prompt_token_ids": list(range(1, n + 1))} for n in (17, 137)]
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    assert len(outputs) == len(prompts)
    result = []
    for request in outputs:
        output = request.outputs[0]
        assert output.logprobs and len(output.token_ids) == sampling.max_tokens
        result.append(tuple((t, probs[t].logprob) for t, probs in zip(output.token_ids, output.logprobs, strict=True)))
    return result
