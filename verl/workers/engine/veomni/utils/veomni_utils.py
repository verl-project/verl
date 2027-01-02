# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import json
import os
from contextlib import contextmanager

import torch

from verl.utils.distributed.device import get_device_id, get_torch_device
from verl.workers.engine.utils import _prodshape

VL_TYPE2INDEX = {
    "minimax_m3_vl": {
        "IMAGE_INPUT_INDEX": 200025,
        "VIDEO_INPUT_INDEX": 200026,
    },
    "qwen2_5_vl": {
        "IMAGE_INPUT_INDEX": 151655,
        "VIDEO_INPUT_INDEX": 151656,
    },
    "qwen3_vl": {
        "IMAGE_INPUT_INDEX": 151655,
        "VIDEO_INPUT_INDEX": 151656,
    },
    "qwen3_vl_moe": {
        "IMAGE_INPUT_INDEX": 151655,
        "VIDEO_INPUT_INDEX": 151656,
    },
    "qwen3_5": {
        "IMAGE_INPUT_INDEX": 248056,
        "VIDEO_INPUT_INDEX": 248057,
    },
    "qwen3_5_moe": {
        "IMAGE_INPUT_INDEX": 248056,
        "VIDEO_INPUT_INDEX": 248057,
    },
    "qwen4_exp": {
        "IMAGE_INPUT_INDEX": 248056,
        "VIDEO_INPUT_INDEX": 248057,
    },
    "deepseek_v41": {
        "IMAGE_INPUT_INDEX": 129264,
        "VIDEO_INPUT_INDEX": -1,
    },
}


def load_safetensors_index(model_path: str) -> dict[str, int]:
    path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    index = {fqn: int(filename.split("-")[1]) for fqn, filename in weight_map.items()}
    return index


@contextmanager
def require_checkpoint_weights(is_value_model: bool = False):
    """Raise if VeOmni loads a checkpoint that does not provide every parameter.

    VeOmni gives such parameters random values and only logs their names at INFO level. All its
    loaders pass these names to ``post_process_after_weight_loading``, so they are taken from there.
    """
    from veomni.models.checkpoint import weights

    post_process = weights.post_process_after_weight_loading

    def checked_post_process(model, buffer_dict, parameter_names_left=None, *args, **kwargs):
        not_loaded = {model.get_parameter(name) for name in parameter_names_left or ()}
        post_process(model, buffer_dict, parameter_names_left, *args, **kwargs)
        # A tied lm_head is no longer found here: post_process replaced it with the embedding.
        # The head of a value model is new on purpose, only its backbone has to be loaded.
        required = model.base_model if is_value_model else model
        missing = [name for name, param in required.named_parameters() if param in not_loaded]
        if missing:
            raise RuntimeError(
                f"The checkpoint does not provide {len(missing)} parameters of {type(model).__name__}, which would "
                f"keep random values, e.g. {missing[:3]}. The installed VeOmni may not support the checkpoint's "
                "tensor names or format (for example a quantized release)."
            )

    weights.post_process_after_weight_loading = checked_post_process
    try:
        yield
    finally:
        weights.post_process_after_weight_loading = post_process


@torch.no_grad()
def offload_veomni_model_to_cpu(model, empty_cache: bool = True):
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

    for module in model.modules():
        state = _get_module_fsdp_state(module)
        if state is None:
            continue
        fsdp_param_group = state._fsdp_param_group

        if fsdp_param_group is None:
            continue

        fsdp_param_group._training_state = TrainingState.IDLE

    model.reshard()
    model.cpu()
    if empty_cache:
        get_torch_device().empty_cache()


@torch.no_grad()
def load_veomni_model_to_gpu(model):
    device = get_device_id()
    model.to(device)
    try:
        from veomni.distributed.fsdp2.low_precision_all_gather import reattach_low_precision_all_gather
    except ImportError:
        return
    reattach_low_precision_all_gather(model)


@torch.no_grad()
def offload_veomni_optimizer(optimizer):
    optimizers = []
    # Check if this is a MultiOptimizer (for ep and non-ep parameters when ep+fsdp2 is enabled)
    if hasattr(optimizer, "_is_multi_optimizer") and optimizer._is_multi_optimizer:
        optimizers.extend(optimizer.optimizers_dict.values())
    else:
        optimizers.append(optimizer)

    for opt in optimizers:
        if not opt.state:
            continue
        for param_group in opt.param_groups:
            for param in param_group["params"]:
                state = opt.state[param]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_veomni_optimizer(optimizer, device_id):
    optimizers = []
    # Check if this is a MultiOptimizer (for ep and non-ep parameters when ep+fsdp2 is enabled)
    if hasattr(optimizer, "_is_multi_optimizer") and optimizer._is_multi_optimizer:
        optimizers.extend(optimizer.optimizers_dict.values())
    else:
        optimizers.append(optimizer)

    for opt in optimizers:
        if not opt.state:
            continue
        for param_group in opt.param_groups:
            for param in param_group["params"]:
                state = opt.state[param]
                for key, value in state.items():
                    if isinstance(value, torch.Tensor):
                        state[key] = value.to(device_id, non_blocking=True)


def _map_moe_params_common(name, tensor, expert_id_base):
    for i in range(tensor.size(0)):
        idx = expert_id_base + i
        new_key = name.replace("mlp.experts.", f"mlp.experts.{idx}.") + ".weight"
        yield new_key, tensor[i].to(get_device_id(), non_blocking=True)


def default_moe_param_handler(name, tensor, expert_id_base):
    """Project a stacked expert tensor ``[k, ...]`` (dim 0 = a contiguous run of
    experts) onto per-expert HF-named tensors. ``expert_id_base`` is the global
    expert id of slice 0: an ep rank's local stack passes
    ``ep_rank * experts_per_rank``; an already-global stack passes ``0``."""
    if "gate_up_proj" in name:
        gate, up = tensor.chunk(2, dim=1)
        params = {
            name.replace("gate_up_proj", "gate_proj"): gate,
            name.replace("gate_up_proj", "up_proj"): up,
        }
    else:
        params = {name: tensor}

    for key, value in params.items():
        yield from _map_moe_params_common(key, value, expert_id_base)


def passthrough_moe_param_handler(name, tensor, expert_id_base):
    """Keep a fused MoE checkpoint tensor unchanged."""
    del expert_id_base
    yield name, tensor


def streamed_gpt_oss_moe_param_handler(name, tensor, expert_id_base):
    """Export GPT-OSS fused projections one global expert at a time.

    The vLLM GPT-OSS loader consumes the original checkpoint orientation and
    interleaved gate/up layout, so this handler only inserts the global expert
    id into the key and selects the corresponding row. In particular, these
    fused checkpoint keys do not have a trailing ``.weight`` component.
    """
    for local_expert_id in range(tensor.size(0)):
        expert_id = expert_id_base + local_expert_id
        expert_name = name.replace("mlp.experts.", f"mlp.experts.{expert_id}.", 1)
        yield expert_name, tensor[local_expert_id].to(get_device_id(), non_blocking=True)


# Overrides the default MoE parameter mapping per model_type. Handlers follow the
# ``default_moe_param_handler`` contract: (name, stacked_tensor, expert_id_base).
MOE_PARAM_HANDERS = {"gpt_oss": passthrough_moe_param_handler}


def get_moe_param_handler(model_type, ep_enabled):
    """Resolve the checkpoint export handler for the current MoE layout."""
    if model_type == "gpt_oss" and ep_enabled:
        return streamed_gpt_oss_moe_param_handler

    return MOE_PARAM_HANDERS.get(model_type, default_moe_param_handler)


# ---- EP delta export (veomni-specific converter machinery) ----------------
# The NaN row probe and the converter entry builder for fused expert params;
# the DTensor-generic delta pipeline lives in verl.workers.engine.utils.

NO_SLOTS_MSG = (
    "converter specs without an enumerable slot table (hf_slots) are not supported by "
    "the sender-side HF delta export; rewrite the converter as a dim-0-separable "
    "to_hf_chunk + hf_slots (see #7060)"
)


_SLOT_TABLES: dict = {}


def enumerate_hf_slots(process_func, fqn, full_shape, dtype, device=None) -> list:
    """Let the handler itself reveal its slot table: run it once per expert row
    on a zero dummy row and record the ``(hf_name, hf_shape)`` sequence in the
    handler's own output order. Same philosophy as the mcore probe -- the
    converter owns its output structure, nothing is hand-copied -- so ANY
    handler following the ``(name, segment, expert_id_base)`` contract is
    supported, not just the default one.

    The table is static metadata (names/shapes depend on the arguments only,
    never on weight values), so it is enumerated once per (handler, fqn, shape,
    dtype) and cached for the process lifetime -- the export calls this every
    sync. Pass the param's device: the handler moves its outputs to the
    accelerator, so an on-device dummy makes that a no-op view instead of a
    per-row H2D copy."""
    n_experts = int(full_shape[0])
    row_shape = tuple(int(dim) for dim in full_shape[1:])
    cache_key = (process_func, fqn, (n_experts, *row_shape), dtype)
    cached = _SLOT_TABLES.get(cache_key)
    if cached is not None:
        return cached

    dummy_row = torch.zeros((1, *row_shape), dtype=dtype, device=device)
    slots = []
    for expert_id in range(n_experts):
        for hf_name, hf_tensor in process_func(fqn, dummy_row, expert_id_base=expert_id):
            slots.append((hf_name, tuple(hf_tensor.shape)))
    _SLOT_TABLES[cache_key] = slots
    return slots


def convert_row_to_hf(name, spec, expert_id: int, pos_in_row, vals, like):
    """NaN-probe one dim-0 row through the spec's converter: scatter the row's
    (within-row position, value) pairs into a NaN-filled row buffer, run
    ``to_hf_chunk`` on it, and extract each output slot's surviving positions and
    values (the converter is a pure permutation, so non-NaN survivors are exactly
    the input pairs in final HF coordinates). ``like`` only lends its
    dtype/device to the buffer. Returns
    ``[(slot_in_row, idx_int32, val), ...]``, skipping empty slots.

    NaN is the sentinel, so a delta whose NEW value is literally NaN is
    indistinguishable from "untouched" and silently dropped -- acceptable
    because NaN weights are already a fatal training failure, and the
    idempotence verify sweep surfaces the divergence on its next pass."""
    row_shape = spec.full_shape[1:]
    row_numel = max(_prodshape(row_shape), 1)
    slots_per_row = len(spec.hf_slots) // int(spec.full_shape[0])

    row_buf = torch.full((row_numel,), float("nan"), dtype=like.dtype, device=like.device)
    row_buf[pos_in_row] = vals
    hf_outputs = spec.to_hf_chunk(int(expert_id), row_buf.view(1, *row_shape))
    assert len(hf_outputs) == slots_per_row, (
        f"{name}: to_hf_chunk gave {len(hf_outputs)} outputs/row, slot table expects {slots_per_row}"
    )

    converted = []
    for slot_in_row, (_hf_name, hf_tensor) in enumerate(hf_outputs):
        flat = hf_tensor.reshape(-1)
        if flat.device != like.device:
            # handlers move outputs to the accelerator; under CPUOffloadPolicy the
            # shard (and the rest of this entry) lives on CPU -- normalize so the
            # gather queue never cats mixed-device pieces.
            flat = flat.to(like.device)
        survivor_pos = (~torch.isnan(flat)).nonzero(as_tuple=False).view(-1)
        if survivor_pos.numel():
            converted.append((slot_in_row, survivor_pos.to(torch.int32), flat[survivor_pos]))
    return converted


def hf_entry_converter(name, spec, place, lidx, lval):
    """Turn one converter param's shard-local delta into its final HF-coordinate
    entry ``(slots, dtype_str, counts, idx_concat, val_concat)``: only the touched
    dim-0 rows go through the NaN probe; every rank enumerates the same slot list
    (zero counts when untouched) so the engine's batched gather stays aligned."""
    from verl.workers.engine.spec import translate_flat_indices

    row_numel = max(_prodshape(spec.full_shape[1:]), 1)
    n_slots = len(spec.hf_slots)
    slots_per_row = n_slots // int(spec.full_shape[0])
    counts = torch.zeros(n_slots, dtype=torch.int64)
    idx_pieces: list = []
    val_pieces: list = []
    if lidx.numel():
        # shard-local flat positions -> full-tensor flat positions, sorted so
        # every touched expert row becomes one contiguous run
        full_idx = translate_flat_indices(lidx, place)
        order = torch.argsort(full_idx)
        full_idx, full_val = full_idx[order], lval[order]
        row_of = torch.div(full_idx, row_numel, rounding_mode="floor")
        touched_rows, run_lengths = torch.unique_consecutive(row_of, return_counts=True)
        cursor = 0
        for expert_id, run_len in zip(touched_rows.tolist(), run_lengths.tolist(), strict=False):
            run_idx = full_idx[cursor : cursor + run_len]
            run_val = full_val[cursor : cursor + run_len]
            cursor += run_len
            pos_in_row = run_idx - expert_id * row_numel
            for slot_in_row, hf_idx, hf_val in convert_row_to_hf(name, spec, expert_id, pos_in_row, run_val, lval):
                counts[int(expert_id) * slots_per_row + slot_in_row] = hf_idx.numel()
                idx_pieces.append(hf_idx)
                val_pieces.append(hf_val)
    if idx_pieces:
        entry_idx = torch.cat(idx_pieces)
        entry_val = torch.cat(val_pieces)
    else:
        entry_idx = torch.empty(0, dtype=torch.int32, device=lval.device)
        entry_val = torch.empty(0, dtype=lval.dtype, device=lval.device)
    return spec.hf_slots, str(lval.dtype).replace("torch.", ""), counts, entry_idx, entry_val


def veomni_shard_export(
    module,
    *,
    keep_fp32_for_quant: bool = False,
    meta_only: bool = False,
    omit_empty_experts: bool = False,
    publish_all_replicas: bool = False,
    dense_only: bool = False,
):
    """Build the per-rank HF-mapped shard export ``(gen, None)`` for
    :meth:`VeOmniEngine.get_per_tensor_param_shard`.

    Dense params pass their FSDP DTensor placement through verbatim (flat
    ``Shard(0)`` fast path). Grouped 3D MoE expert stacks are split across
    ``ep_group`` (dim 0) and FSDP-sharded locally as a DTensor, then expanded
    directly into per-expert 2D HF safetensor shards via VeOmni's
    :func:`veomni.models.checkpoint.get_export_name_mapper`. ``ep_size=1`` uses
    the same geometry with the manual EP split degenerate; Replicate dims on
    the block mesh (HSDP) deduplicate via ``spec.contributes``.

    When ``keep_fp32_for_quant=True`` (used when a rollout weight quantizer is
    attached), FP32 master weights stay in ``float32`` (with
    ``spec.preserve_dtype=False`` so unquantized weights still wire in
    ``rollout_dtype``) so export quantization runs single-step
    ``fp32 -> fp8/fp4`` without BF16 intermediate rounding, matching VeOmni
    PR #1708.
    """
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    from veomni.distributed import parallel_state
    from veomni.models.checkpoint import get_checkpoint_tensor_converter, get_export_name_mapper

    from verl.utils.tensor.model import convert_weight_keys

    from ...spec import BlockPlacement, ShardSpec

    unwrapped = getattr(module, "_fsdp_wrapped_module", module)
    conv = get_checkpoint_tensor_converter(unwrapped)
    has_custom_mapper = conv is not None and callable(getattr(conv, "get_export_name_mapper", None))
    mapper = get_export_name_mapper(unwrapped, skip_frozen_ple=True, skip_frozen_engram=True)

    params = module.state_dict()
    if not has_custom_mapper:
        params = convert_weight_keys(params, unwrapped)

    ps = parallel_state.get_parallel_state()

    # Structural fact source: ParallelPlan.apply hangs fqn -> SpecInfo on the
    # model itself (it survives state_dict, unlike per-param attributes). Every
    # param gets an entry when EP is on -- non-sliced ones with
    # placement=Replicate() and the SAME para_name -- so the discriminator is
    # the placement type, never ``para_name`` (veomni's own DCP checkpointer
    # keys off ``isinstance(placement, Shard)`` too).
    fqn2si = getattr(module, "_fqn2spec_info", None) or getattr(unwrapped, "_fqn2spec_info", None)

    def _is_ep_param(name, param):
        if fqn2si is not None:
            si = fqn2si.get(name)
            if si is not None:
                from torch.distributed.tensor import Shard

                return getattr(si, "para_name", "ep") == "ep" and isinstance(si.placement, Shard)
        # fallback: key conversion may have renamed the fqn; historical name match.
        return ".experts." in name and any(p in name for p in ["down_proj", "gate_proj", "up_proj", "gate_up_proj"])

    def _gen():
        for name, param in params.items():
            if name in mapper.skip_names:
                continue
            # NOT gated on ep_enabled: the fused expert stack exists (and needs
            # the per-expert HF renaming, like the seed path does) even with
            # ep_size=1 -- that is just the degenerate ep_rank=0 geometry.
            is_expert = _is_ep_param(name, param)
            if not is_expert:
                hf_name = mapper.map_dense(name)
                if hf_name is None:
                    continue
                keep_fp32 = bool(mapper.keep_fp32(hf_name))
                is_fp8 = param.is_floating_point() and param.element_size() == 1
                should_cast = (
                    param.is_floating_point()
                    and param.dtype != torch.bfloat16
                    and not keep_fp32
                    and not is_fp8
                    and not keep_fp32_for_quant
                )
                eff_dtype = torch.bfloat16 if should_cast else param.dtype
                spec = ShardSpec.from_param(param, publish_all_replicas=publish_all_replicas)
                if keep_fp32 or is_fp8:
                    spec.preserve_dtype = True
                if meta_only:
                    local_numel = param.to_local().numel() if isinstance(param, DTensor) else param.numel()
                    yield hf_name, torch.empty((local_numel,), dtype=eff_dtype, device="meta"), spec
                    continue
                if should_cast:
                    # mixed-precision keeps fp32 master weights; the wire (and the
                    # rollout side) speak bf16, so cast before diffing unless the
                    # checkpoint explicitly keeps this key in fp32, already stores
                    # it in 1-byte FP8, or a rollout weight quantizer will quantize
                    # directly from FP32 (VeOmni PR #1708).
                    param = param.to(torch.bfloat16)
                local = param.to_local() if isinstance(param, DTensor) else param
                yield hf_name, local.reshape(-1), spec
                continue

            if dense_only:
                continue

            is_fp8 = param.is_floating_point() and param.element_size() == 1
            should_cast = (
                param.is_floating_point() and param.dtype != torch.bfloat16 and not is_fp8 and not keep_fp32_for_quant
            )
            eff_dtype = torch.bfloat16 if should_cast else param.dtype
            if not meta_only and should_cast:
                param = param.to(torch.bfloat16)

            # local fused block: [n_local_experts, ...] (ep split already applied)
            contributes = True
            if isinstance(param, DTensor):
                lshape, goff = compute_local_shape_and_global_offset(
                    param.shape, param.device_mesh, list(param.placements)
                )
                local = None if meta_only else param.to_local()
                # Replicate mesh dims (newer veomni HSDPs the expert block:
                # (ep_replicate, ep_fsdp) mesh) yield identical blocks on every
                # replica -- offsets are already 0 there, so the block math is
                # untouched; only coord-0 ranks contribute, the rest keep
                # lockstep with an empty delta.
                coord = param.device_mesh.get_coordinate()
                rep_dims = [d for d, p in enumerate(param.placements) if p.is_replicate()]
                if coord is not None and not publish_all_replicas:
                    contributes = all(int(coord[d]) == 0 for d in rep_dims)
            else:
                lshape, goff = tuple(param.shape), (0,) * param.ndim
                local = None if meta_only else param
            ep_size = ps.ep_size if ps.ep_enabled else 1
            ep_rank = ps.ep_rank if ps.ep_enabled else 0
            n_local = int(param.shape[0])
            full_shape = (n_local * ep_size,) + tuple(param.shape[1:])
            offset = (ep_rank * n_local + int(goff[0]),) + tuple(int(o) for o in goff[1:])

            # the blocks of one expert tensor are spread over ep x (block mesh,
            # replicas included); v1 requires that to cover the whole trainer
            # world so the world group doubles as the gather group (rank 0 ==
            # engine master). Replicas are deduplicated via ``contributes``.
            mesh_world = param.device_mesh.size() if isinstance(param, DTensor) else 1
            world_size = dist.get_world_size() if dist.is_initialized() else 1
            world_pg = dist.group.WORLD if dist.is_initialized() else None
            assert ep_size * mesh_world == world_size, (
                f"expert blocks must cover the trainer world: ep={ep_size} x "
                f"block mesh={mesh_world} != world={world_size}"
            )
            if len(full_shape) != 3:
                raise ValueError(f"{name}: expected 3D fused expert stack, got shape {full_shape}")

            # Expand 3D fused MoE stack directly into per-expert 2D HF safetensor shards
            # in deterministic global expert order so both delta_sync and sharded_p2p
            # consume the exact same 1-to-1 HF shard stream.
            num_experts, full_rows, full_cols = (int(d) for d in full_shape)
            e0, r0, c0 = (int(o) for o in offset)
            le, lr, lc = (int(s) for s in lshape)
            if omit_empty_experts:
                if not contributes or le <= 0 or lr <= 0 or lc <= 0:
                    continue
                expert_ids = range(e0, e0 + le)
            else:
                expert_ids = range(num_experts)
            empty_buf = (
                None
                if omit_empty_experts
                else torch.empty(0, dtype=eff_dtype, device="meta" if meta_only else local.device)
            )

            for expert_id in expert_ids:
                owns_expert = contributes and (e0 <= expert_id < e0 + le)
                for hf_name, slice_kind in mapper.map_expert(name, expert_id):
                    if slice_kind == "gate":
                        assert full_rows % 2 == 0, f"{name}: dim 1 ({full_rows}) is not 2*intermediate"
                        p_lo, p_hi = 0, full_rows // 2
                    elif slice_kind == "up":
                        assert full_rows % 2 == 0, f"{name}: dim 1 ({full_rows}) is not 2*intermediate"
                        p_lo, p_hi = full_rows // 2, full_rows
                    else:
                        p_lo, p_hi = 0, full_rows
                    proj_shape = (p_hi - p_lo, full_cols)
                    if owns_expert:
                        lo = max(r0, p_lo)
                        hi = min(r0 + lr, p_hi)
                        if lo < hi and lc > 0:
                            if meta_only:
                                sub = torch.empty((hi - lo, lc), dtype=eff_dtype, device="meta")
                            else:
                                sub = local[expert_id - e0, lo - r0 : hi - r0, :].contiguous()
                            sub_place = BlockPlacement((hi - lo, lc), (lo - p_lo, c0), proj_shape)
                            yield (
                                hf_name,
                                sub,
                                ShardSpec(
                                    full_shape=proj_shape,
                                    place=sub_place,
                                    gather_group=world_pg,
                                    contributes=True,
                                    preserve_dtype=is_fp8,
                                ),
                            )
                            continue
                    if omit_empty_experts:
                        continue
                    empty_place = BlockPlacement((0, lc), (0, c0), proj_shape)
                    yield (
                        hf_name,
                        empty_buf,
                        ShardSpec(
                            full_shape=proj_shape,
                            place=empty_place,
                            gather_group=world_pg,
                            contributes=False,
                            preserve_dtype=is_fp8,
                        ),
                    )

    return _gen(), None
