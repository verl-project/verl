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

"""Bridge model construction shared by the HF/MCore checkpoint tools."""

import json
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_id, get_device_name, get_nccl_backend, get_torch_device


@dataclass(frozen=True)
class OptimizerCheckpointSpec:
    """Metadata describing an ``optimizer/dist_ckpt`` subtree for FP32 master-weight reconstruction."""

    optim_dist_path: Path
    content_metadata: dict[str, Any]
    use_distributed_optimizer: bool
    sharding_type: str | None
    transformer_config: dict[str, Any]
    chained_optimizer_count: int = 1
    overlap_param_gather_with_optimizer_step: bool = False


def get_dynamic_pipeline_shards(layer_num: int, pp_size: int) -> list[int]:
    """Calculate the pipeline sharding configuration for Megatron-LM.

    Args:
        layer_num: Total number of layers in the model.
        pp_size: Number of pipeline parallel ranks.

    Returns:
        layer number of each pp rank. Make the sharding of the pipeline as uniform as possible.
    """
    if layer_num < pp_size:
        raise ValueError(f"layer_num {layer_num} must be greater than pp_size {pp_size}.")

    if pp_size < 1:
        raise ValueError(f"pp_size must be at least 1, got {pp_size}.")
    if pp_size == 1:
        return [layer_num]

    if pp_size == 2:
        return [
            layer_num // 2,
            layer_num - layer_num // 2,
        ]

    middle_size = pp_size - 2
    shards_strategy = []
    for middle_layer_num in range(layer_num):
        first_last_layer_num = layer_num - middle_layer_num * middle_size
        first_layer_num = first_last_layer_num // 2
        last_layer_num = first_last_layer_num - first_last_layer_num // 2
        if 0 < first_layer_num <= middle_layer_num and 0 < last_layer_num <= middle_layer_num:
            shards_strategy.append(
                (
                    [first_layer_num] + [middle_layer_num] * middle_size + [last_layer_num],
                    abs(first_layer_num - middle_layer_num),
                )
            )

    # sort by diff of layer_num, to make it as uniform as possible
    res = sorted(shards_strategy, key=lambda x: x[1])[0][0]
    assert sum(res) == layer_num, f"sum(res)={sum(res)} != layer_num={layer_num}, pp_size={pp_size}"
    return res


def initialize_conversion():
    """Initialize torchrun (or a single local rank) before constructing a model."""
    for name, default in dict(RANK="0", WORLD_SIZE="1", MASTER_ADDR="localhost", MASTER_PORT="12355").items():
        os.environ.setdefault(name, default)
    get_torch_device().set_device(f"{get_device_name()}:{os.environ.get('LOCAL_RANK', '0')}")
    if not dist.is_initialized():
        dist.init_process_group(get_nccl_backend())


def inspect_optimizer_dist_checkpoint(local_dir: str | Path) -> OptimizerCheckpointSpec:
    """Inspect ``<local_dir>/optimizer/dist_ckpt`` and optional ``transformer_config.json``."""
    ckpt_root = Path(local_dir)
    optim_dist_path = ckpt_root / "optimizer" / "dist_ckpt"
    if not (optim_dist_path / ".metadata").is_file():
        raise FileNotFoundError(
            f"No Megatron optimizer distributed checkpoint metadata found at {optim_dist_path / '.metadata'}. "
            "Include 'optimizer' in checkpoint save_contents to persist FP32 master weights."
        )

    from megatron.core import dist_checkpointing

    common_sd = dist_checkpointing.load_common_state_dict(str(optim_dist_path)) or {}
    load_content_metadata = getattr(dist_checkpointing, "load_content_metadata", None)
    raw_metadata = (
        load_content_metadata(checkpoint_dir=str(optim_dist_path), preloaded_state_dict=common_sd)
        if load_content_metadata is not None
        else None
    )
    content_metadata = dict(raw_metadata or {})
    sharding_type = content_metadata.get("distrib_optim_sharding_type")

    optim_common = common_sd.get("optimizer")
    candidate_dicts: list[dict[str, Any]] = []
    chained_indices: set[int] = set()
    if isinstance(optim_common, dict):
        int_keys = [k for k in optim_common if isinstance(k, int)]
        if int_keys:
            chained_indices.update(int_keys)
        elif optim_common and all(isinstance(k, str) and k.isdigit() for k in optim_common):
            chained_indices.update(int(k) for k in optim_common)
        candidate_dicts.append(optim_common)
        for val in optim_common.values():
            if isinstance(val, dict):
                candidate_dicts.append(val)

    has_fp16_master_list = False
    for cand in candidate_dicts:
        if sharding_type is None and isinstance(cand.get("param_state_sharding_type"), str):
            sharding_type = cand["param_state_sharding_type"]
        if "fp32_from_fp16_params" in cand or "fp32_from_fp16" in cand:
            has_fp16_master_list = True

    tensors_meta = dist_checkpointing.load_tensors_metadata(str(optim_dist_path)) or {}
    tensor_keys = tuple(tensors_meta.keys())
    for key in tensor_keys:
        if match := re.match(r"^chained_(\d+)\.", key):
            chained_indices.add(int(match.group(1)))

    if sharding_type is None and not has_fp16_master_list:
        if any("optimizer.distributed." in key for key in tensor_keys):
            sharding_type = "dp_reshardable"
        elif any("optimizer.state.fp32_param." in key for key in tensor_keys):
            has_fp16_master_list = True
        elif any("optimizer.state.param." in key for key in tensor_keys):
            sharding_type = "fully_reshardable"

    if sharding_type == "fsdp_dtensor":
        raise NotImplementedError(
            "Megatron-FSDP DTensor optimizer checkpoints are not supported by MegatronModelMerger FP32 reconstruction."
        )

    if sharding_type is not None:
        use_distributed_optimizer = True
        content_metadata.setdefault("distrib_optim_sharding_type", sharding_type)
    elif has_fp16_master_list:
        use_distributed_optimizer = False
    else:
        raise ValueError(
            f"Optimizer checkpoint at {optim_dist_path} does not expose mixed-precision FP32 master weights "
            "(found neither DistributedOptimizer param_state nor Float16Optimizer fp32_from_fp16_params)."
        )

    for key, meta in tensors_meta.items():
        is_master_entry = key.endswith(".param") or ".param." in key or ".fp32_param." in key or "fp32_from_fp16" in key
        if not is_master_entry:
            continue
        entry_dtype = meta.get("dtype") if isinstance(meta, dict) else getattr(meta, "dtype", None)
        if entry_dtype is not None and entry_dtype != torch.float32:
            raise ValueError(
                f"Optimizer checkpoint at {optim_dist_path} stores master-weight entry {key!r} with "
                f"dtype={entry_dtype} (e.g. precision-aware int16 parameter remainders from "
                "use_precision_aware_optimizer=True / store_param_remainders=True), which does not store "
                "standalone FP32 master weights."
            )

    tf_cfg_path = ckpt_root / "transformer_config.json"
    transformer_config: dict[str, Any] = {}
    if tf_cfg_path.is_file():
        loaded_tf = json.loads(tf_cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded_tf, dict):
            transformer_config = loaded_tf

    chained_optimizer_count = max([1, *(idx + 1 for idx in chained_indices)])
    raw_vpp = transformer_config.get("virtual_pipeline_model_parallel_size")
    vpp_size = int(raw_vpp) if raw_vpp not in (None, 0, 1) else None
    overlap_param_gather = bool(transformer_config.get("overlap_param_gather_with_optimizer_step", False))
    if not overlap_param_gather and vpp_size is not None and vpp_size > 1:
        tp_size = int(transformer_config.get("tensor_model_parallel_size", 1) or 1)
        ep_size = int(transformer_config.get("expert_model_parallel_size", 1) or 1)
        raw_etp = transformer_config.get("expert_tensor_parallel_size")
        etp_size = int(raw_etp) if raw_etp is not None else tp_size
        num_moe_experts = transformer_config.get("num_moe_experts")
        has_moe_flag = True if num_moe_experts is None else (int(num_moe_experts or 0) > 0)
        has_expert_sub_opt = has_moe_flag and (ep_size > 1 or etp_size != tp_size)
        if chained_optimizer_count > 1 + int(has_expert_sub_opt):
            overlap_param_gather = True

    return OptimizerCheckpointSpec(
        optim_dist_path=optim_dist_path,
        content_metadata=content_metadata,
        use_distributed_optimizer=use_distributed_optimizer,
        sharding_type=sharding_type,
        transformer_config=transformer_config,
        chained_optimizer_count=chained_optimizer_count,
        overlap_param_gather_with_optimizer_step=overlap_param_gather,
    )


def resolve_optimizer_conversion_parallelism(spec: OptimizerCheckpointSpec, world_size: int) -> dict[str, Any]:
    """Resolve conversion model-parallel topology compatible with ``spec`` and ``world_size``."""
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")

    tf = spec.transformer_config
    tp_size = int(tf.get("tensor_model_parallel_size", 1) or 1)
    pp_size = int(tf.get("pipeline_model_parallel_size", 1) or 1)
    raw_vpp = tf.get("virtual_pipeline_model_parallel_size")
    vpp_size = int(raw_vpp) if raw_vpp not in (None, 0, 1) else None
    ep_size = int(tf.get("expert_model_parallel_size", 1) or 1)
    raw_etp = tf.get("expert_tensor_parallel_size")
    etp_size = int(raw_etp) if raw_etp is not None else tp_size
    sequence_parallel = bool(tf.get("sequence_parallel", tp_size > 1))
    fp16 = bool(tf.get("fp16", False))
    bf16 = bool(tf.get("bf16", not fp16))
    if not bf16 and not fp16:
        bf16 = True
    first_stage_layers = tf.get("num_layers_in_first_pipeline_stage")
    last_stage_layers = tf.get("num_layers_in_last_pipeline_stage")

    min_mp_world = math.lcm(tp_size * pp_size, etp_size * ep_size * pp_size)
    is_mp_reshardable = (not spec.use_distributed_optimizer) or (
        spec.sharding_type in ("fully_reshardable", "fully_sharded_model_space")
    )

    if not is_mp_reshardable:
        if not spec.transformer_config:
            tf_cfg_path = spec.optim_dist_path.parent.parent / "transformer_config.json"
            raise FileNotFoundError(
                f"Optimizer checkpoint sharding_type={spec.sharding_type!r} is not model-parallel reshardable and "
                f"requires {tf_cfg_path} (saved when 'extra' is included in checkpoint save_contents)."
            )
        if world_size % min_mp_world != 0:
            raise ValueError(
                f"Optimizer checkpoint sharding_type={spec.sharding_type!r} only reshards across DP and requires "
                f"WORLD_SIZE ({world_size}) to be a multiple of training model-parallel size {min_mp_world} "
                f"(TP={tp_size}, PP={pp_size}, EP={ep_size}, ETP={etp_size}). "
                f"Re-run with `torchrun --nproc_per_node={min_mp_world}` (or any DP multiple), "
                "or enable `dist_ckpt_optim_fully_reshardable=True` when saving checkpoints."
            )
        return {
            "tp_size": tp_size,
            "pp_size": pp_size,
            "vpp_size": vpp_size,
            "ep_size": ep_size,
            "etp_size": etp_size,
            "sequence_parallel": sequence_parallel,
            "bf16": bf16,
            "fp16": fp16,
            "first_stage_layers": first_stage_layers,
            "last_stage_layers": last_stage_layers,
        }

    if tf and world_size % min_mp_world == 0:
        return {
            "tp_size": tp_size,
            "pp_size": pp_size,
            "vpp_size": vpp_size,
            "ep_size": ep_size,
            "etp_size": etp_size,
            "sequence_parallel": sequence_parallel,
            "bf16": bf16,
            "fp16": fp16,
            "first_stage_layers": first_stage_layers,
            "last_stage_layers": last_stage_layers,
        }

    return {
        "tp_size": 1,
        "pp_size": world_size,
        "vpp_size": None,
        "ep_size": 1,
        "etp_size": 1,
        "sequence_parallel": False,
        "bf16": bf16,
        "fp16": fp16,
        "first_stage_layers": None,
        "last_stage_layers": None,
    }


def _create_conversion_ddp_config(*, wrap_with_ddp: bool, use_distributed_optimizer: bool):
    if not wrap_with_ddp:
        return None
    try:
        from megatron.bridge.training.utils.config_utils import create_ddp_config

        return create_ddp_config(
            wrap_with_ddp=True,
            use_distributed_optimizer=use_distributed_optimizer,
            use_megatron_fsdp=False,
        )
    except ImportError:
        from megatron.bridge.training.config import DistributedDataParallelConfig

        ddp_cfg = DistributedDataParallelConfig(use_distributed_optimizer=use_distributed_optimizer)
        ddp_cfg.finalize()
        return ddp_cfg


def build_conversion_model(
    bridge,
    pp_size,
    ep_size=1,
    use_cpu_initialization=False,
    is_value_model=False,
    *,
    tp_size=1,
    etp_size=1,
    vpp_size=None,
    sequence_parallel=None,
    bf16=True,
    fp16=False,
    wrap_with_ddp=False,
    use_distributed_optimizer=True,
    first_stage_layers=None,
    last_stage_layers=None,
):
    """Use the same Bridge provider and value-head hook as the training engine.

    Conversion defaults to TP=1 and ETP=1 with no virtual pipeline. Distributed
    checkpoints can be resharded to the training engine's parallelism when loaded.
    """
    from verl.workers.engine.megatron.models.bridge import make_value_model

    provider = bridge.to_megatron_provider(load_weights=False)
    world_size = dist.get_world_size()
    if min(tp_size, pp_size, ep_size, etp_size) < 1:
        raise ValueError("tp_size, pp_size, ep_size and etp_size must be positive")
    if world_size % (tp_size * pp_size) or world_size % (etp_size * ep_size * pp_size):
        raise ValueError(
            f"WORLD_SIZE={world_size} must be divisible by TP * PP ({tp_size * pp_size}) "
            f"and ETP * EP * PP ({etp_size * ep_size * pp_size})"
        )
    if first_stage_layers is None and last_stage_layers is None:
        shards = get_dynamic_pipeline_shards(provider.num_layers, pp_size)
        first_stage = shards[0] if pp_size > 1 else None
        last_stage = shards[-1] if pp_size > 2 else None
    else:
        first_stage = first_stage_layers
        last_stage = last_stage_layers

    params_dtype = torch.float16 if fp16 else torch.bfloat16
    resolved_sp = (tp_size > 1) if sequence_parallel is None else bool(sequence_parallel)
    overrides = dict(
        tensor_model_parallel_size=tp_size,
        pipeline_model_parallel_size=pp_size,
        virtual_pipeline_model_parallel_size=vpp_size,
        context_parallel_size=1,
        expert_model_parallel_size=ep_size,
        expert_tensor_parallel_size=etp_size,
        sequence_parallel=resolved_sp,
        params_dtype=params_dtype,
        pipeline_dtype=params_dtype,
        bf16=bf16,
        fp16=fp16,
        use_cpu_initialization=use_cpu_initialization,
        num_layers_in_first_pipeline_stage=first_stage,
        num_layers_in_last_pipeline_stage=last_stage,
    )
    if vpp_size is not None and vpp_size > 1 and hasattr(provider, "microbatch_group_size_per_vp_stage"):
        overrides["microbatch_group_size_per_vp_stage"] = pp_size
    if is_value_model:
        overrides["share_embeddings_and_output_weights"] = False
    for key, value in overrides.items():
        setattr(provider, key, value)
    provider.finalize()
    provider.initialize_model_parallel(seed=0)
    if is_value_model:
        provider.register_pre_wrap_hook(make_value_model(provider.hidden_size, provider.sequence_parallel))
    ddp_config = _create_conversion_ddp_config(
        wrap_with_ddp=wrap_with_ddp,
        use_distributed_optimizer=use_distributed_optimizer,
    )
    provide_kwargs: dict[str, Any] = {
        "wrap_with_ddp": wrap_with_ddp,
        "bf16": bf16,
        "fp16": fp16,
        "use_cpu_initialization": use_cpu_initialization,
    }
    if ddp_config is not None:
        provide_kwargs["ddp_config"] = ddp_config
    models = provider.provide_distributed_model(**provide_kwargs)
    return models


def build_conversion_optimizer(
    models,
    *,
    use_distributed_optimizer: bool,
    bf16: bool = True,
    fp16: bool = False,
    overlap_param_gather_with_optimizer_step: bool = False,
):
    """Build a lightweight Megatron optimizer shell that allocates FP32 master shards without Adam moment buffers."""
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    params_dtype = torch.float16 if fp16 else torch.bfloat16
    opt_kwargs: dict[str, Any] = {
        "optimizer": "adam",
        "lr": 1e-4,
        "min_lr": 0.0,
        "bf16": bf16,
        "fp16": fp16,
        "params_dtype": params_dtype,
        "use_distributed_optimizer": use_distributed_optimizer,
    }
    if overlap_param_gather_with_optimizer_step and len(models) > 1:
        opt_kwargs["overlap_param_gather_with_optimizer_step"] = True
    if fp16:
        opt_kwargs["initial_loss_scale"] = 32768.0
        opt_kwargs["min_loss_scale"] = 1.0
    opt_cfg = OptimizerConfig(**opt_kwargs)
    return get_megatron_optimizer(config=opt_cfg, model_chunks=models)


def _filter_model_space_master_only(param_state: Any) -> Any:
    """Drop ``exp_avg`` / ``exp_avg_sq`` ShardedTensors from model-space optimizer dicts before loading."""
    if not isinstance(param_state, dict):
        return param_state
    filtered: dict[Any, Any] = {}
    for key, val in param_state.items():
        if isinstance(val, dict) and ("param" in val or "fp32_param" in val):
            filtered[key] = {k: v for k, v in val.items() if k in ("param", "fp32_param")}
        else:
            filtered[key] = val
    return filtered


def load_optimizer_master_weights(models, optimizer, spec: OptimizerCheckpointSpec) -> set[torch.nn.Parameter]:
    """Load only FP32 master-weight shards from ``spec.optim_dist_path`` into ``optimizer``."""
    from megatron.core import mpu
    from megatron.core.dist_checkpointing.dict_utils import nested_values
    from megatron.core.dist_checkpointing.mapping import ShardedBase
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
    from megatron.core.transformer.utils import sharded_state_dict_default  # noqa: F401

    from verl.workers.engine.megatron.utils.dist_checkpointing import load_dist_checkpointing
    from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

    modules = [unwrap_model(model) for model in models]
    model_metadata = dict(spec.content_metadata)
    model_metadata["dp_cp_group"] = mpu.get_data_parallel_group(with_context_parallel=True)
    model_sharded_state_dict: dict[str, Any] = {}
    prev_vpp_rank = mpu.get_virtual_pipeline_model_parallel_rank() if len(modules) > 1 else None
    try:
        for vpp_rank, module in enumerate(modules):
            if len(modules) > 1:
                mpu.set_virtual_pipeline_model_parallel_rank(vpp_rank)
                key = f"model{vpp_rank}"
            else:
                key = "model"
            model_sharded_state_dict[key] = module.sharded_state_dict(metadata=model_metadata)
    finally:
        if len(modules) > 1:
            mpu.set_virtual_pipeline_model_parallel_rank(prev_vpp_rank)

    chained = getattr(optimizer, "chained_optimizers", None)
    subs = list(chained) if chained is not None else [optimizer]
    sharding_type = spec.sharding_type or "fully_sharded_model_space"
    metadata = dict(spec.content_metadata)

    sub_requests: list[dict[str, Any]] = []
    for sub in subs:
        if getattr(sub, "is_stub_optimizer", False):
            sub_requests.append({})
        elif isinstance(sub, DistributedOptimizer):
            if sharding_type == "dp_reshardable":
                param_state = sub.sharded_param_state_dp_reshardable(
                    model_sharded_state_dict, is_loading=True, metadata=metadata
                )
            elif sharding_type == "fully_reshardable":
                param_state = _filter_model_space_master_only(
                    sub.sharded_param_state_fully_reshardable(
                        model_sharded_state_dict, is_loading=True, metadata=metadata
                    )
                )
            elif sharding_type == "fully_sharded_model_space":
                param_state = _filter_model_space_master_only(
                    sub.sharded_param_state_fs_model_space(model_sharded_state_dict, is_loading=True, metadata=metadata)
                )
            elif sharding_type == "dp_zero_gather_scatter":
                param_state = sub.sharded_param_state_dp_zero(
                    model_sharded_state_dict, is_loading=True, metadata=metadata
                )
            else:
                raise NotImplementedError(f"Unsupported DistributedOptimizer sharding_type: {sharding_type!r}")
            sub_requests.append({"param_state": param_state} if param_state is not None else {})
        elif isinstance(sub, Float16OptimizerWithFloat16Params):
            # Pass is_loading=False so Float16Optimizer skips init_state_fn (zero Adam moment allocation)
            # while still building ShardedTensors for fp32_from_fp16_params.
            raw_sd = sub.sharded_state_dict(model_sharded_state_dict, is_loading=False, metadata=metadata)
            sub_requests.append({"fp32_from_fp16_params": raw_sd["fp32_from_fp16_params"]})
        else:
            raise TypeError(f"Unsupported Megatron optimizer type for FP32 master reconstruction: {type(sub).__name__}")

    if len(subs) == 1:
        request_sd: dict[str, Any] = {"optimizer": sub_requests[0]}
    else:
        should_add_prefix = (
            "distrib_optim_sharding_type" in metadata
            and metadata["distrib_optim_sharding_type"] not in DistributedOptimizer.checkpoint_fully_reshardable_formats
        ) or not metadata.get("chained_optim_avoid_prefix", False)
        if should_add_prefix:
            for idx, sub_sd in enumerate(sub_requests):
                prefix = f"chained_{idx}."
                for obj in nested_values(sub_sd):
                    if isinstance(obj, ShardedBase):
                        obj.key = f"{prefix}{obj.key}"
        request_sd = {"optimizer": {idx: sub_sd for idx, sub_sd in enumerate(sub_requests)}}

    loaded = load_dist_checkpointing(request_sd, str(spec.optim_dist_path))
    loaded_opt = loaded["optimizer"]

    populated_params: set[torch.nn.Parameter] = set()
    for idx, sub in enumerate(subs):
        if getattr(sub, "is_stub_optimizer", False):
            continue
        loaded_sub = loaded_opt if len(subs) == 1 else loaded_opt[idx]
        if isinstance(sub, DistributedOptimizer):
            param_state = loaded_sub.get("param_state")
            if sharding_type == "dp_reshardable":
                sub.load_parameter_state_from_dp_reshardable(param_state)
            elif sharding_type == "fully_reshardable":
                sub.load_parameter_state_from_fully_reshardable(param_state)
            elif sharding_type == "fully_sharded_model_space":
                sub.load_parameter_state_from_fs_model_space(param_state)
            elif sharding_type == "dp_zero_gather_scatter":
                sub.load_parameter_state_from_dp_zero(param_state)
            for buf in sub.buffers:
                populated_params.update(buf.param_index_map.keys())
        elif isinstance(sub, Float16OptimizerWithFloat16Params):
            for cur_group, saved_group in zip(
                sub.fp32_from_float16_groups, loaded_sub["fp32_from_fp16_params"], strict=True
            ):
                for cur_param, saved_param in zip(cur_group, saved_group, strict=True):
                    cur_param.data.copy_(saved_param.data)
            for f16_group in sub.float16_groups:
                populated_params.update(f16_group)
    return populated_params


def export_fp32_master_hf_weights(
    bridge,
    models,
    optimizer,
    *,
    cpu: bool = True,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream HF-keyed FP32 master weights reconstructed from ``optimizer``."""
    from verl.workers.engine.megatron.utils.master_export import iter_fp32_master_conversion_tasks

    device = torch.device(get_device_name(), get_device_id())
    tasks = bridge.get_conversion_tasks(models)
    fp32_tasks = iter_fp32_master_conversion_tasks(tasks, optimizer, device)
    return bridge.export_hf_weights(models, cpu=cpu, show_progress=False, conversion_tasks=fp32_tasks)


def load_conversion_checkpoint(models, checkpoint_dir):
    """Load model state from a v2 ``model/dist_ckpt`` subtree."""
    from verl.workers.engine.megatron.utils.dist_checkpointing import load_dist_checkpointing
    from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

    if not (Path(checkpoint_dir) / ".metadata").is_file():
        raise FileNotFoundError(f"No distributed checkpoint metadata found in {checkpoint_dir}")
    modules = [unwrap_model(model) for model in models]
    state = {
        f"model{i}" if len(modules) > 1 else "model": model.sharded_state_dict() for i, model in enumerate(modules)
    }
    loaded = load_dist_checkpointing(state, str(checkpoint_dir))
    for i, model in enumerate(modules):
        model.load_state_dict(loaded[f"model{i}" if len(modules) > 1 else "model"], strict=True)


def compare_hf_weights(weights, reference_path, *, atol=1e-2, rtol=5e-2):
    """Compare a collective Bridge export against every tensor in a sharded HF model.

    Drain the generator on every rank even after a mismatch: export performs
    collectives. Broadcast the final result so failures cannot strand other ranks.
    """
    from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource

    source = SafeTensorsStateSource(reference_path)
    expected = set(source.keys())
    seen = set()
    errors = []
    for name, tensor in weights:
        if dist.get_rank() != 0:
            continue
        if name not in expected:
            errors.append(f"Unexpected exported parameter: {name}")
            continue
        seen.add(name)
        try:
            reference = source[name]
            torch.testing.assert_close(tensor.cpu(), reference.to(tensor.dtype), atol=atol, rtol=rtol)
        except (AssertionError, RuntimeError, ValueError) as error:
            errors.append(f"{name}: {error}")
    if dist.get_rank() == 0:
        errors.extend(f"Missing exported parameter: {name}" for name in sorted(expected - seen))
    result = [errors[:20] if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(result, src=0)
    if result[0]:
        raise AssertionError("HF weight comparison failed:\n" + "\n".join(result[0]))
    if dist.get_rank() == 0:
        print(f"HF comparison passed: {len(seen)} tensors", flush=True)
