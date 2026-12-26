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
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from verl.utils.distributed.device import get_device_id, get_device_name, get_nccl_backend, get_torch_device

_UNSET = object()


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
    grad_reduce_in_fp32: bool = True
    frozen_param_names: tuple[str, ...] | None = None
    saved_model_space_param_keys: frozenset[str] | None = None


def _unwrap_model_list(models) -> list[Any]:
    model_list = list(models) if isinstance(models, list | tuple) else [models]
    try:
        from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

        return unwrap_model(model_list)
    except Exception:
        out: list[Any] = []
        for mod in model_list:
            cur = mod
            for _ in range(8):
                inner = getattr(cur, "module", None)
                if isinstance(inner, torch.nn.Module):
                    cur = inner
                else:
                    break
            out.append(cur)
        return out


def canonicalize_megatron_param_name(module: torch.nn.Module, raw_name: str) -> str:
    """Convert a rank-local unwrapped Megatron parameter name to a PP/VPP/EP-invariant global name."""
    name = raw_name
    while name.startswith("module."):
        name = name[len("module.") :]

    if match := re.match(r"^(.+?\.layers\.)(\d+)(\..+)$", name):
        layer_path = f"{match.group(1)}{match.group(2)}".rstrip(".")
        try:
            layer_mod = module.get_submodule(layer_path)
        except AttributeError:
            layer_mod = None
        layer_num = getattr(layer_mod, "layer_number", None) if layer_mod is not None else None
        if type(layer_num) is int and layer_num >= 1:
            name = f"{match.group(1)}{layer_num - 1}{match.group(3)}"

    cfg = getattr(module, "config", None)
    num_experts = getattr(cfg, "num_moe_experts", None) if cfg is not None else None
    if type(num_experts) is int and num_experts > 0:
        ep_size = 1
        ep_rank = 0
        pg = getattr(module, "pg_collection", None)
        if pg is None and hasattr(module, "language_model"):
            pg = getattr(module.language_model, "pg_collection", None)
        ep_group = getattr(pg, "ep", None) if pg is not None else None
        if ep_group is not None and hasattr(ep_group, "size") and hasattr(ep_group, "rank"):
            ep_size = int(ep_group.size())
            ep_rank = int(ep_group.rank())
        else:
            try:
                from megatron.core import parallel_state

                if parallel_state.model_parallel_is_initialized():
                    ep_size = int(parallel_state.get_expert_model_parallel_world_size() or 1)
                    ep_rank = int(parallel_state.get_expert_model_parallel_rank() or 0)
            except Exception:
                pass
        if ep_size > 1 and num_experts % ep_size == 0:
            num_local = num_experts // ep_size
            if m_exp := re.search(r"\.local_experts\.(\d+)\.", name):
                local_idx = int(m_exp.group(1))
                global_idx = ep_rank * num_local + local_idx
                name = name.replace(f".local_experts.{local_idx}.", f".local_experts.{global_idx}.", 1)
            elif ".experts.linear_fc" in name and (m_grp := re.search(r"\.(weight|bias)(\d+)(?=$|\.)", name)):
                local_idx = int(m_grp.group(2))
                global_idx = ep_rank * num_local + local_idx
                name = f"{name[: m_grp.start(2)]}{global_idx}{name[m_grp.end(2) :]}"

    return name


def get_bridge_conversion_tasks(bridge, models):
    """Return Megatron<->HF conversion tasks, supporting config-only ``AutoBridge.from_hf_config`` bridges."""
    hf_pretrained = getattr(bridge, "hf_pretrained", None)
    has_hf_state = hasattr(hf_pretrained, "state") and hasattr(hf_pretrained.state, "source")
    get_tasks = getattr(bridge, "get_conversion_tasks", None)
    if callable(get_tasks):
        try:
            return get_tasks(models)
        except ValueError:
            if has_hf_state or getattr(bridge, "_model_bridge", None) is None:
                raise

    model_bridge = getattr(bridge, "_model_bridge", None)
    if model_bridge is None:
        raise ValueError(f"Bridge {bridge!r} does not expose get_conversion_tasks or _model_bridge")

    unwrapped_models = _unwrap_model_list(models)
    hf_input = hf_pretrained
    if not has_hf_state and hasattr(hf_input, "config"):
        hf_input = hf_input.config
    return model_bridge.build_conversion_tasks(hf_input, unwrapped_models)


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

    if (
        content_metadata.get("optim_store_param_remainders") is True
        or content_metadata.get("optim_has_fp32_master_weights") is False
    ):
        raise ValueError(
            f"Optimizer checkpoint at {optim_dist_path} does not store standalone FP32 master weights "
            "(e.g. precision-aware int16 parameter remainders from use_precision_aware_optimizer=True / "
            "store_param_remainders=True, or non-FP32 main_params_dtype)."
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

    inferred_grad_fp32_low_prec: bool | None = None
    inferred_grad_fp32_any: bool | None = None
    for key in tensor_keys:
        if dtype_match := re.search(r"\.dtype_\(([^,]+),\s*([^)]+)\)\.", key):
            param_dt_str = dtype_match.group(1).strip()
            grad_dt_str = dtype_match.group(2).strip()
            grad_is_fp32: bool | None = None
            if grad_dt_str.endswith("float32"):
                grad_is_fp32 = True
            elif grad_dt_str.endswith(("bfloat16", "float16")):
                grad_is_fp32 = False
            if grad_is_fp32 is not None:
                if inferred_grad_fp32_any is None:
                    inferred_grad_fp32_any = grad_is_fp32
                if not param_dt_str.endswith("float32") and inferred_grad_fp32_low_prec is None:
                    inferred_grad_fp32_low_prec = grad_is_fp32
                    break
    if inferred_grad_fp32_low_prec is not None:
        grad_reduce_in_fp32 = inferred_grad_fp32_low_prec
    elif inferred_grad_fp32_any is not None:
        grad_reduce_in_fp32 = inferred_grad_fp32_any
    else:
        meta_grad_fp32 = content_metadata.get("ddp_grad_reduce_in_fp32")
        grad_reduce_in_fp32 = meta_grad_fp32 if type(meta_grad_fp32) is bool else True

    raw_frozen = content_metadata.get("frozen_param_names")
    frozen_param_names = tuple(str(name) for name in raw_frozen) if isinstance(raw_frozen, list | tuple) else None
    saved_model_space_param_keys: frozenset[str] | None = None
    if frozen_param_names is None and (
        (not use_distributed_optimizer) or sharding_type in ("fully_reshardable", "fully_sharded_model_space")
    ):
        extracted_param_keys: set[str] = set()
        for key in tensor_keys:
            if m_param := re.match(
                r"^(?:chained_\d+\.)?optimizer\.state\.(?:param|fp32_param|fp32_from_fp16)\.(.+)$", key
            ):
                extracted_param_keys.add(m_param.group(1))
        if extracted_param_keys:
            saved_model_space_param_keys = frozenset(extracted_param_keys)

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
        grad_reduce_in_fp32=grad_reduce_in_fp32,
        frozen_param_names=frozen_param_names,
        saved_model_space_param_keys=saved_model_space_param_keys,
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
    pipeline_layout = tf.get("pipeline_model_parallel_layout")
    account_for_embedding = bool(tf.get("account_for_embedding_in_pipeline_split", False))
    account_for_loss = bool(tf.get("account_for_loss_in_pipeline_split", False))

    extra_tf_fields: dict[str, Any] = {}
    if "mtp_num_layers" in tf:
        extra_tf_fields["mtp_num_layers"] = tf["mtp_num_layers"]
    if "moe_router_dtype" in tf:
        extra_tf_fields["moe_router_dtype"] = tf["moe_router_dtype"]

    min_mp_world = math.lcm(tp_size * pp_size, etp_size * ep_size * pp_size)
    is_mp_reshardable = (not spec.use_distributed_optimizer) or (
        spec.sharding_type in ("fully_reshardable", "fully_sharded_model_space")
    )

    preserved_topology = {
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
        "pipeline_model_parallel_layout": pipeline_layout,
        "account_for_embedding_in_pipeline_split": account_for_embedding,
        "account_for_loss_in_pipeline_split": account_for_loss,
        "preserve_pipeline_layout": True,
        **extra_tf_fields,
    }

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
        return preserved_topology

    if tf and world_size % min_mp_world == 0:
        return preserved_topology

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
        "pipeline_model_parallel_layout": None,
        "account_for_embedding_in_pipeline_split": False,
        "account_for_loss_in_pipeline_split": False,
        "preserve_pipeline_layout": False,
        **extra_tf_fields,
    }


def _create_conversion_ddp_config(
    *,
    wrap_with_ddp: bool,
    use_distributed_optimizer: bool,
    grad_reduce_in_fp32: bool = True,
):
    if not wrap_with_ddp:
        return None
    overrides = {"grad_reduce_in_fp32": bool(grad_reduce_in_fp32)}
    try:
        from megatron.bridge.training.utils.config_utils import create_ddp_config

        return create_ddp_config(
            wrap_with_ddp=True,
            use_distributed_optimizer=use_distributed_optimizer,
            use_megatron_fsdp=False,
            overrides=overrides,
        )
    except ImportError:
        from megatron.bridge.training.config import DistributedDataParallelConfig

        ddp_cfg = DistributedDataParallelConfig(
            use_distributed_optimizer=use_distributed_optimizer,
            **overrides,
        )
        ddp_cfg.finalize()
        return ddp_cfg


def _make_restore_frozen_params_hook(
    *,
    frozen_param_names: Iterable[str] | None,
    saved_model_space_param_keys: frozenset[str] | None,
    use_distributed_optimizer: bool,
):
    frozen_set = {str(name) for name in frozen_param_names} if frozen_param_names is not None else None
    if frozen_set is not None:
        if not frozen_set:
            return None

        def _hook_from_explicit_names(model):
            chunks = model if isinstance(model, list) else [model]
            for chunk in chunks:
                for raw_name, param in chunk.named_parameters():
                    canon_name = canonicalize_megatron_param_name(chunk, raw_name)
                    if canon_name in frozen_set or raw_name in frozen_set:
                        param.requires_grad = False
            return model

        return _hook_from_explicit_names

    if not saved_model_space_param_keys:
        return None

    def _hook_from_model_space_keys(model):
        chunks = model if isinstance(model, list) else [model]
        param_id_to_sharded_key: dict[int, str] = {}
        try:
            from megatron.core import mpu
            from megatron.core.dist_checkpointing.dict_utils import nested_values
            from megatron.core.dist_checkpointing.utils import extract_sharded_tensors_and_factories

            meta = {
                "singleton_local_shards": False,
                "dp_cp_group": mpu.get_data_parallel_group(with_context_parallel=True),
            }
            prev_vpp = mpu.get_virtual_pipeline_model_parallel_rank() if len(chunks) > 1 else None
            try:
                for vpp_idx, chunk in enumerate(chunks):
                    if len(chunks) > 1:
                        mpu.set_virtual_pipeline_model_parallel_rank(vpp_idx)
                    sh_sd = chunk.sharded_state_dict(metadata=meta)
                    extracted, _ = extract_sharded_tensors_and_factories(sh_sd)
                    for sh_base in nested_values(extracted):
                        data = getattr(sh_base, "data", None)
                        key = getattr(sh_base, "key", None)
                        if isinstance(data, torch.Tensor) and isinstance(key, str):
                            param_id_to_sharded_key[id(data)] = key
            finally:
                if len(chunks) > 1:
                    mpu.set_virtual_pipeline_model_parallel_rank(prev_vpp)
        except Exception:
            pass

        for chunk in chunks:
            for raw_name, param in chunk.named_parameters():
                if not param.requires_grad:
                    continue
                if not use_distributed_optimizer and param.dtype == torch.float32:
                    # Float16Optimizer stores native FP32 trainable parameters in fp32_from_fp32_groups
                    # rather than optimizer.state.fp32_param.*; keep them requires_grad=True.
                    continue
                sh_key = param_id_to_sharded_key.get(id(param)) or param_id_to_sharded_key.get(id(param.data))
                canon_key = canonicalize_megatron_param_name(chunk, raw_name)
                candidates = {
                    cand for base in (sh_key, canon_key, raw_name) if base for cand in (base, f"{base}_w", f"{base}_v")
                }
                if not (candidates & saved_model_space_param_keys):
                    param.requires_grad = False
        return model

    return _hook_from_model_space_keys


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
    grad_reduce_in_fp32=True,
    first_stage_layers=None,
    last_stage_layers=None,
    pipeline_model_parallel_layout=None,
    account_for_embedding_in_pipeline_split=False,
    account_for_loss_in_pipeline_split=False,
    mtp_num_layers=_UNSET,
    moe_router_dtype=_UNSET,
    preserve_pipeline_layout=False,
    frozen_param_names: Iterable[str] | None = None,
    saved_model_space_param_keys: frozenset[str] | None = None,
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
    use_explicit_pp_topology = bool(
        preserve_pipeline_layout
        or pipeline_model_parallel_layout is not None
        or account_for_embedding_in_pipeline_split
        or account_for_loss_in_pipeline_split
        or first_stage_layers is not None
        or last_stage_layers is not None
    )
    if use_explicit_pp_topology:
        first_stage = first_stage_layers
        last_stage = last_stage_layers
    else:
        shards = get_dynamic_pipeline_shards(provider.num_layers, pp_size)
        first_stage = shards[0] if pp_size > 1 else None
        last_stage = shards[-1] if pp_size > 2 else None

    params_dtype = torch.float16 if fp16 else torch.bfloat16
    resolved_sp = (tp_size > 1) if sequence_parallel is None else bool(sequence_parallel)
    overrides: dict[str, Any] = dict(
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
    if hasattr(provider, "pipeline_model_parallel_layout") or pipeline_model_parallel_layout is not None:
        overrides["pipeline_model_parallel_layout"] = pipeline_model_parallel_layout
    if hasattr(provider, "account_for_embedding_in_pipeline_split") or account_for_embedding_in_pipeline_split:
        overrides["account_for_embedding_in_pipeline_split"] = bool(account_for_embedding_in_pipeline_split)
    if hasattr(provider, "account_for_loss_in_pipeline_split") or account_for_loss_in_pipeline_split:
        overrides["account_for_loss_in_pipeline_split"] = bool(account_for_loss_in_pipeline_split)
    if mtp_num_layers is not _UNSET and hasattr(provider, "mtp_num_layers"):
        overrides["mtp_num_layers"] = mtp_num_layers
    if moe_router_dtype is not _UNSET and hasattr(provider, "moe_router_dtype"):
        overrides["moe_router_dtype"] = moe_router_dtype

    inferred_vpp = vpp_size
    if inferred_vpp is None and isinstance(pipeline_model_parallel_layout, list) and pp_size > 0:
        if len(pipeline_model_parallel_layout) > pp_size and len(pipeline_model_parallel_layout) % pp_size == 0:
            inferred_vpp = len(pipeline_model_parallel_layout) // pp_size
    if inferred_vpp is not None and inferred_vpp > 1 and hasattr(provider, "microbatch_group_size_per_vp_stage"):
        overrides["microbatch_group_size_per_vp_stage"] = pp_size
    if is_value_model:
        overrides["share_embeddings_and_output_weights"] = False
    for key, value in overrides.items():
        setattr(provider, key, value)
    provider.finalize()
    provider.initialize_model_parallel(seed=0)
    if is_value_model:
        provider.register_pre_wrap_hook(make_value_model(provider.hidden_size, provider.sequence_parallel))
    frozen_hook = _make_restore_frozen_params_hook(
        frozen_param_names=frozen_param_names,
        saved_model_space_param_keys=saved_model_space_param_keys,
        use_distributed_optimizer=use_distributed_optimizer,
    )
    if frozen_hook is not None:
        provider.register_pre_wrap_hook(frozen_hook)
    ddp_config = _create_conversion_ddp_config(
        wrap_with_ddp=wrap_with_ddp,
        use_distributed_optimizer=use_distributed_optimizer,
        grad_reduce_in_fp32=grad_reduce_in_fp32,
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


def _build_fully_reshardable_master_only_request(sub, model_sharded_state_dict: dict[str, Any]) -> dict[int, Any]:
    """Construct ``fully_reshardable`` load request for ``state_key='param'`` without allocating Adam moments."""
    from dataclasses import replace

    from megatron.core.dist_checkpointing.dict_utils import nested_values
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory
    from megatron.core.dist_checkpointing.utils import extract_sharded_tensors_and_factories

    param_to_sharded_metadata: dict[Any, Any] = {}
    extracted_sd, _ = extract_sharded_tensors_and_factories(model_sharded_state_dict)
    for sh_base in nested_values(extracted_sd):
        param_to_sharded_metadata[sh_base.data] = sh_base

    prefix = "optimizer.state"
    model_space_state: dict[int, dict[str, Any]] = {}
    param_idx = 0
    for gbuf_idx, gbuf_range_maps in enumerate(sub.gbuf_ranges):
        buffer = sub.buffers[gbuf_idx]
        assert len(gbuf_range_maps) == 1, "single dtype supported, for now."
        for _dtype in gbuf_range_maps:
            for model_param, (param_world_start, param_world_end, _) in buffer.param_index_map.items():
                if model_param not in param_to_sharded_metadata:
                    raise ValueError(f"Model param {model_param.shape} not in model_sharded_state_dict.")
                sharded_metadata = param_to_sharded_metadata[model_param]
                assert sharded_metadata.flattened_range is None, (
                    f"Flattened model tensor not supported ({sharded_metadata})"
                )
                expected_numel = param_world_end - param_world_start
                state_ten = torch.empty(expected_numel, dtype=torch.float32, device="cpu").reshape(
                    sharded_metadata.data.shape
                )
                replace_kwargs: dict[str, Any] = {
                    "key": f"{prefix}.param.{sharded_metadata.key}",
                    "data": state_ten,
                    "dtype": state_ten.dtype,
                    "replica_id": sharded_metadata.replica_id,
                }
                if isinstance(sharded_metadata, ShardedTensorFactory):
                    replace_kwargs.pop("dtype")
                sh_req = replace(sharded_metadata, **replace_kwargs)
                sh_req.validate_metadata_integrity()
                model_space_state[param_idx] = {"param": sh_req}
                param_idx += 1
    return model_space_state


def _looks_like_cast_int16_remainder(tensor: torch.Tensor) -> bool:
    """Detect signed ``int16`` parameter remainders numerically copied into ``float32`` buffers."""
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.numel() < 16:
        return False
    t = tensor.detach()
    if not bool(torch.isfinite(t).all()):
        return False
    max_abs = float(t.abs().amax().item())
    if max_abs < 64.0 or max_abs > 32768.0:
        return False
    if float(t.amax().item()) > 32767.0 or float(t.amin().item()) < -32768.0:
        return False
    return bool(torch.equal(t, torch.trunc(t)))


def _detect_loaded_int16_remainder_error(
    loaded_opt: Any, subs: list[Any], sharding_type: str, ckpt_path: Path
) -> str | None:
    for idx, sub in enumerate(subs):
        if getattr(sub, "is_stub_optimizer", False):
            continue
        loaded_sub = loaded_opt if len(subs) == 1 else loaded_opt[idx]
        if not isinstance(loaded_sub, dict):
            continue
        param_state = loaded_sub.get("param_state")
        if not isinstance(param_state, dict):
            continue
        if sharding_type == "fully_reshardable":
            for param_idx, entry in param_state.items():
                if not isinstance(entry, dict):
                    continue
                for key in ("param", "fp32_param"):
                    cand = entry.get(key)
                    if isinstance(cand, torch.Tensor) and _looks_like_cast_int16_remainder(cand):
                        return (
                            f"Optimizer checkpoint at {ckpt_path} stores precision-aware int16 parameter remainders "
                            f"numerically cast to float32 (param_idx={param_idx}), rather than full standalone FP32 "
                            "master weights."
                        )
        elif sharding_type == "dp_zero_gather_scatter":
            for gbuf_key, dtype_map in param_state.items():
                if gbuf_key == "buckets_coalesced" or not isinstance(dtype_map, dict):
                    continue
                for state_tensors in dtype_map.values():
                    if not isinstance(state_tensors, dict):
                        continue
                    cand = state_tensors.get("param")
                    if isinstance(cand, torch.Tensor) and _looks_like_cast_int16_remainder(cand):
                        return (
                            f"Optimizer checkpoint at {ckpt_path} stores precision-aware int16 parameter remainders "
                            f"numerically cast to float32 (gbuf={gbuf_key}), rather than full standalone FP32 "
                            "master weights."
                        )
    return None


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
                if hasattr(sub, "gbuf_ranges") and hasattr(sub, "buffers"):
                    param_state = _build_fully_reshardable_master_only_request(sub, model_sharded_state_dict)
                else:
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

    if (
        sharding_type in ("fully_reshardable", "dp_zero_gather_scatter")
        and spec.content_metadata.get("optim_has_fp32_master_weights") is not True
    ):
        remainder_err = _detect_loaded_int16_remainder_error(loaded_opt, subs, sharding_type, spec.optim_dist_path)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            gathered_errs: list[str | None] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_errs, remainder_err)
            remainder_err = next((err for err in gathered_errs if err is not None), None)
        if remainder_err is not None:
            raise ValueError(remainder_err)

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
    tasks = get_bridge_conversion_tasks(bridge, models)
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
