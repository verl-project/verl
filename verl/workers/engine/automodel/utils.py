# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Utility functions for the Automodel engine integration."""

import inspect
import math
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed
from torch.distributed.tensor import DTensor, Shard

from verl.utils.distributed.device import get_device_id, get_torch_device


def get_dp_rank(device_mesh, include_cp=False):
    """Get data-parallel rank from device mesh."""
    if device_mesh is None:
        return 0
    if include_cp and "cp" in device_mesh.mesh_dim_names and device_mesh["cp"].size() > 1:
        return device_mesh.get_local_rank("dp_cp")
    return device_mesh.get_local_rank("dp")


def get_tp_rank(device_mesh):
    """Get tensor-parallel rank from device mesh."""
    if device_mesh is None or "tp" not in device_mesh.mesh_dim_names or device_mesh["tp"].size() == 1:
        return 0
    return device_mesh.get_local_rank("tp")


def get_pp_rank(device_mesh):
    """Get pipeline-parallel rank from device mesh."""
    if device_mesh is None or "pp" not in device_mesh.mesh_dim_names or device_mesh["pp"].size() == 1:
        return 0
    return device_mesh.get_local_rank("pp")


def get_dp_group_size(device_mesh, include_cp=False):
    """Get data-parallel group size from device mesh."""
    if device_mesh is None:
        return torch.distributed.get_world_size()
    if include_cp and "cp" in device_mesh.mesh_dim_names and device_mesh["cp"].size() > 1:
        return device_mesh["dp_cp"].size()
    if "dp" in device_mesh.mesh_dim_names:
        return device_mesh["dp"].size()
    return torch.distributed.get_world_size()


def maybe_fully_shard_optimizer(model, optimizer, distributed_config):
    """Call fully_shard_optimizer for MegatronFSDP strategy."""
    from nemo_automodel.components.distributed.config import MegatronFSDPConfig

    if isinstance(distributed_config, MegatronFSDPConfig) and torch.distributed.get_world_size() > 1:
        from megatron_fsdp.fully_shard import fully_shard_optimizer

        fully_shard_optimizer(model, optimizer)


def _moe_parallelizer_supports_offload_policy() -> bool:
    """Return True if Automodel's MoE EP entry point accepts ``offload_policy``."""
    try:
        from nemo_automodel.components.moe.parallelizer import parallelize_model
    except ImportError:
        return False
    return "offload_policy" in inspect.signature(parallelize_model).parameters


def build_distributed_config_from_engine_config(engine_config, world_size):
    """Build a v5 ``DistributedSetup`` (with device_mesh / moe_mesh) from engine config.

    Automodel 0.5.0 collapsed the previously-separate distributed kwargs
    (``distributed_config``, ``moe_mesh``, ``moe_config``, ``activation_checkpointing``)
    into a single :class:`DistributedSetup` object accepted by
    ``NeMoAutoModelForCausalLM.from_pretrained(distributed_setup=...)``. This helper
    builds that object from the verl ``AutomodelEngineConfig`` and also exposes the
    underlying ``strategy_config`` / meshes for the rest of the engine, which still
    reads them through the pre-0.5.0 field names.

    Args:
        engine_config: AutomodelEngineConfig instance.
        world_size: Total number of processes in the job.

    Returns:
        Tuple of (distributed_setup, strategy_config, device_mesh, moe_mesh), where
        ``distributed_setup`` is the :class:`DistributedSetup` to pass to
        ``from_pretrained``, ``strategy_config`` is the FSDP2Config / MegatronFSDPConfig
        / DDPConfig (used by ``maybe_fully_shard_optimizer`` and the optimizer builder),
        and ``device_mesh`` / ``moe_mesh`` are pulled from ``distributed_setup.mesh_context``.
    """
    from nemo_automodel.components.distributed.config import (
        DDPConfig,
        DistributedSetup,
        FSDP2Config,
        MegatronFSDPConfig,
        MoEParallelizerConfig,
        _resolve_strategy_config,
    )
    from nemo_automodel.components.distributed.mesh import ParallelismSizes
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy

    from verl.utils.tensor.torch_dtypes import PrecisionType

    strategy = engine_config.distributed_strategy

    mp_policy = MixedPrecisionPolicy(
        param_dtype=PrecisionType.to_dtype(engine_config.mp_param_dtype),
        reduce_dtype=PrecisionType.to_dtype(engine_config.mp_reduce_dtype),
        output_dtype=PrecisionType.to_dtype(engine_config.mp_output_dtype),
        cast_forward_inputs=True,
    )

    # Only enable FSDP2 native CPUOffloadPolicy when FSDP2 sharding actually runs
    # for both dense layers (fsdp_shard_size > 1) and, for EP models, routed experts
    # (ep_shard_size > 1 and Automodel's parallelize_model forwards offload_policy).
    fsdp_shard_size = world_size // max(
        1,
        engine_config.tp_size * engine_config.pp_size * engine_config.dp_replicate_size,
    )
    ep_shard_size = world_size // max(1, engine_config.pp_size * engine_config.ep_size)
    use_native_offload = (
        bool(engine_config.param_offload)
        and fsdp_shard_size > 1
        and (engine_config.ep_size <= 1 or (ep_shard_size > 1 and _moe_parallelizer_supports_offload_policy()))
    )
    offload_policy = CPUOffloadPolicy() if use_native_offload else None

    # Build the typed strategy config; verl only supports the subset of strategies
    # whose constructor accepts the fields below.
    if strategy == "fsdp2":
        strategy_config = FSDP2Config(
            sequence_parallel=engine_config.sequence_parallel,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            activation_checkpointing=engine_config.activation_checkpointing,
            defer_fsdp_grad_sync=engine_config.defer_fsdp_grad_sync,
        )

    elif strategy == "megatron_fsdp":
        strategy_config = MegatronFSDPConfig(
            activation_checkpointing=engine_config.activation_checkpointing,
        )

    elif strategy == "ddp":
        strategy_config = DDPConfig(
            activation_checkpointing=engine_config.activation_checkpointing,
        )

    else:
        # ``_resolve_strategy_config`` gives a helpful, version-accurate error.
        strategy_config = _resolve_strategy_config(strategy)

    parallelism = ParallelismSizes(
        tp_size=engine_config.tp_size,
        pp_size=engine_config.pp_size,
        cp_size=engine_config.cp_size,
        ep_size=engine_config.ep_size,
        dp_replicate_size=engine_config.dp_replicate_size,
    )

    # MoE parallelizer config: fold in the FSDP mp_policy so EP experts share the
    # same mixed-precision policy (mirrors the pre-0.5.0 ``moe_kwargs`` logic).
    moe_parallel_config = None
    if engine_config.ep_size > 1:
        moe_kwargs = dict(engine_config.moe_config) if engine_config.moe_config else {}
        moe_kwargs.setdefault("mp_policy", mp_policy)
        moe_parallel_config = MoEParallelizerConfig(**moe_kwargs)

    distributed_setup = DistributedSetup.build(
        strategy=strategy_config,
        parallelism_sizes=parallelism,
        moe_parallel_config=moe_parallel_config,
        activation_checkpointing=engine_config.activation_checkpointing,
        world_size=world_size,
    )

    mesh_context = distributed_setup.mesh_context
    return distributed_setup, strategy_config, mesh_context.device_mesh, mesh_context.moe_mesh


def build_peft_config(model_config):
    """Build an Automodel ``PeftConfig`` from verl's flat LoRA fields, or ``None`` if disabled.

    verl gates LoRA via ``model_config.lora_rank > 0`` (FSDP-style flat fields). This maps
    those fields to Automodel 0.5.0's :class:`PeftConfig` so that
    ``NeMoAutoModelForCausalLM.from_pretrained(peft_config=...)`` injects adapters,
    freezes base weights, and flags the internal checkpointer as PEFT — all automatically.

    A ``PeftConfig`` *instance* (not a dict) is required because Automodel's
    infrastructure code mutates ``peft_config.use_triton`` and reads ``.dim``/``.alpha``
    as attributes.
    """
    lora_dict = getattr(model_config, "lora", None) or {}
    flat_rank = int(getattr(model_config, "lora_rank", 0) or 0)
    nested_rank = int(lora_dict.get("rank", 0) or 0)
    if flat_rank > 0 and nested_rank > 0 and flat_rank != nested_rank:
        raise ValueError(f"Conflicting LoRA ranks: model.lora_rank={flat_rank} vs model.lora.rank={nested_rank}")
    lora_rank = nested_rank if nested_rank > 0 else flat_rank
    if lora_rank <= 0:
        return None
    if getattr(model_config, "target_parameters", None):
        raise NotImplementedError("Automodel PeftConfig does not support target_parameters.")
    from nemo_automodel.components._peft.lora import PeftConfig

    # Read alpha/target/exclude from the active config family so hf_model.yaml's
    # nested Megatron defaults do not shadow flat model.lora_* overrides.
    use_nested = nested_rank > 0
    lora_alpha = lora_dict.get("alpha", model_config.lora_alpha) if use_nested else model_config.lora_alpha

    # verl stores exclude_modules as Optional[str] (or sequence); PeftConfig expects a list.
    raw_exclude = lora_dict.get("exclude_modules", None) if use_nested else model_config.exclude_modules
    if isinstance(raw_exclude, str):
        exclude_modules = [raw_exclude] if raw_exclude else []
    elif raw_exclude is not None:
        exclude_modules = list(raw_exclude)
    else:
        exclude_modules = []

    target_modules = lora_dict.get("target_modules", None) if use_nested else model_config.target_modules
    # hf_model.yaml's nested `lora.target_modules` defaults to Megatron-Core names;
    # fall back to "all-linear" for Automodel unless the user supplied custom targets.
    if (
        use_nested
        and not isinstance(target_modules, str)
        and list(target_modules or []) == ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
    ):
        target_modules = "all-linear"
    dropout = float(lora_dict.get("dropout", 0.0) or 0.0) if use_nested else 0.0
    match_all_linear = False
    # verl uses the "all-linear" string sentinel; Automodel's ModuleMatcher uses
    # match_all_linear=True with empty target_modules/exclude_modules, OR
    # match_all_linear=False with empty target_modules and non-empty exclude_modules
    # to match all linear layers except those excluded.
    if isinstance(target_modules, str) and target_modules == "all-linear":
        target_modules = []
        match_all_linear = not exclude_modules
    elif isinstance(target_modules, str):
        if not target_modules.strip():
            raise ValueError("target_modules must not be an empty string")
        target_modules = [target_modules]
    elif target_modules is not None:
        target_modules = list(target_modules)
    else:
        target_modules = []

    if target_modules and exclude_modules:
        raise ValueError(
            "Automodel PeftConfig does not support setting both explicit target_modules and exclude_modules; "
            "use target_modules='all-linear' with exclude_modules or specify target_modules alone."
        )

    def _expand_bare(items):
        out = []
        for item in items:
            out.append(item)
            if "." not in item and "*" not in item:
                out.append(f"*[.]{item}")
        return out

    return PeftConfig(
        dim=lora_rank,
        alpha=lora_alpha,
        target_modules=_expand_bare(target_modules),
        exclude_modules=_expand_bare(exclude_modules),
        match_all_linear=match_all_linear,
        dropout=dropout,
    )


def resolve_automodel_override_config(model_config, engine_config):
    """Unwrap ``model_config.override_config`` (handling nested ``model_config``) and resolve attention."""
    raw = getattr(model_config, "override_config", None) or {}
    inner = raw["model_config"] if isinstance(raw.get("model_config"), Mapping) else raw
    override_cfg = dict(inner)
    override_attn = override_cfg.pop("attn_implementation", None)
    if override_attn is None and inner is not raw:
        override_attn = raw.get("attn_implementation")
    effective_attn = override_attn if override_attn is not None else engine_config.attn_implementation
    return override_cfg, effective_attn


def build_automodel_model(model_config, engine_config, distributed_setup, strategy_config, device_mesh, moe_mesh):
    """Build a model using NeMoAutoModelForCausalLM.from_pretrained().

    Args:
        model_config: HFModelConfig with model path and settings.
        engine_config: AutomodelEngineConfig with distributed settings.
        distributed_setup: Resolved Automodel 0.5.0 ``DistributedSetup`` (topology +
            policy) passed to ``from_pretrained``. ``strategy_config``, ``device_mesh``
            and ``moe_mesh`` are the pre-0.5.0 decomposed views kept for callers that
            still read them directly (grad clipping, checkpointer, mesh helpers).
        strategy_config: FSDP2Config / MegatronFSDPConfig / DDPConfig.
        device_mesh: Pre-created device mesh (or None for DDP).
        moe_mesh: Pre-created MoE mesh (or None).

    Returns:
        Tuple of (model, peft_config) where peft_config is an Automodel ``PeftConfig``
        instance when LoRA is enabled (``model_config.lora_rank > 0``) or ``None``.
        The caller reuses peft_config for checkpointing and rollout weight sync.
    """
    from nemo_automodel._transformers.auto_model import NeMoAutoModelForCausalLM

    kwargs = {}

    if engine_config.enable_fp8:
        from nemo_automodel.components.quantization.fp8 import FP8Config

        kwargs["fp8_config"] = FP8Config(
            enabled=True,
            recipe_name="rowwise_with_gw_hp",
            enable_fsdp_float8_all_gather=False,
            precompute_float8_dynamic_scale_for_fsdp=False,
        )

    if engine_config.enable_compile:
        from nemo_automodel.components.utils.compile_utils import CompileConfig

        kwargs["compile_config"] = CompileConfig()

    # Qwen/Llama with ep_size<=1: use HF implementation.
    from transformers import AutoConfig

    _cfg = AutoConfig.from_pretrained(model_config.path, trust_remote_code=model_config.trust_remote_code)
    _arch = (getattr(_cfg, "architectures", None) or [""])[0].lower()
    if engine_config.ep_size <= 1 and ("qwen" in _arch or "llama" in _arch):
        kwargs["force_hf"] = True

    if engine_config.backend_config and not kwargs.get("force_hf", False):
        from nemo_automodel.components.models.common.utils import BackendConfig

        backend_kwargs = dict(engine_config.backend_config)
        kwargs["backend"] = BackendConfig(**backend_kwargs)

    override_cfg, kwargs["attn_implementation"] = resolve_automodel_override_config(model_config, engine_config)

    from verl.utils.tensor.torch_dtypes import PrecisionType

    kwargs["torch_dtype"] = (
        "auto" if engine_config.model_dtype == "auto" else PrecisionType.to_dtype(engine_config.model_dtype)
    )

    # LoRA: pass an Automodel PeftConfig instance so from_pretrained injects adapters,
    # freezes base params, and flags the internal base-weight checkpointer as PEFT.
    peft_config = build_peft_config(model_config)
    if peft_config is not None:
        kwargs["peft_config"] = peft_config

    if override_cfg:
        kwargs["config"] = override_cfg

    model = NeMoAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_config.path,
        distributed_setup=distributed_setup,
        trust_remote_code=model_config.trust_remote_code,
        **kwargs,
    )

    return model, peft_config


@torch.no_grad()
def offload_automodel_model_to_cpu(model, empty_cache=True):
    """Offload an FSDP2-wrapped model to CPU (reshard, move to CPU, optional cache clear)."""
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

    if hasattr(model, "reshard"):
        model.reshard()
    model.cpu()
    if empty_cache:
        get_torch_device().empty_cache()


@torch.no_grad()
def load_automodel_model_to_gpu(model):
    """Load model back to GPU."""
    device = get_device_id()
    model.to(device, non_blocking=True)


@torch.no_grad()
def offload_automodel_optimizer(optimizer):
    """Offload optimizer state to CPU."""
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to("cpu", non_blocking=True)


@torch.no_grad()
def load_automodel_optimizer(optimizer, device_id):
    """Load optimizer state back to GPU."""
    if not optimizer.state:
        return
    for param_group in optimizer.param_groups:
        for param in param_group["params"]:
            state = optimizer.state[param]
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device_id, non_blocking=True)


# Automodel <-> vLLM weight sync: split packed 3D MoE params into the per-expert
# 2D keys vLLM expects. See transformer_impl.get_per_tensor_param for dispatch.


def _norm_ac_ckpt(name):
    """Strip ``._checkpoint_wrapped_module.`` so module names match state_dict keys."""
    return name.replace("._checkpoint_wrapped_module.", ".")


def collect_automodel_lora_param_maps(model):
    """One module-tree walk -> (packed_expert_prefixes, moe_lora_prefixes,
    lora_linear_prefixes, moe_lora_modules, dense_lora_modules) for the
    weight-sync generator. The first three (specs / prefix sets) drive the
    non-merge two-phase split; the last two (prefix -> module) drive the
    merge path. Each is empty when the relevant types are absent or
    nemo_automodel is missing.
    """
    packed_expert_prefixes = {}
    moe_lora_prefixes = {}
    lora_linear_prefixes = set()
    moe_lora_modules = {}
    dense_lora_modules = {}

    try:
        from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE

        expert_types = (GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE)
    except ImportError:
        expert_types = ()
    try:
        from nemo_automodel.components._peft import lora_experts as _lora_experts_mod

        lora_expert_types = tuple(
            cls
            for cls in (
                getattr(_lora_experts_mod, "GroupedExpertsLoRA", None),
                getattr(_lora_experts_mod, "GroupedExpertsDeepEPLoRA", None),
            )
            if cls is not None
        )
    except ImportError:
        lora_expert_types = ()
    try:
        from nemo_automodel.components._peft.lora import LinearLoRA

        lora_linear_types = (LinearLoRA,)
    except ImportError:
        lora_linear_types = ()

    # Order matters: GroupedExpertsLoRA / GroupedExpertsDeepEPLoRA subclass the
    # corresponding base expert classes, so record their LoRA metadata first
    # while still populating packed_expert_prefixes for base/merged export.
    for name, module in model.named_modules():
        is_lora_expert = bool(lora_expert_types and isinstance(module, lora_expert_types))
        if is_lora_expert:
            norm_name = _norm_ac_ckpt(name)
            cfg = module.config
            spec = _MoELoRASpec(
                prefix=norm_name,
                moe_inter_dim=cfg.moe_inter_dim,
                is_gated=bool(getattr(module, "is_gated", True)),
            )
            for attr in ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"):
                moe_lora_prefixes[f"{norm_name}.{attr}"] = spec
            moe_lora_modules[norm_name] = module
        if is_lora_expert or (expert_types and isinstance(module, expert_types)):
            norm_name = _norm_ac_ckpt(name)
            if hasattr(module, "gate_and_up_projs"):
                gate_up_splits = (("gate_proj", "up_proj"),) if getattr(module, "is_gated", True) else (("up_proj",),)
                packed_expert_prefixes[f"{norm_name}.gate_and_up_projs"] = _PackedExpertSpec(
                    prefix=norm_name,
                    packed_attr="gate_and_up_projs",
                    splits=gate_up_splits,
                )
            if hasattr(module, "down_projs"):
                packed_expert_prefixes[f"{norm_name}.down_projs"] = _PackedExpertSpec(
                    prefix=norm_name,
                    packed_attr="down_projs",
                    splits=(("down_proj",),),
                )
            continue
        if lora_linear_types and isinstance(module, lora_linear_types):
            n = _norm_ac_ckpt(name)
            lora_linear_prefixes.add(n)
            dense_lora_modules[n] = module

    return packed_expert_prefixes, moe_lora_prefixes, lora_linear_prefixes, moe_lora_modules, dense_lora_modules


@dataclass
class _PackedExpertSpec:
    """One packed MoE base param and its split rule."""

    prefix: str
    packed_attr: str
    splits: tuple


def split_packed_expert(spec, packed_tensor, expert_id):
    """Yield ``(sub_name, 2D_tensor)`` for one expert from a packed 3D base param
    (``[n_experts, in, out]``), transposed to ``[out, in]``. Fused gate+up is
    chunked gate-then-up along the last dim.
    """
    per_expert = packed_tensor[expert_id]  # [in, out]
    for sub_names in spec.splits:
        if len(sub_names) == 1:
            yield sub_names[0] + ".weight", per_expert.t().contiguous()
        else:
            for sub_name, chunk in zip(sub_names, per_expert.chunk(len(sub_names), dim=-1), strict=False):
                yield sub_name + ".weight", chunk.t().contiguous()


@dataclass
class _MoELoRASpec:
    """Per-expert lora_A/lora_B split params for one GroupedExpertsLoRA module."""

    prefix: str
    moe_inter_dim: int
    is_gated: bool


def split_moe_lora_adapter(spec, attr, packed_tensor):
    """Yield ``(vllm_key, 2D_tensor)`` per expert from one fused 3D adapter param.

    ``attr`` is ``lora_gate_and_up_A/B`` (w1+w3) or ``lora_down_A/B`` (w2).
    Automodel stores A as ``[in, rank]`` and B as ``[rank, out]`` (for ``x @ A @ B``);
    transpose to PEFT/vLLM layout: A ``[rank, in]``, B ``[out, rank]``.
    Non-gated MoE emits only ``up_proj`` for the single input projection.
    """
    n_experts = packed_tensor.size(0)
    moe_inter_dim = spec.moe_inter_dim
    is_gated = spec.is_gated

    if attr == "lora_gate_and_up_A":
        # [n, expert_dim, lora_dim] -> [lora_dim, expert_dim].
        for i in range(n_experts):
            a = packed_tensor[i].t().contiguous()
            if is_gated:
                yield f"{spec.prefix}.{i}.gate_proj.lora_A.weight", a
                yield f"{spec.prefix}.{i}.up_proj.lora_A.weight", a.clone()
            else:
                yield f"{spec.prefix}.{i}.up_proj.lora_A.weight", a
    elif attr == "lora_gate_and_up_B":
        # [n, lora_dim, 2*moe_inter_dim] (gated) or [n, lora_dim, moe_inter_dim] (non-gated)
        # -> transpose to [moe_inter_dim, lora_dim].
        for i in range(n_experts):
            b = packed_tensor[i]
            if is_gated:
                yield f"{spec.prefix}.{i}.gate_proj.lora_B.weight", b[..., :moe_inter_dim].t().contiguous()
                yield f"{spec.prefix}.{i}.up_proj.lora_B.weight", b[..., moe_inter_dim:].t().contiguous()
            else:
                yield f"{spec.prefix}.{i}.up_proj.lora_B.weight", b[..., :moe_inter_dim].t().contiguous()
    elif attr == "lora_down_A":
        for i in range(n_experts):
            yield f"{spec.prefix}.{i}.down_proj.lora_A.weight", packed_tensor[i].t().contiguous()
    elif attr == "lora_down_B":
        for i in range(n_experts):
            yield f"{spec.prefix}.{i}.down_proj.lora_B.weight", packed_tensor[i].t().contiguous()
    else:
        raise ValueError(f"Unknown MoE LoRA adapter attr: {attr!r}")


def to_vllm_peft_dict(peft_config):
    """Translate an Automodel ``PeftConfig`` to the HF/peft dict vLLM's
    ``PEFTHelper.from_dict`` expects (``r``/``lora_alpha``/``target_modules``).
    ``match_all_linear`` or exclude-only (empty ``target_modules``) ->
    ``target_modules=None`` (vLLM treats ``None`` as "all"; ``[]`` means "nothing").
    """
    d = peft_config.to_dict()
    target_modules = d.get("target_modules") or []
    if d.get("match_all_linear") or not target_modules:
        target_modules = None
    else:
        target_set = set(target_modules)
        target_modules = [m for m in target_modules if not (m.startswith("*[.]") and m[4:] in target_set)]
    return {
        "r": d["dim"],
        "lora_alpha": d["alpha"],
        "target_modules": target_modules,
        "use_rslora": False,
        "use_dora": bool(d.get("use_dora", False)),
        "bias": "none",
    }


# --- LoRA merge (model.lora.merge=true): fold adapters into base weights -----
# On-the-fly (no in-place mutation / backup-restore): the weight-sync generator
# calls these at yield time and ``.full_tensor()`` already copies, so yielded
# tensors never alias module storage.


def _full(t, device=None):
    """Unshard a DTensor (optionally staging on ``device``) without mutating the live shard."""
    if device is not None and t.device != torch.device(device):
        t = t.to(device, non_blocking=True)
    return t.full_tensor() if isinstance(t, DTensor) else t


def merged_dense_lora_weight(module, device=None):
    """Merged weight ``base + scale*(lora_B @ lora_A)`` for a ``LinearLoRA``.

    Prefers the layer's ``materialize_effective_weight`` when available and on
    the target device; otherwise stages temporary copies on ``device`` (when
    given) and falls back to manual ``base + scale * (lora_B @ lora_A)``.
    """
    materialize = getattr(module, "materialize_effective_weight", None)
    weight = getattr(module, "weight", None)
    needs_stage = device is not None and isinstance(weight, torch.Tensor) and weight.device != torch.device(device)
    if callable(materialize) and not needs_stage:
        try:
            return _full(materialize(), device=device).detach()
        except NotImplementedError:
            pass
    w = _full(module.weight, device=device)
    a = _full(module.lora_A.weight, device=device)
    b = _full(module.lora_B.weight, device=device)
    return (w + module.scale * (b @ a)).detach()


@contextmanager
def disable_automodel_lora_adapters(model):
    """Temporarily disable Automodel LoRA adapters by zeroing module ``scale``."""
    saved_scales = []
    try:
        for module in model.modules():
            if hasattr(module, "scale") and (hasattr(module, "lora_A") or hasattr(module, "lora_gate_and_up_A")):
                if getattr(module, "use_dora", False):
                    raise NotImplementedError("disable_adapter is not supported for DoRA modules in AutomodelEngine.")
                saved_scales.append((module, module.scale))
                module.scale = 0.0
        yield
    finally:
        for module, orig_scale in saved_scales:
            module.scale = orig_scale


def merged_packed_expert_base(module, attr, device=None):
    """Merged 3D base for a ``GroupedExpertsLoRA`` module.

    ``attr`` is ``"gate_and_up_projs"`` or ``"down_projs"``. Returns the full
    ``[n_experts, ...]`` base tensor with the scaled ``(A @ B)`` delta folded
    per expert (no in-place mutation). MoE forward is ``x @ A[i] @ B[i]`` =
    ``x @ (A@B)``; base is stored untransposed ``[in, out]``, so the delta is
    ``A @ B`` (``[n,in,rank] @ [n,rank,out] -> [n,in,out]``) — NOT ``B @ A``.
    """
    if attr == "gate_and_up_projs":
        a = _full(module.lora_gate_and_up_A, device=device)
        b = _full(module.lora_gate_and_up_B, device=device)
    elif attr == "down_projs":
        a = _full(module.lora_down_A, device=device)
        b = _full(module.lora_down_B, device=device)
    else:
        raise ValueError(f"Unknown packed expert base attr: {attr!r}")
    base = _full(getattr(module, attr), device=device)
    scale = module.scale
    return (base + scale * torch.bmm(a, b)).detach()


def iter_dsv41_engram_rows(name, table, device, chunk_bytes=64 << 20):
    """Stream logical Engram rows from a row-sharded DTensor in bounded chunks."""
    if chunk_bytes <= 0:
        raise ValueError("Engram chunk_bytes must be positive")
    if not isinstance(table, DTensor) or table.device_mesh.ndim != 1 or table.placements != (Shard(0),):
        raise ValueError("Engram refit requires a one-dimensional row-owner DTensor")
    mesh = table.device_mesh
    group = mesh.get_group()
    owner_rank = mesh.get_local_rank()
    global_rows = int(table.shape[0])
    width = int(table.shape[1])
    local = table.to_local()
    owner_rows = math.ceil(global_rows / mesh.size())
    owner_ranges = [(owner * owner_rows, min((owner + 1) * owner_rows, global_rows)) for owner in range(mesh.size())]

    chunk_rows = max(1, chunk_bytes // (width * table.element_size()))
    for owner, (begin, end) in enumerate(owner_ranges):
        for start in range(begin, end, chunk_rows):
            rows = min(chunk_rows, end - start)
            if owner == owner_rank:
                chunk = local[start - begin : start - begin + rows].to(device=device).contiguous()
            else:
                chunk = torch.empty((rows, width), device=device, dtype=table.dtype)
            torch.distributed.broadcast(chunk, src=torch.distributed.get_global_rank(group, owner), group=group)
            yield f"{name}.__rows_{start}", chunk
