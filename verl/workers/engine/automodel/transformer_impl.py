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

"""Automodel (nemo_automodel) engine for verl SFT training.

This engine delegates model building, parallelization, optimizer sharding,
LR scheduling, gradient clipping, and checkpointing to Automodel's
infrastructure while using verl's training loop, data pipeline, and loss function.
"""

import logging
import os
import re
from contextlib import nullcontext
from typing import Any, Callable, Optional

import torch
import torch.distributed
from huggingface_hub.constants import HF_HUB_CACHE
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.components.training.utils import (
    prepare_for_final_backward,
    prepare_for_grad_accumulation,
    scale_grads_and_clip_grad_norm,
)
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_map_only

import verl.utils.tensor.torch_functional as verl_F
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.distributed.determinism import enable_full_determinism
from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import convert_weight_keys, extract_multi_modal_inputs
from verl.utils.tensor.torch_functional import logprobs_from_logits
from verl.workers.config import AutomodelEngineConfig, AutomodelOptimizerConfig, CheckpointConfig, HFModelConfig

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from .utils import (
    build_automodel_model,
    build_distributed_config_from_engine_config,
    collect_automodel_lora_param_maps,
    disable_automodel_lora_adapters,
    get_dp_group_size,
    get_dp_rank,
    get_pp_rank,
    get_tp_rank,
    iter_dsv41_engram_rows,
    load_automodel_model_to_gpu,
    load_automodel_optimizer,
    maybe_fully_shard_optimizer,
    merged_dense_lora_weight,
    merged_packed_expert_base,
    offload_automodel_model_to_cpu,
    offload_automodel_optimizer,
    resolve_automodel_override_config,
    split_moe_lora_adapter,
    split_packed_expert,
    to_vllm_peft_dict,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_EXPERT_LORA_LEAF = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
_EXPERT_LORA_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:mlp|ffn)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(lora_[AB]\..*)$"
)


def _ckpt_rename_expert_lora_leaf(key: str) -> str:
    m = _EXPERT_LORA_RE.match(key)
    if m is None:
        return key
    layer, expert, proj, lora_tail = m.group(1), m.group(2), m.group(3), m.group(4)
    return f"layers.{layer}.ffn.experts.{expert}.{_EXPERT_LORA_LEAF[proj]}.{lora_tail}"


class AutomodelEngine(BaseEngine):
    """Engine implementation using Automodel for distributed training."""

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: AutomodelEngineConfig,
        optimizer_config: AutomodelOptimizerConfig,
        checkpoint_config: CheckpointConfig,
        **kwargs,
    ):
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self._rollout_weight_quantizer = None

        if not self.model_config.use_remove_padding or not self.engine_config.use_remove_padding:
            raise ValueError("AutomodelEngine only supports `use_remove_padding=True`.")
        if (
            getattr(getattr(self.model_config, "hf_config", None), "model_type", None) == "deepseek_v41"
            and self.engine_config.cp_size > 1
        ):
            raise NotImplementedError("DeepSeek V4.1 context parallelism (cp_size > 1) is not yet supported.")

        self.mode = None
        self.rank = torch.distributed.get_rank()

        # Apply compatibility patches early in the process
        from nemo_automodel._transformers.utils import apply_cache_compatibility_patches
        from nemo_automodel.shared.te_patches import apply_te_patches

        apply_cache_compatibility_patches()
        apply_te_patches()

        world_size = torch.distributed.get_world_size()
        (
            self.distributed_setup,
            self.distributed_config,
            self.device_mesh,
            self.moe_mesh,
        ) = build_distributed_config_from_engine_config(self.engine_config, world_size)

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload

        _offload_policy = getattr(getattr(self.distributed_setup, "strategy_config", None), "offload_policy", None)
        self._fsdp_native_offload = _offload_policy is not None
        if self.engine_config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.engine_config.use_torch_compile
            else entropy_from_logits
        )

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def initialize(self):
        """Build the model, optimizer, LR scheduler, and checkpointer using Automodel infrastructure."""
        self.module, self.peft_config = build_automodel_model(
            self.model_config,
            self.engine_config,
            self.distributed_setup,
            self.distributed_config,
            self.device_mesh,
            self.moe_mesh,
        )
        from torch.distributed.fsdp import FSDPModule

        self._has_fsdp_mp_policy = getattr(self.distributed_config, "mp_policy", None) is not None and any(
            isinstance(m, FSDPModule) for m in self.module.modules()
        )
        log_gpu_memory_usage("After Automodel model build", logger=logger)

        if not self.engine_config.forward_only:
            self.optimizer = self._build_optimizer(self.module)
            # maybe shard optimizer for MegatronFSDP
            maybe_fully_shard_optimizer(self.module, self.optimizer, self.distributed_config)
            self.lr_scheduler = self._build_lr_scheduler(self.optimizer)
        else:
            self.optimizer = None
            self.lr_scheduler = None
        self._build_checkpointer()

        # Load a pre-trained standalone LoRA adapter before training starts (when
        # resuming a run, load_checkpoint restores the full run checkpoint later).
        adapter_path = getattr(self.model_config, "lora_adapter_path", None)
        if adapter_path is not None:
            if self.peft_config is None:
                raise ValueError(
                    "model.lora_adapter_path requires LoRA to be enabled "
                    "(set model.lora_rank > 0 or model.lora.rank > 0)."
                )
            from verl.utils.misc.fs import copy_to_local

            local_adapter_path = copy_to_local(adapter_path, use_shm=self.model_config.use_shm)
            self.checkpointer.load_model(self.module, local_adapter_path)

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)
        torch.cuda.empty_cache()

    def _build_optimizer(self, module):
        """Build optimizer via Automodel's build_optimizer."""
        from nemo_automodel.components.optim.optimizer import build_optimizer as automodel_build_optimizer

        config = self.optimizer_config

        optimizer_name = f"{config.optimizer_impl}.{config.optimizer}"
        opt_kwargs = {
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "eps": config.eps,
            "betas": list(config.betas),
        }

        if config.master_weights:
            opt_kwargs["master_weights"] = config.master_weights
        if config.store_param_remainders:
            opt_kwargs["store_param_remainders"] = config.store_param_remainders

        _short_to_torch = {"bf16": "torch.bfloat16", "fp32": "torch.float32", "fp16": "torch.float16"}
        for attr in ("exp_avg_dtype", "exp_avg_sq_dtype", "master_weight_dtype"):
            val = getattr(config, attr, None)
            if val is not None:
                opt_kwargs[attr] = _short_to_torch.get(val, val)

        if config.override_optimizer_config:
            opt_kwargs.update(config.override_optimizer_config)

        optimizers = automodel_build_optimizer(module, (optimizer_name, opt_kwargs), device_mesh=self.device_mesh)
        assert len(optimizers) == 1, f"Expected 1 optimizer, got {len(optimizers)}"
        return optimizers[0]

    def _build_lr_scheduler(self, optimizer):
        cfg = self.optimizer_config
        total_steps = cfg.total_training_steps
        num_warmup_steps = cfg.lr_warmup_steps

        if num_warmup_steps <= 0:
            num_warmup_steps = int(cfg.lr_warmup_steps_ratio * total_steps)

        base_lr = cfg.lr
        init_lr_ratio = cfg.init_lr_ratio if cfg.init_lr_ratio is not None else 0.1
        min_lr_ratio = cfg.min_lr_ratio if cfg.min_lr_ratio is not None else 0.01

        if self.rank == 0:
            print(
                f"Automodel LR Scheduler: total_steps={total_steps}, warmup={num_warmup_steps}, "
                f"decay_style={cfg.lr_scheduler_type}, init_lr={base_lr * init_lr_ratio:.2e}, "
                f"max_lr={base_lr:.2e}, min_lr={base_lr * min_lr_ratio:.2e}"
            )

        scheduler = OptimizerParamScheduler(
            optimizer=optimizer,
            init_lr=base_lr * init_lr_ratio,
            max_lr=base_lr,
            min_lr=base_lr * min_lr_ratio,
            lr_warmup_steps=num_warmup_steps,
            lr_decay_steps=total_steps,
            lr_decay_style=cfg.lr_scheduler_type,
            start_wd=cfg.weight_decay,
            end_wd=cfg.weight_decay,
            wd_incr_steps=total_steps,
            wd_incr_style=getattr(cfg, "wd_incr_style", "constant"),
        )
        return scheduler

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        batch_num_tokens = data["loss_mask"].sum().to(get_device_id())
        torch.distributed.all_reduce(
            batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
        )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()

        if not forward_only:
            prepare_for_grad_accumulation([self.module])

            # Set MoE aux loss backward scale to counteract FSDP's gradient allreduce.
            if self.engine_config.ep_size > 1:
                from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

                MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(
                    float(get_dp_group_size(self.device_mesh, include_cp=True))
                )

        num_micro_batches = len(micro_batches)
        for i, micro_batch in enumerate(micro_batches):
            # Signal final backward for MoE
            if not forward_only and i == num_micro_batches - 1:
                prepare_for_final_backward([self.module])

            with ctx:
                loss, meta_info = self.forward_step(micro_batch, loss_function=loss_function, forward_only=forward_only)
                if not forward_only:
                    loss.backward()
            output_lst.append(meta_info)

        return postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    def optimizer_step(self):
        grad_norm = scale_grads_and_clip_grad_norm(
            max_grad_norm=self.optimizer_config.clip_grad,
            model_parts=[self.module],
            norm_type=2.0,
            pp_enabled=False,
            device_mesh=self.device_mesh,
            moe_mesh=self.moe_mesh,
            ep_axis_name="ep" if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names else None,
            pp_axis_name=None,
            foreach=True,
            num_label_tokens=None,
            dp_group_size=get_dp_group_size(self.device_mesh, include_cp=True),
        )

        if isinstance(grad_norm, torch.Tensor):
            grad_norm_val = grad_norm.item()
        else:
            grad_norm_val = float(grad_norm)

        # If grad_norm is not finite, skip the update
        if not torch.isfinite(torch.tensor(grad_norm_val)):
            print(f"WARN: grad_norm is not finite: {grad_norm_val}")
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
            # Keep base routing buffers frozen during LoRA runs so colocated
            # reference inference and PEFT-only checkpoints remain consistent.
            if self.peft_config is None and hasattr(self.module, "update_moe_gate_bias"):
                self.module.update_moe_gate_bias()

        return grad_norm_val

    def lr_scheduler_step(self):
        """Step Automodel's OptimizerParamScheduler and return current LR."""
        self.lr_scheduler.step(increment=1)
        lr = self.optimizer.param_groups[0]["lr"]
        return lr

    def get_data_parallel_rank(self):
        if self.device_mesh is not None:
            return self.device_mesh.get_local_rank("dp")
        return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        if self.device_mesh is not None:
            return self.device_mesh["dp"].size()
        return torch.distributed.get_world_size()

    def get_data_parallel_group(self):
        if self.device_mesh is not None:
            return self.device_mesh.get_group(mesh_dim="dp")
        return torch.distributed.group.WORLD

    def disable_adapter(self):
        """Temporarily disable LoRA adapters so reference inference uses frozen base weights."""
        if getattr(self, "peft_config", None) is None or getattr(self, "module", None) is None:
            return nullcontext()
        return disable_automodel_lora_adapters(self.module)

    def is_mp_src_rank_with_outputs(self):
        if self.device_mesh is not None and "tp" in self.device_mesh.mesh_dim_names:
            if self.device_mesh["tp"].size() > 1:
                return self.device_mesh.get_local_rank("tp") == 0
        return True

    def train_mode(self, **kwargs):
        return AutomodelTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        return AutomodelEvalModeCtx(self, **kwargs)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if self.engine_config.forward_only:
            return

        device_name = get_device_name()
        assert device in (device_name, "cpu")

        # FSDP2 CPUOffloadPolicy owns param placement (host->device per layer
        # all-gather during forward, freed per reshard_after_forward). A manual
        # model.to(cuda) would materialize the whole shard on GPU at once and,
        # for SequenceParallel-sharded leaves like model.norm, leave the DTensor
        # on cuda — which FSDP2's lazy_init _validate_cpu_offload_params rejects.
        # Skip the manual load/offload entirely; FSDP2 handles placement.
        if self._fsdp_native_offload:
            return

        if device == device_name:
            if model:
                load_automodel_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_automodel_optimizer(self.optimizer, get_device_id())
        elif device == "cpu":
            if model:
                offload_automodel_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_automodel_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def _build_checkpointer(self):
        is_peft = self.peft_config is not None
        ckpt_config = CheckpointingConfig(
            enabled=True,
            checkpoint_dir="checkpoints/",
            model_save_format="safetensors",
            model_cache_dir=HF_HUB_CACHE,
            model_repo_id=self.model_config.path,
            save_consolidated=True,
            is_peft=is_peft,
        )
        self.checkpointer = Checkpointer(
            config=ckpt_config,
            dp_rank=get_dp_rank(self.device_mesh, include_cp=True),
            tp_rank=get_tp_rank(self.device_mesh),
            pp_rank=get_pp_rank(self.device_mesh),
            moe_mesh=self.moe_mesh,
        )

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """Save model, optimizer, and LR scheduler using Automodel's Checkpointer."""
        origin_module_device = next(self.module.parameters()).device.type
        if not self._fsdp_native_offload and (self._is_offload_param or origin_module_device == "cpu"):
            load_automodel_model_to_gpu(self.module)

        # Save model weights
        self.checkpointer.save_model(self.module, local_path, peft_config=self.peft_config)

        # Save optimizer and LR scheduler state
        if self.optimizer is not None:
            scheduler_list = [self.lr_scheduler] if self.lr_scheduler is not None else None
            self.checkpointer.save_optimizer(self.optimizer, self.module, local_path, scheduler=scheduler_list)

        torch.distributed.barrier()
        if self._is_offload_param and not self._fsdp_native_offload:
            offload_automodel_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """Load model, optimizer, and LR scheduler using Automodel's Checkpointer."""
        if self._is_offload_param and not self._fsdp_native_offload:
            load_automodel_model_to_gpu(self.module)

        model_path = os.path.join(local_path, "model")
        if not os.path.isdir(model_path):
            model_path = local_path
        self.checkpointer.load_model(self.module, model_path)

        if self.optimizer is not None:
            scheduler_list = [self.lr_scheduler] if self.lr_scheduler is not None else None
            self.checkpointer.load_optimizer(self.optimizer, self.module, local_path, scheduler=scheduler_list)

        torch.distributed.barrier()
        if self._is_offload_param and not self._fsdp_native_offload:
            offload_automodel_model_to_cpu(self.module)

        if self._is_offload_optimizer and not self._fsdp_native_offload and self.optimizer is not None:
            offload_automodel_optimizer(self.optimizer)

    def get_per_tensor_param(self, layered_summon=False, base_sync_done=False, **kwargs):
        if not self._is_offload_param:
            load_automodel_model_to_gpu(self.module)

        raw_module = (
            self.module.module if isinstance(self.module, torch.nn.parallel.DistributedDataParallel) else self.module
        )
        # Check live parameter trainability before state_dict() detaches tensors.
        has_trainable_engram = any(
            p.requires_grad for n, p in raw_module.named_parameters() if n.endswith(".engram.embed.weight")
        )
        params = raw_module.state_dict()
        params = convert_weight_keys(params, getattr(raw_module, "_fsdp_wrapped_module", raw_module))

        # Drop parametrization metadata (e.g. Moonlight MLA ``*_extra_state``) — no
        # matching vLLM param, would KeyError during weight sync.
        params = {k: v for k, v in params.items() if "_extra_state" not in k}

        merge_lora = self.peft_config is not None and self.model_config.lora.get("merge", False)

        _all_param_keys = list(params.keys())

        if self.peft_config is not None and not merge_lora:
            # Two-phase adapter sync: base_sync_done=False streams the whole base
            # model (load_format=dummy), base_sync_done=True yields adapter-only
            # params + peft_config for vLLM add_lora.
            if base_sync_done:
                params = {k: v for k, v in params.items() if "lora_" in k}
            else:
                params = {k: v for k, v in params.items() if "lora_" not in k}

        # One tree walk -> packed base expert specs (phase-1 split), MoE LoRA specs
        # (phase-2 split), patched-linear prefixes (phase-1 _remap), and module
        # refs for the merge path.
        (
            packed_expert_prefixes,
            moe_lora_prefixes,
            lora_linear_prefixes,
            moe_lora_modules,
            dense_lora_modules,
        ) = collect_automodel_lora_param_maps(raw_module)

        if merge_lora:
            _sd_adapter = getattr(raw_module, "state_dict_adapter", None)
            per_tensor_param = self._merged_lora_param_generator(
                params,
                moe_lora_modules,
                dense_lora_modules,
                packed_expert_prefixes,
                _sd_adapter,
                has_trainable_engram=has_trainable_engram,
            )
            if self._rollout_weight_quantizer is not None:
                per_tensor_param = self._rollout_weight_quantizer(per_tensor_param)
            return per_tensor_param, None

        def param_generator():
            lora_base_sync = self.peft_config is not None and not base_sync_done

            _sd_adapter = getattr(raw_module, "state_dict_adapter", None)
            _has_ckpt_rename = _sd_adapter is not None and hasattr(_sd_adapter, "convert_single_tensor_to_hf")

            _lora_linear_module_names = set()
            _expert_split_leaves = set()
            if lora_base_sync:
                for _k in _all_param_keys:
                    if _k.endswith(".lora_A.weight"):
                        _lora_linear_module_names.add(_k[: -len(".lora_A.weight")])
                for _spec in packed_expert_prefixes.values():
                    for _sub_names in _spec.splits:
                        _expert_split_leaves.update(_sub_names)

            def _add_base_layer(key):
                """Insert ``.base_layer`` before the leaf of a LoRA-wrapped linear.

                Operates on *internal* names (pre-adapter-rename): the DSV4 adapter's
                rename table preserves a mid-name ``.base_layer`` segment, so adding
                it here survives the conversion to checkpoint layout.
                """
                if not lora_base_sync:
                    return key
                # lm_head/embed are not LinearBase (ParallelLMHead/VocabParallelEmbedding).
                if key.endswith("lm_head.weight") or key.endswith("embed_tokens.weight"):
                    return key
                module_k, _, _param_leaf = key.rpartition(".")
                _, _, mod_leaf = module_k.rpartition(".")
                if module_k in _lora_linear_module_names:
                    return f"{module_k}.base_layer.{_param_leaf}"
                if mod_leaf in _expert_split_leaves:
                    for prefix in lora_linear_prefixes:
                        if key.startswith(prefix + "."):
                            return f"{prefix}.base_layer.{key[len(prefix) + 1 :]}"
                    return f"{module_k}.base_layer.{key[len(module_k) + 1 :]}"
                return key

            for name, param in params.items():
                if getattr(
                    getattr(self.module, "config", None), "model_type", None
                ) == "deepseek_v41" and name.endswith(".engram.embed.weight"):
                    if not has_trainable_engram:
                        # Frozen Engram tables (e.g. LoRA) are loaded directly from
                        # safetensors on the rollout side (_sync_engram_weights_if_needed),
                        # which also works under layerwise reload.
                        continue
                    device = torch.device(get_device_name(), get_device_id())
                    owner_tables = (
                        _sd_adapter.convert_single_tensor_to_hf(name, param) if _has_ckpt_rename else [(name, param)]
                    )
                    for hf_key, owner_table in owner_tables:
                        yield from iter_dsv41_engram_rows(hf_key, owner_table, device)
                    continue
                # Stage a temporary GPU copy, preserving any offloaded CPU shard/tensor.
                staged = param.to(get_device_name(), non_blocking=True)
                unsharded_tensor = staged.full_tensor() if isinstance(staged, DTensor) else staged
                # Phase 2: split MoE adapter params into per-expert lora_A/lora_B.
                moe_lora_spec = moe_lora_prefixes.get(name)
                if moe_lora_spec is not None and unsharded_tensor.dim() == 3:
                    is_dsv4 = getattr(getattr(self.module, "config", None), "model_type", None) in (
                        "deepseek_v4",
                        "deepseek_v41",
                    )
                    for lora_key, lora_tensor in split_moe_lora_adapter(
                        moe_lora_spec, name.rsplit(".", 1)[-1], unsharded_tensor
                    ):
                        if _has_ckpt_rename and is_dsv4:
                            lora_key = _ckpt_rename_expert_lora_leaf(lora_key)
                        yield lora_key, lora_tensor
                    continue
                # Phase 1 base sync.
                if _has_ckpt_rename:
                    is_packed_expert = packed_expert_prefixes.get(name) is not None and unsharded_tensor.dim() == 3
                    if not is_packed_expert:
                        ckpt_name = _add_base_layer(name)
                        for hf_key, hf_tensor in _sd_adapter.convert_single_tensor_to_hf(ckpt_name, unsharded_tensor):
                            hf_tensor = hf_tensor.contiguous()
                            yield hf_key, hf_tensor
                    else:
                        for hf_key, hf_tensor in _sd_adapter.convert_single_tensor_to_hf(name, unsharded_tensor):
                            if lora_base_sync:
                                head, _, leaf = hf_key.rpartition(".")
                                hf_key = f"{head}.base_layer.{leaf}"
                            hf_tensor = hf_tensor.contiguous()
                            yield hf_key, hf_tensor
                    # Release the full expert layer before gathering the next parameter.
                    del unsharded_tensor
                    continue
                # Phase 1: split packed MoE base tensors into per-expert keys.
                spec = packed_expert_prefixes.get(name)
                if spec is not None and unsharded_tensor.dim() == 3:
                    for expert_id in range(unsharded_tensor.size(0)):
                        for sub_name, sub_tensor in split_packed_expert(spec, unsharded_tensor, expert_id):
                            yield _add_base_layer(f"{spec.prefix}.{expert_id}.{sub_name}"), sub_tensor
                    del unsharded_tensor
                    continue
                yield _add_base_layer(name), unsharded_tensor

        # Both phases return non-null peft_config so the rollout routes phase-1
        # base keys and phase-2 adapter tensors through resolve_weight_name
        # (same path FSDP/Megatron use). The resolver keeps .base_layer. for
        # strict loaders and strips it for flat loaders, so _remap's suffixed
        # keys reconcile across architectures. Phase 2 short-circuits to add_lora.
        peft_config_dict = to_vllm_peft_dict(self.peft_config) if self.peft_config is not None else None
        per_tensor_param = param_generator()
        # Phase 2 ships only LoRA adapters, which vLLM add_lora takes in high precision.
        adapter_only = self.peft_config is not None and base_sync_done
        if self._rollout_weight_quantizer is not None and not adapter_only:
            per_tensor_param = self._rollout_weight_quantizer(per_tensor_param)
        return per_tensor_param, peft_config_dict

    def set_rollout_weight_quantizer(self, quantizer) -> None:
        self._rollout_weight_quantizer = quantizer

    def _merged_lora_param_generator(
        self,
        params,
        moe_lora_modules,
        dense_lora_modules,
        packed_expert_prefixes,
        sd_adapter=None,
        has_trainable_engram=False,
    ):
        """Stream full HF-keyed base params with LoRA adapters folded in
        (``model.lora.merge=true``). Returns ``peft_config=None`` — the rollout
        has ``enable_lora`` disabled and expects a standard weight update."""
        _has_ckpt_rename = sd_adapter is not None and hasattr(sd_adapter, "convert_single_tensor_to_hf")
        device = torch.device(get_device_name(), get_device_id())

        def _stage_full(tensor):
            staged = tensor.to(device, non_blocking=True) if tensor.device != device else tensor
            return staged.full_tensor() if isinstance(staged, DTensor) else staged

        def _to_hf(internal_name, tensor):
            if _has_ckpt_rename:
                for hf_key, hf_tensor in sd_adapter.convert_single_tensor_to_hf(internal_name, tensor):
                    yield hf_key, hf_tensor.contiguous()
            else:
                yield internal_name, tensor

        for name, param in params.items():
            if "lora_" in name:
                continue  # adapters folded into the base below; skip standalone.
            if getattr(getattr(self.module, "config", None), "model_type", None) == "deepseek_v41" and name.endswith(
                ".engram.embed.weight"
            ):
                if not has_trainable_engram:
                    continue
                owner_tables = (
                    sd_adapter.convert_single_tensor_to_hf(name, param) if _has_ckpt_rename else [(name, param)]
                )
                for hf_key, owner_table in owner_tables:
                    yield from iter_dsv41_engram_rows(hf_key, owner_table, device)
                continue
            # Dense LinearLoRA base weight: fold base + scale*(B@A).
            base_leaf = name.rsplit(".", 1)[-1]
            prefix = name[: -len(base_leaf) - 1] if "." in name else ""
            if base_leaf == "weight" and prefix in dense_lora_modules:
                merged = merged_dense_lora_weight(dense_lora_modules[prefix], device=device)
                yield from _to_hf(name, merged)
                del merged
                continue
            # Packed MoE expert base (LoRA or non-LoRA).
            spec = packed_expert_prefixes.get(name)
            if spec is not None:
                if prefix in moe_lora_modules:
                    full_tensor = merged_packed_expert_base(moe_lora_modules[prefix], base_leaf, device=device)
                else:
                    full_tensor = _stage_full(param)
                if _has_ckpt_rename:
                    yield from _to_hf(name, full_tensor)
                else:
                    for expert_id in range(full_tensor.size(0)):
                        for sub_name, sub_tensor in split_packed_expert(spec, full_tensor, expert_id):
                            yield from _to_hf(f"{spec.prefix}.{expert_id}.{sub_name}", sub_tensor)
                del full_tensor
                continue
            unsharded = _stage_full(param)
            yield from _to_hf(name, unsharded)
            del unsharded


class AutomodelEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: AutomodelEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, AutomodelEngine)
        super().__enter__()
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, AutomodelEngine)
        # Reshard the root FSDP module
        if hasattr(self.engine.module, "reshard"):
            self.engine.module.reshard()
        super().__exit__(exc_type, exc_value, traceback)


class AutomodelTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: AutomodelEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, AutomodelEngine)
        super().__enter__()
        self.engine.module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, AutomodelEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend=["automodel"], device=["cuda"])
class AutomodelEngineWithLMHead(AutomodelEngine):
    """Automodel engine for language model with LM head training."""

    def prepare_model_inputs(self, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        if not use_remove_padding:
            raise ValueError("AutomodelEngineWithLMHead only supports `use_remove_padding=True`.")
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        temperature = micro_batch["temperature"]
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"

        multi_modal_inputs = extract_multi_modal_inputs(micro_batch.get("multi_modal_inputs", []))
        input_ids = micro_batch["input_ids"]
        position_ids = micro_batch["position_ids"]

        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]

        output_args = {}

        temperature_rmpad = verl_F.expand_as_nested(temperature, input_ids).values()
        temperature_rmpad = temperature_rmpad.unsqueeze(0)

        input_ids_rmpad = input_ids.values().unsqueeze(0)
        if position_ids.dim() == 3:
            position_ids_rmpad = position_ids.values().unsqueeze(1)
        else:
            position_ids_rmpad = position_ids.values().unsqueeze(0)

        input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

        input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)
        temperature_rmpad = temperature_rmpad.squeeze(0)
        output_args["input_ids_rmpad_rolled"] = input_ids_rmpad_rolled
        output_args["temperature_rmpad"] = temperature_rmpad

        model_inputs = {
            "input_ids": input_ids_rmpad,
            "attention_mask": None,
            "position_ids": position_ids_rmpad,
        }

        cu_seqlens = input_ids.offsets().to(torch.int32)
        model_inputs["cu_seqlens"] = cu_seqlens.unsqueeze(0)
        # TE additionally needs the THD layout metadata.
        _, effective_attn = resolve_automodel_override_config(self.model_config, self.engine_config)
        if effective_attn == "te":
            max_seqlen = cu_seqlens.diff().max().item()
            model_inputs["qkv_format"] = "thd"
            model_inputs["max_seqlen"] = max_seqlen
        if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4":
            model_inputs["qkv_format"] = "thd"
            model_inputs["seq_lens"] = cu_seqlens.diff().unsqueeze(0)

        model_inputs.update(tree_map_only(torch.Tensor, lambda value: value.to(input_ids.device), multi_modal_inputs))

        return model_inputs, output_args

    def prepare_model_outputs(self, output, output_args, micro_batch: TensorDict):
        use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
        if not use_remove_padding:
            raise ValueError("AutomodelEngineWithLMHead only supports `use_remove_padding=True`.")
        pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        assert pad_mode == DatasetPadMode.NO_PADDING, f"pad_mode {pad_mode} not supported"
        calculate_entropy = tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False)

        if isinstance(output, torch.Tensor):
            from types import SimpleNamespace

            output = SimpleNamespace(logits=output)

        model_output = {}
        input_ids = micro_batch["input_ids"]

        input_ids_rmpad_rolled = output_args["input_ids_rmpad_rolled"]
        temperature_rmpad = output_args["temperature_rmpad"]

        # Automodel forwards return logits rather than verl's monkey-patched fused
        # log_probs/entropy outputs, so always compute them from logits.
        logits_rmpad = output.logits.squeeze(0)
        # With TP, logits are DTensors sharded on vocab dim; gather for log_softmax.
        if isinstance(logits_rmpad, DTensor):
            logits_rmpad = logits_rmpad.full_tensor()
        logits_rmpad = logits_rmpad / temperature_rmpad.clamp(min=1e-8).unsqueeze(-1).to(logits_rmpad.dtype)

        inplace_backward = not calculate_entropy
        log_probs = logprobs_from_logits(
            logits=logits_rmpad,
            labels=input_ids_rmpad_rolled,
            inplace_backward=inplace_backward,
        )

        if calculate_entropy:
            if not self.engine_config.entropy_checkpointing:
                if self.engine_config.entropy_from_logits_with_chunking:
                    entropy_rmpad = self.compute_entropy_from_logits(
                        logits_rmpad,
                        chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                    )
                else:
                    entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)
            else:
                entropy_rmpad = torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)

        cu_seqlens = input_ids.offsets()
        log_probs = torch.nested.nested_tensor_from_jagged(log_probs, cu_seqlens)
        if calculate_entropy:
            entropy = torch.nested.nested_tensor_from_jagged(entropy_rmpad, cu_seqlens)

        model_output["log_probs"] = log_probs
        if calculate_entropy:
            model_output["entropy"] = entropy

        return model_output

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only):
        """Run forward pass, compute loss, and return outputs."""
        device_name = get_device_name()
        micro_batch = micro_batch.to(get_device_id())
        model_inputs, output_args = self.prepare_model_inputs(micro_batch=micro_batch)

        if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v41":
            # DeepSeek V4.1 takes packed document lengths via `seq_lens` for text-only
            # batches (not `cu_seqlens`, and not combined with `pixel_values`).
            cu_seqlens = model_inputs.pop("cu_seqlens", None)
            model_inputs.pop("max_seqlen", None)
            if model_inputs.get("pixel_values") is None:
                if cu_seqlens is not None:
                    model_inputs["seq_lens"] = cu_seqlens.diff()
            else:
                if cu_seqlens is not None and cu_seqlens.numel() > 2:
                    raise NotImplementedError(
                        "DeepSeek V4.1 image batches require one sample per micro-batch "
                        "(set actor_rollout_ref.actor.use_dynamic_bsz=false, "
                        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1, "
                        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1, "
                        "and actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 "
                        "when reference policy / KL is enabled)."
                    )
                model_inputs.pop("qkv_format", None)
            model_inputs["position_ids"] = None
        else:
            model_inputs["use_cache"] = False
        autocast_ctx = (
            nullcontext()
            if getattr(self, "_has_fsdp_mp_policy", False)
            else torch.autocast(device_type=device_name, dtype=torch.bfloat16)
        )
        with autocast_ctx:
            raw_output = self.module(**model_inputs)

        model_output = self.prepare_model_outputs(output=raw_output, output_args=output_args, micro_batch=micro_batch)

        if loss_function is not None:
            loss, metrics = loss_function(
                model_output=model_output, data=micro_batch, dp_group=self.get_data_parallel_group()
            )
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device_name)
            metrics = {}

        # Detach before this lands in forward_backward_batch's output_lst; see detach_tree.
        output = {
            "model_output": detach_tree(model_output),
            "loss": loss.detach().item(),
            "metrics": metrics,
        }

        return loss, output
