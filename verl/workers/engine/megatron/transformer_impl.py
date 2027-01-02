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

import inspect
import logging
import os
from functools import partial
from typing import Any, Callable, ContextManager, Iterator

import torch
import torch.distributed
from megatron.core import parallel_state as mpu
from megatron.core.package_info import __version__
from megatron.core.pipeline_parallel import get_forward_backward_func
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.utils.tensor.torch_functional as verl_F
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.distributed.device import get_device_id, get_device_name, get_torch_device
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import extract_multi_modal_inputs
from verl.utils.tensor.seqlen_balancing import restore_dynamic_batch, roundup_divisible
from verl.workers.config import CheckpointConfig, HFModelConfig, McoreEngineConfig, McoreOptimizerConfig
from verl.workers.engine.megatron.models.util import get_thd_padding_alignment, get_thd_quant_align_size
from verl.workers.engine.megatron.patch.mtp_patch import patch_engine_mtp
from verl.workers.engine.megatron.patch.router_replay_patch import (
    RouterReplay,
    RouterReplayAction,
    apply_router_replay_patch,
)
from verl.workers.engine.megatron.utils.checkpoint_manager import MegatronCheckpointManager
from verl.workers.engine.megatron.utils.dynamic_cp_scheduler import (
    DCP_GROUP_LEADER,
    DCP_LOCAL_NUM_TOKENS,
    DCP_PADDING_MASK,
    DCP_SAMPLE_IDS,
    DynamicCPScheduler,
    get_megatron_dynamic_cp_scheduler_cls,
    postprocess_dynamic_cp_batch,
)
from verl.workers.engine.megatron.utils.megatron_utils import (
    check_mtp_config,
    copy_megatron_model_to_cpu,
    get_megatron_module_device,
    get_megatron_mtp_loss,
    load_mcore_dist_weights,
    load_megatron_model_to_gpu,
    load_megatron_optimizer,
    offload_megatron_model_to_cpu,
    offload_megatron_optimizer,
    register_megatron_training_hooks,
    restore_megatron_model_from_cpu,
    unwrap_model,
)
from verl.workers.engine.megatron.utils.peft_utils import build_peft_config_for_vllm
from verl.workers.engine.megatron.utils.pipeline_parallel import make_batch_generator
from verl.workers.engine.megatron.utils.router_replay_utils import (
    RouterReplayHelper,
    align_r3_router_replay_data,
    build_r3_replay_mask,
    merge_nested_router_maps,
    merge_router_topk_indices,
    pp_gather,
    reorder_and_merge_vpp_layers,
    set_model_router_replay_action,
    set_router_replay_data,
)
from verl.workers.engine.megatron.utils.tensor_parallel import (
    vocab_parallel_entropy,
    vocab_parallel_entropy_with_chunking,
    vocab_parallel_log_probs_from_logits,
    vocab_parallel_sum_pi_squared,
)

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from .utils.megatron_utils import set_random_seed

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _resolve_fused_temperature(temperature: float | torch.Tensor) -> float:
    """Return the scalar temperature required by fused linear cross entropy."""
    values = torch.as_tensor(temperature).detach().flatten()
    if values.numel() == 0 or not torch.isfinite(values).all().item():
        raise ValueError("temperature must contain finite values")
    if not torch.all(values == values[0]).item():
        raise NotImplementedError(
            "Megatron fused kernels require a uniform temperature; set use_fused_kernels=False "
            "for per-sample temperatures."
        )
    return max(float(values[0].item()), 1e-8)


def _validate_dcp_world_size(dpcp_size: int) -> None:
    """Validate the topology accepted by Megatron-Core's dynamic group builder."""
    if dpcp_size < 2 or dpcp_size % 2 != 0:
        raise ValueError(
            f"Dynamic CP requires the DPxCP world size to be an even integer of at least two, got DPxCP={dpcp_size}."
        )


def _check_dcp_unsupported_features(engine_config, model_config, tf_config=None, batch=None) -> None:
    """Validate DCP capabilities as model, transformer, and batch state become available."""
    if not engine_config.dynamic_context_parallel:
        return
    if engine_config.pad_to_length:
        raise NotImplementedError("dynamic_context_parallel does not support pad_to_length")
    if model_config.model_type == "value_model":
        raise NotImplementedError("Dynamic CP currently supports language models only")
    if hasattr(model_config.hf_config, "vision_config"):
        raise NotImplementedError("Dynamic CP does not support multimodal models")
    if engine_config.virtual_pipeline_model_parallel_size not in (None, 1):
        raise NotImplementedError("Dynamic CP does not support virtual pipeline parallelism")

    if tf_config is not None:
        if getattr(tf_config, "fp8", None) not in (None, False):
            raise NotImplementedError("Dynamic CP does not support FP8 training")
        if engine_config.router_replay.mode != "disabled" and getattr(tf_config, "moe_router_fusion", False):
            raise NotImplementedError("Dynamic CP router replay requires moe_router_fusion=False")

    if batch is not None:
        if tu.get_non_tensor_data(batch, key="distillation_use_topk", default=False) or tu.get_non_tensor_data(
            batch, key="distillation_only", default=False
        ):
            raise NotImplementedError("Dynamic CP does not support distillation")
        if tu.get_non_tensor_data(batch, key="score_centering", default=False):
            raise NotImplementedError("Dynamic CP does not support score centering")


def _attach_dcp_recorded_routes(losses_reduced: list[dict], layers_topk_idx: torch.Tensor) -> None:
    """Attach recorded routes to DCP micro-batches without dropping or inventing samples."""
    recorded_routes = list(layers_topk_idx.unbind())
    cursor = 0
    for micro_batch_index, micro_output in enumerate(losses_reduced):
        micro_sample_ids = micro_output.get(DCP_SAMPLE_IDS)
        if not micro_sample_ids:
            raise RuntimeError(f"DCP router replay micro-batch {micro_batch_index} has no sample ids")
        end = cursor + len(micro_sample_ids)
        if end > len(recorded_routes):
            raise RuntimeError(
                "DCP router replay produced fewer route tensors than scheduled samples: "
                f"need {end}, got {len(recorded_routes)}"
            )
        micro_output.setdefault("model_output", {})["routed_experts"] = torch.nested.as_nested_tensor(
            recorded_routes[cursor:end], layout=torch.jagged
        )
        cursor = end

    if cursor != len(recorded_routes):
        raise RuntimeError(
            f"DCP router replay produced unconsumed route tensors: consumed {cursor}, recorded {len(recorded_routes)}"
        )


class MegatronEngine(BaseEngine):
    # mcore keeps model-parallel-local params resident and moves large host
    # buffers every step; pinning the whole delta snapshot set on top of that
    # starves the node's cudaHostAlloc pool and surfaces as CUDA OOM in
    # unrelated allocations (observed at 30B/235B) -- pageable is the safe
    # default here.
    delta_pin_snapshots = False
    supports_sharded_p2p_quant: bool = True

    @staticmethod
    def _get_context_parallel_layout(unwrapped_model) -> str:
        if getattr(unwrapped_model.config, "experimental_attention_variant", None) == "dsv4_hybrid":
            return "contiguous"
        return "zigzag"

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: McoreEngineConfig,
        optimizer_config: McoreOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        if not self.engine_config.use_remove_padding or not getattr(self.model_config, "use_remove_padding", True):
            raise ValueError("MegatronEngine only supports `use_remove_padding=True`.")
        assert self.engine_config.use_mbridge, "use_mbridge must be True"
        _check_dcp_unsupported_features(self.engine_config, self.model_config)
        self._init_device_mesh()

        set_random_seed(seed=self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload

        self.mode = None

        self._hf_export_tasks = None

        # QAT configuration
        self._qat_config = getattr(self.engine_config, "qat", None)
        self._qat_enabled = self._qat_config is not None and getattr(self._qat_config, "enable", False)
        if self._qat_enabled:
            if self.engine_config.override_transformer_config.get("fp8"):
                raise ValueError(
                    "QAT and Transformer Engine FP8 training are mutually exclusive: QAT fake-quantizes weights "
                    "inside bf16 GEMMs, while override_transformer_config.fp8 switches the GEMMs themselves to "
                    "FP8. Disable one of them."
                )
            logger.info(f"QAT enabled in MegatronEngine: mode={self._qat_config.mode}")
        self._rollout_weight_quantizer = None
        self._optimizer_has_fp32_state = False
        # Skip base HF checkpoint overlay only when initial weights come from dist_checkpointing_path (#8821).
        dist_ckpt_path = getattr(self.engine_config, "dist_checkpointing_path", None)
        use_dist_ckpt_init = bool(
            self.engine_config.use_dist_checkpointing and dist_ckpt_path and str(dist_ckpt_path).strip()
        )
        self._fp32_overlay_hf_path = None if use_dist_ckpt_init else self.model_config.local_path

        # override_transformer_config.fp4 trains the routed experts in NVFP4.
        from verl.workers.engine.megatron.utils.real_nvfp4 import real_nvfp4_enabled
        from verl.workers.qat.low_precision import bf16_layers_at_start_end

        overrides = self.engine_config.override_transformer_config
        self._real_nvfp4_enabled = real_nvfp4_enabled(overrides)
        self._real_nvfp4_bf16_layers = bf16_layers_at_start_end(overrides)
        if self._real_nvfp4_enabled:
            logger.info("NVFP4 routed-expert training: BF16 layers at start/end=%d/%d", *self._real_nvfp4_bf16_layers)

        # Router replay configuration for MoE models
        self.enable_routing_replay = self.engine_config.router_replay.mode != "disabled"
        logger.info(f"enable_routing_replay in MegatronEngine: {self.enable_routing_replay}")
        if self.enable_routing_replay:
            apply_router_replay_patch()
            self.mini_layer_topk_idx_list = []
        # Apply checkpoint patch for MoE models
        from verl.utils.distributed.device import is_cuda_available, is_npu_available

        if is_npu_available and __version__ >= "0.16.0":
            from verl.workers.engine.megatron.patch.mcore_patch import apply_mtp_inference_patch

            apply_mtp_inference_patch()

        if is_cuda_available:
            from verl.workers.engine.megatron.patch.mcore_patch import apply_patch_megatron_recomputation_backward

            apply_patch_megatron_recomputation_backward()

        # ROCm: pad MXFP8 routed-expert tokens to the 256 Transformer Engine's HipKittens GEMMs need (no-op elsewhere)
        from verl.workers.engine.megatron.patch.rocm_patch import apply_patch_rocm_mxfp8_expert_alignment

        apply_patch_rocm_mxfp8_expert_alignment()

    def _init_device_mesh(self):
        # TODO: set different parallelism for actor, critic, ref
        if self.engine_config.dynamic_context_parallel:
            get_megatron_dynamic_cp_scheduler_cls()

        if mpu.is_initialized():
            if self.engine_config.dynamic_context_parallel:
                dpcp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
                _validate_dcp_world_size(dpcp_size)
                try:
                    mpu.get_dynamic_data_context_parallel_groups(group_size=1)
                except (KeyError, AssertionError, AttributeError) as exc:
                    raise RuntimeError(
                        "Dynamic CP is enabled on this engine, but Megatron model-parallel state was already "
                        "initialized without dynamic DPxCP groups. Enable dynamic_context_parallel consistently "
                        "on every colocated Megatron engine (for example the reference model)."
                    ) from exc
            return

        extra_args = dict()

        if self.engine_config.dynamic_context_parallel:
            assert "dynamic_context_parallel" in inspect.signature(mpu.initialize_model_parallel).parameters, (
                "dynamic_context_parallel is not supported in your megatron version, "
                + "please update your megatron version to the latest version"
            )
            dpcp_size = torch.distributed.get_world_size() // (
                self.engine_config.tensor_model_parallel_size * self.engine_config.pipeline_model_parallel_size
            )
            _validate_dcp_world_size(dpcp_size)
            extra_args["dynamic_context_parallel"] = self.engine_config.dynamic_context_parallel

        mpu.initialize_model_parallel(
            tensor_model_parallel_size=self.engine_config.tensor_model_parallel_size,
            pipeline_model_parallel_size=self.engine_config.pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=self.engine_config.virtual_pipeline_model_parallel_size,
            use_sharp=False,
            context_parallel_size=self.engine_config.context_parallel_size,
            expert_model_parallel_size=self.engine_config.expert_model_parallel_size,
            expert_tensor_parallel_size=self.engine_config.expert_tensor_parallel_size,
            nccl_communicator_config_path=None,
            **extra_args,
        )

    def _build_tf_config(self):
        from verl.utils.tensor.torch_dtypes import PrecisionType
        from verl.workers.engine.megatron.utils.megatron_utils import mapping_string_to_attn_backend

        self.is_value_model = self.model_config.model_type == "value_model"
        self.share_embeddings_and_output_weights = self.model_config.share_embeddings_and_output_weights

        check_mtp_config(self.model_config, self.engine_config)

        self.param_dtype = PrecisionType.to_dtype(self.engine_config.dtype)
        self.dtype = PrecisionType.to_dtype(self.param_dtype)

        override_transformer_config = mapping_string_to_attn_backend({**self.engine_config.override_transformer_config})
        if self._real_nvfp4_enabled:
            from verl.workers.engine.megatron.utils.real_nvfp4.megatron import apply_real_nvfp4_overrides

            apply_real_nvfp4_overrides(
                override_transformer_config,
                self.model_config.hf_config,
                pipeline_size=self.engine_config.pipeline_model_parallel_size,
                virtual_pipeline_size=self.engine_config.virtual_pipeline_model_parallel_size,
            )
        if self.is_value_model:
            # A value head cannot share weights with the vocabulary embedding. Force the HF
            # flag off and record it for the checkpoint manager. Apply the
            # override to the provider after it is created.
            self.model_config.hf_config.tie_word_embeddings = False
            self.share_embeddings_and_output_weights = False
        if self.engine_config.dynamic_context_parallel:
            override_transformer_config.update(
                {
                    "calculate_per_token_loss": True,
                    "context_parallel_size": self.engine_config.context_parallel_size,
                    # verl invokes the MCore scheduler before the pipeline schedule.
                    "dynamic_context_parallel": False,
                    "max_seqlen_per_dp_cp_rank": self.engine_config.max_seqlen_per_dp_cp_rank,
                }
            )
        if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4" and (
            self.engine_config.context_parallel_size > 1 or self.engine_config.dynamic_context_parallel
        ):
            override_transformer_config.update(
                {
                    "cp_partition_mode": "contiguous",
                    "sequence_packing_scheduler": "default_dynamic_cp",
                }
            )
        self.provider = None
        from verl.workers.engine.megatron.models.bridge import AutoBridge

        # Use Megatron-Bridge to convert HF config to Megatron config
        bridge = AutoBridge.from_hf_pretrained(
            self.model_config.local_path, trust_remote_code=self.model_config.trust_remote_code
        )
        # Get Megatron provider and configure it
        provider = bridge.to_megatron_provider(load_weights=False)

        # Match verl implementation (need variable_seq_lengths)
        from megatron.core.transformer.enums import AttnBackend

        virtual_pipeline_model_parallel_size = self.engine_config.virtual_pipeline_model_parallel_size
        provider_overrides = {
            "tensor_model_parallel_size": self.engine_config.tensor_model_parallel_size,
            "pipeline_model_parallel_size": self.engine_config.pipeline_model_parallel_size,
            "expert_model_parallel_size": self.engine_config.expert_model_parallel_size,
            "expert_tensor_parallel_size": self.engine_config.expert_tensor_parallel_size,
            "virtual_pipeline_model_parallel_size": virtual_pipeline_model_parallel_size,
            "context_parallel_size": self.engine_config.context_parallel_size,
            "sequence_parallel": self.engine_config.sequence_parallel,
            "overlap_p2p_comm": (
                virtual_pipeline_model_parallel_size is not None and virtual_pipeline_model_parallel_size > 1
            ),
            "batch_p2p_comm": False,
            "variable_seq_lengths": True,
            "attention_backend": AttnBackend.flash,
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_load_balancing_type": "none",
        }
        for key, value in override_transformer_config.items():
            provider_overrides[key] = value
        # Value head can't tie embeddings (see the value-model note above). Apply it on
        # the provider here rather than via override_transformer_config.
        if self.is_value_model and hasattr(provider, "share_embeddings_and_output_weights"):
            provider_overrides["share_embeddings_and_output_weights"] = False
        if (
            self.model_config.hf_config.model_type == "deepseek_v4"
            and not self.model_config.mtp.enable
            and getattr(provider, "mtp_num_layers", 0)
        ):
            provider_overrides["mtp_num_layers"] = 0
            csa_compress_ratios = getattr(provider, "csa_compress_ratios", None)
            if csa_compress_ratios is not None:
                provider_overrides["csa_compress_ratios"] = csa_compress_ratios[: provider.num_layers]
        if self.enable_routing_replay:
            if hasattr(provider, "moe_enable_routing_replay"):
                provider_overrides["moe_enable_routing_replay"] = True
            else:
                provider_overrides["enable_routing_replay"] = True

        # Megatron-Bridge >= v0.5.0 provides apply_overrides_and_finalize.
        # Megatron-Bridge <  v0.5.0 does not, so we fall back to manual setattr + finalize.
        if hasattr(provider, "apply_overrides_and_finalize"):
            provider.apply_overrides_and_finalize(
                dtype=self.param_dtype,
                overrides=provider_overrides,
            )
        else:
            provider.params_dtype = self.param_dtype
            provider.fp16 = self.param_dtype == torch.float16
            provider.bf16 = self.param_dtype == torch.bfloat16
            for name, value in provider_overrides.items():
                setattr(provider, name, value)
            if hasattr(provider, "finalize"):
                provider.finalize()
        self.provider = provider
        self.bridge = bridge

        self.tf_config = None  # Set after the provider creates the model.

        from verl.workers.config.megatron_peft import get_peft_cls

        self.peft_cls = get_peft_cls(
            model_config=self.model_config, bridge=self.bridge, provider=self.provider, dtype=self.param_dtype
        )

    def _resolve_override_ddp_config(self):
        """Keep the DDP grad-bucket dtype consistent with the optimizer's grad buffer.

        Default to FP32 gradient reduction for the conventional optimizer. When
        the precision-aware optimizer is opted into with a sub-FP32
        ``main_grads_dtype``, reduce gradients in that lower precision instead.
        An explicit ``override_ddp_config`` value always wins.

        For Muon + LayerWise, also enable ``use_layer_wise_param_layout`` on the
        DDP config so master weights live in the param buffer (not fp32 clones).
        """
        from verl.utils.tensor.torch_dtypes import PrecisionType
        from verl.workers.engine.megatron.utils.optimizer import is_muon_layer_wise_config

        override_ddp_config = dict(self.engine_config.override_ddp_config or {})
        opt_cfg = self.optimizer_config
        if opt_cfg is not None and "grad_reduce_in_fp32" not in override_ddp_config:
            use_low_precision_main_grads = (
                getattr(opt_cfg, "use_precision_aware_optimizer", False)
                and PrecisionType.to_dtype(getattr(opt_cfg, "main_grads_dtype", "fp32")) != torch.float32
            )
            override_ddp_config["grad_reduce_in_fp32"] = not use_low_precision_main_grads
        if opt_cfg is not None and is_muon_layer_wise_config(opt_cfg):
            override_ddp_config.setdefault("use_layer_wise_param_layout", True)
        return override_ddp_config

    def _build_megatron_module(self):
        from verl.utils.tensor.model import print_model_size
        from verl.workers.engine.megatron.utils.megatron_utils import McoreModuleWrapperConfig, make_megatron_module
        from verl.workers.engine.megatron.utils.optimizer import is_muon_layer_wise_config

        if self.engine_config.forward_only:
            wrap_with_ddp = False
        else:
            wrap_with_ddp = True

        layer_wise_muon = is_muon_layer_wise_config(self.optimizer_config)
        wrap_config = McoreModuleWrapperConfig(
            is_value_model=self.is_value_model,
            wrap_with_ddp=wrap_with_ddp,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            use_layer_wise_distributed_optimizer=layer_wise_muon,
            use_megatron_fsdp=self.engine_config.use_megatron_fsdp,
        )
        override_ddp_config = self._resolve_override_ddp_config()

        module, updated_tf_config = make_megatron_module(
            wrap_config=wrap_config,
            hf_config=self.model_config.hf_config,
            bridge=self.bridge,
            provider=self.provider,
            override_model_config=self.engine_config.override_mcore_model_config,
            override_ddp_config=override_ddp_config,
            peft_cls=self.peft_cls,
            peft_config=self.model_config.get("lora", None),
        )
        self.tf_config = updated_tf_config
        print(f"module: {len(module)}")

        dist_ckpt_path = getattr(self.engine_config, "dist_checkpointing_path", None)
        if self.engine_config.use_dist_checkpointing and dist_ckpt_path and str(dist_ckpt_path).strip():
            load_mcore_dist_weights(module, dist_ckpt_path, is_value_model=self.is_value_model)
            self._fp32_overlay_hf_path = None
        else:
            allowed_mismatched_params = ["output_layer.weight"] if self.is_value_model else []
            self.bridge.load_hf_weights(
                module, self.model_config.local_path, allowed_mismatched_params=allowed_mismatched_params
            )
            self._fp32_overlay_hf_path = getattr(self.model_config, "local_path", None)

        if torch.distributed.get_rank() == 0:
            print_model_size(module[0])

        if self.enable_routing_replay:
            print(f"routing replay layers: {len(RouterReplay.router_instances)}")

        return module

    def _maybe_enable_fused_kernels(self):
        if not self.engine_config.use_fused_kernels:
            return

        if self.is_value_model or self.model_config.mtp.enable:
            logger.warning_once(
                "Fused kernels are not supported for value models or when MTP is enabled in Megatron engine; disabling."
            )
            self.engine_config.use_fused_kernels = False
            return

        from verl.workers.engine.megatron.models.model_forward_fused import patch_fused_forward

        for model in self.module:
            patch_fused_forward(model, self.model_config, engine_config=self.engine_config)

    def _build_optimizer(self):
        from verl.workers.engine.megatron.utils.optimizer import get_megatron_optimizer, init_megatron_optim_config

        optim_config_megatron = init_megatron_optim_config(
            self.optimizer_config,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            fp16=self.param_dtype == torch.float16,
            bf16=self.param_dtype == torch.bfloat16,
        )
        # LoRA+: lr_B = lora_plus_ratio * lr_A (read from the lora config dict).
        lora_cfg = getattr(self.model_config, "lora", {})
        lora_plus_ratio = float(lora_cfg.get("lora_plus_ratio", 1.0))
        if not 0 < lora_plus_ratio < float("inf"):  # also rejects nan
            raise ValueError(
                f"model.lora.lora_plus_ratio must be positive and finite (1.0 disables LoRA+), got {lora_plus_ratio}"
            )
        if lora_plus_ratio != 1.0 and self.optimizer_config.lr_warmup_init > 0:
            raise ValueError(
                "model.lora.lora_plus_ratio requires optim.lr_warmup_init=0: Megatron warms every param group up "
                "from one shared init lr, so the LoRA+ B/A ratio would not hold during warmup."
            )
        optimizer = get_megatron_optimizer(
            model=self.module,
            config=optim_config_megatron,
            lora_plus_ratio=lora_plus_ratio,
        )
        register_megatron_training_hooks(self.module, optimizer)
        return optimizer

    def _build_lr_scheduler(self):
        from verl.workers.engine.megatron.utils.optimizer import get_megatron_optimizer_param_scheduler

        optimizer_scheduler = get_megatron_optimizer_param_scheduler(
            optimizer=self.optimizer, config=self.optimizer_config
        )
        return optimizer_scheduler

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def is_mp_src_rank_with_outputs(self):
        return (
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
            and mpu.get_context_parallel_rank() == 0
            and (not self.engine_config.dynamic_context_parallel or mpu.get_data_parallel_rank() == 0)
        )

    def initialize(self):
        self._hf_export_tasks = None
        self._optimizer_has_fp32_state = False
        dist_ckpt_path = getattr(self.engine_config, "dist_checkpointing_path", None)
        use_dist_ckpt_init = bool(
            self.engine_config.use_dist_checkpointing and dist_ckpt_path and str(dist_ckpt_path).strip()
        )
        self._fp32_overlay_hf_path = None if use_dist_ckpt_init else getattr(self.model_config, "local_path", None)
        self._build_tf_config()
        _check_dcp_unsupported_features(self.engine_config, self.model_config, tf_config=self.tf_config)

        self.module = self._build_megatron_module()

        if self._real_nvfp4_enabled:
            from verl.workers.engine.megatron.utils.real_nvfp4.megatron import (
                attest_real_nvfp4_runtime,
                finish_real_nvfp4_module_init,
            )

            models = [unwrap_model(model_chunk) for model_chunk in self.module]
            finish_real_nvfp4_module_init(models)
            attest_real_nvfp4_runtime(
                models,
                self.tf_config,
                self.model_config.hf_config,
                *self._real_nvfp4_bf16_layers,
            )

        if self._qat_enabled and not self.engine_config.forward_only:
            from verl.workers.qat.modelopt import apply_qat_to_modules

            self.module = apply_qat_to_modules(self.module, self._qat_config)

        self._maybe_enable_fused_kernels()

        if self.model_config.mtp.enable:
            patch_engine_mtp(self.module, self.model_config)
        elif (
            self.engine_config.forward_only
            and self.engine_config.override_transformer_config.get("mtp_num_layers") == 0
        ):
            from verl.workers.engine.megatron.patch.mtp_patch import patch_postprocess

            for model in self.module:
                patch_postprocess(model)

        # For forward_only, we don't need optimizer, lr_scheduler, checkpoint_mananager
        if self.engine_config.forward_only:
            self.optimizer = None
            self.lr_scheduler = None
            self.to(device="cpu", model=self._is_offload_param, optimizer=False, grad=False)
            log_gpu_memory_usage("After offload model during init (forward_only)", logger=logger)
            return

        self.optimizer = self._build_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()

        full_reshardable = self.engine_config.dist_ckpt_optim_fully_reshardable
        mem_eff = self.engine_config.distrib_optim_fully_reshardable_mem_efficient

        tmp_config = OmegaConf.create(
            {
                "model": {"path": self.model_config.local_path},
                "megatron": {
                    "dist_ckpt_optim_fully_reshardable": full_reshardable,
                    "distrib_optim_fully_reshardable_mem_efficient": mem_eff,
                },
            }
        )

        role = "actor" if not self.is_value_model else "critic"

        self.checkpoint_mananager = MegatronCheckpointManager(
            config=tmp_config,
            checkpoint_config=self.checkpoint_config,
            model_config=self.model_config.hf_config,
            transformer_config=self.tf_config,
            role=role,
            model=self.module,
            arch=self.model_config.architectures[0],
            hf_config=self.model_config.hf_config,
            param_dtype=self.param_dtype,
            share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
            processing_class=self.model_config.get_processor(),
            optimizer=self.optimizer,
            optimizer_scheduler=self.lr_scheduler,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            use_checkpoint_opt_param_scheduler=self.optimizer_config.use_checkpoint_opt_param_scheduler,
            use_dist_checkpointing=self.engine_config.use_dist_checkpointing,
            bridge=self.bridge,
            provider=self.provider,
            peft_cls=self.peft_cls,
            use_megatron_fsdp=self.engine_config.use_megatron_fsdp,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def train_mode(self, **kwargs):
        """
        Context manager entry for switching the engine and model into training mode.

        Usage:
            with engine.train_mode():
                # runs in training mode
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Context manager entry for switching the engine and model into evaluation mode.

        Usage:
            with engine.eval_mode():
                # runs in evaluation mode
        """
        return EngineEvalModeCtx(self, **kwargs)

    def optimizer_zero_grad(self):
        """
        Zero out gradients of all parameters before starting a new backward pass.
        """
        self.optimizer.zero_grad()
        # use use_contiguous_buffers_in_local_ddp and no overlap_dp_param_comm
        for chunk in self.module:
            # if use distributed optimizer, zero grad buffer will be handled by optimizer
            chunk.zero_grad_buffer()

    def optimizer_step(self):
        """
        Perform an optimization step to update model parameters based on accumulated gradients.

        Returns:
            grad_norm (float): The norm of the gradients before clipping or update.
        """
        # forward_kl_topk leaves large fp32 vocab tensors until backward ends;
        # free cached blocks before grad-norm all_reduce to reduce OOM on tight VRAM.
        if getattr(self, "_distillation_use_topk_active", False):
            get_torch_device().empty_cache()
        update_successful, grad_norm, num_zeros_in_grad = self.optimizer.step()

        if update_successful:
            # allgather already execute in optimizer.step in new megatron
            self._optimizer_has_fp32_state = True
            self._fp32_overlay_hf_path = None
        else:
            raise NotImplementedError("Megatron optimizer step failed. This should not happen")

        return grad_norm

    def lr_scheduler_step(self):
        """
        Advance the learning rate scheduler by one step.

        Returns:
            current_lr (float or list[float]): Updated learning rate(s).
        """
        from verl.workers.engine.megatron.utils.optimizer import get_megatron_last_lr

        self.lr_scheduler.step(1)
        return get_megatron_last_lr(self.optimizer)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move model parameters, optimizer states, or both to the specified device.
        Note that this function executes irrespective of offload config. It serves as manual control

        Args:
            device: Target device identifier.
            model: If True, move the model.
            optimizer: If True, move the optimizer states.
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_megatron_model_to_gpu(self.module, load_grad=grad)
            if optimizer and self.optimizer is not None:
                load_megatron_optimizer(self.optimizer)
        elif device == "cpu":
            if model:
                offload_megatron_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_megatron_optimizer(self.optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def save_model_to_cpu(self) -> Any:
        """Snapshot Megatron model parameters to CPU memory."""
        return copy_megatron_model_to_cpu(self.module)

    def restore_model_from_cpu(self, saved_state: Any) -> None:
        """Restore Megatron model parameters from CPU memory."""
        restore_megatron_model_from_cpu(self.module, saved_state)

    def get_data_parallel_rank(self):
        if self.engine_config.dynamic_context_parallel:
            # in order to let every dp-cp group has full data to split, we set dp=1
            return 0
        return mpu.get_data_parallel_rank()

    def get_data_parallel_size(self):
        if self.engine_config.dynamic_context_parallel:
            # in order to let every dp-cp group has full data to split, we set dp=1
            return 1
        return mpu.get_data_parallel_world_size()

    def get_data_parallel_group(self):
        if self.engine_config.dynamic_context_parallel:
            # The replicated DCP batch is one logical data-parallel replica.
            return mpu.get_dynamic_data_context_parallel_groups(group_size=1)
        return mpu.get_data_parallel_group()

    def get_model_parallel_group(self):
        return mpu.get_model_parallel_group()

    def get_context_parallel_group(self):
        return mpu.get_context_parallel_group()

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **kwargs,
    ) -> None:
        """
        Save model, optimizer, and scheduler states to a checkpoint.

        Args:
            local_path: Local filesystem path to save checkpoint.
            hdfs_path: Optional HDFS path to copy checkpoint.
            global_step: Integer training step number for naming.
            max_ckpt_to_keep: Maximum number of recent checkpoints to retain.
        """
        origin_module_device = get_megatron_module_device(self.module)
        if self._is_offload_param or origin_module_device == "cpu":
            load_megatron_model_to_gpu(self.module, load_grad=True)
        if self._hf_export_tasks is not None:
            from verl.workers.engine.megatron.utils.master_export import invalidate_tasks_mapping_caches

            invalidate_tasks_mapping_caches(self._hf_export_tasks)
        self.checkpoint_mananager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
        torch.distributed.barrier()
        if self._is_offload_param:
            offload_megatron_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: str | None = None, del_local_after_load: bool = True, **kwargs
    ) -> None:
        """
        Load model, optimizer, and scheduler states from a checkpoint.

        Args:
            local_path: Local filesystem path of the checkpoint.
            hdfs_path: Optional HDFS path where checkpoint is stored.
            del_local_after_load: Whether to delete local copy after loading.
        """
        if self._is_offload_param:
            load_megatron_model_to_gpu(self.module)
        if self._is_offload_optimizer:
            # The optimizer was offloaded right after construction. Megatron's
            # HybridDeviceOptimizer rebuilds its sub-optimizers inside
            # ``load_state_dict`` and classifies every parameter by ``is_cuda``:
            # a shard that is still parked on the CPU gets no pinned copy and is
            # treated as a CPU-resident parameter, so once it is moved back to the
            # GPU the first ``step`` fails (KeyError / "assign a gradient with
            # device type 'cpu' to a tensor with device type 'cuda'"). Bring the
            # optimizer back to the GPU first; it is offloaded again below.
            load_megatron_optimizer(self.optimizer)
        self.checkpoint_mananager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )
        if self._hf_export_tasks is not None:
            from verl.workers.engine.megatron.utils.master_export import invalidate_tasks_mapping_caches

            invalidate_tasks_mapping_caches(self._hf_export_tasks)
        self._hf_export_tasks = None
        should_load_optimizer = getattr(self.checkpoint_mananager, "should_load_optimizer", False)
        should_load_model = getattr(self.checkpoint_mananager, "should_load_model", False)
        should_load_hf_model = getattr(self.checkpoint_mananager, "should_load_hf_model", False)
        should_load_dist_ckpt_model = getattr(self.checkpoint_mananager, "should_load_dist_ckpt_model", False)
        loaded_any_model = bool(should_load_model or should_load_hf_model or should_load_dist_ckpt_model)
        if should_load_optimizer and loaded_any_model:
            self._optimizer_has_fp32_state = True
            self._fp32_overlay_hf_path = None
        elif should_load_optimizer:
            # load_contents=["optimizer"] leaves self.module un-restored until optimizer_step() runs:
            # invalidate master export while preserving any active HF overlay for an unstepped module.
            if self._optimizer_has_fp32_state:
                self._fp32_overlay_hf_path = None
            self._optimizer_has_fp32_state = False
        elif should_load_hf_model and self.peft_cls is None and not should_load_dist_ckpt_model:
            self._optimizer_has_fp32_state = False
            self._fp32_overlay_hf_path = os.path.join(local_path, "model", "huggingface")
        elif loaded_any_model:
            self._optimizer_has_fp32_state = False
            self._fp32_overlay_hf_path = None
        if self._is_offload_param:
            offload_megatron_model_to_cpu(self.module)
        if self._is_offload_optimizer:
            offload_megatron_optimizer(self.optimizer)

    def _routed_num_tokens(self, data: TensorDict) -> torch.Tensor:
        """Real (unpadded) tokens fed to the MoE router: attention_mask in the padded RL
        path, else the packed input_ids count in the no-padding SFT path. Not loss_mask,
        which counts response tokens only and would under-normalize the router loss."""
        attention_mask = data.get("attention_mask", None)
        if attention_mask is not None:
            return attention_mask.sum()
        input_ids = data["input_ids"]
        if input_ids.is_nested:
            return input_ids.offsets()[-1]
        return torch.tensor(input_ids.numel(), device=input_ids.device)

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        if not tu.get_non_tensor_data(data, key="use_remove_padding", default=True):
            raise ValueError("MegatronEngine only supports `use_remove_padding=True`.")
        self._distillation_use_topk_active = tu.get_non_tensor_data(data, key="distillation_use_topk", default=False)
        tu.assign_non_tensor(data, sp_size=self.engine_config.context_parallel_size)

        _check_dcp_unsupported_features(self.engine_config, self.model_config, batch=data)

        # compute num_tokens in global batch for loss normalization
        loss_mask = data["loss_mask"]
        batch_num_tokens = (loss_mask.values().sum() if loss_mask.is_nested else loss_mask.sum()).to(get_device_id())
        if not self.engine_config.dynamic_context_parallel:
            torch.distributed.all_reduce(
                batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        # Global routed-token count for the per-token-loss regime (consumed in
        # postprocess_micro_batch_func). Static CP replicates real tokens inside
        # each CP group, so one DP all-reduce yields the global value; the DCP
        # batch is replicated across the whole DPxCP plane, so the local count
        # already is the global one.
        if self.tf_config is not None and self.tf_config.calculate_per_token_loss:
            routed_num_tokens = self._routed_num_tokens(data).to(get_device_id())
            if not self.engine_config.dynamic_context_parallel:
                torch.distributed.all_reduce(
                    routed_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
                )
            tu.assign_non_tensor(data, routed_num_tokens=routed_num_tokens.item())

        vpp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
        if vpp_size is not None and vpp_size > 1:
            num_batches_divided_by = self.tf_config.microbatch_group_size_per_vp_stage
        else:
            num_batches_divided_by = None

        dcp_group = None
        if self.engine_config.dynamic_context_parallel:
            dcp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            cp_layout = (
                "contiguous"
                if getattr(self.tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
                else "zigzag"
            )
            min_local_rows = (
                self.tf_config.csa_window_size
                if cp_layout == "contiguous" and self.engine_config.use_fused_kernels
                else None
            )
            scheduler = DynamicCPScheduler(
                max_seqlen_per_dp_cp_rank=self.engine_config.max_seqlen_per_dp_cp_rank,
                dp_size=mpu.get_data_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size(),
            )
            micro_batches = scheduler.schedule(
                data,
                dcp_group,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_layout=cp_layout,
                min_local_rows=min_local_rows,
            )
            indices = None
        else:
            sequence_alignment, batch_alignment = 1, 1
            if self.engine_config.use_remove_padding and tu.get_non_tensor_data(data, "use_dynamic_bsz", default=True):
                cp_layout = self._get_context_parallel_layout(unwrap_model(self.module[0]))
                cp_size = mpu.get_context_parallel_world_size()
                sequence_alignment, batch_alignment = get_thd_padding_alignment(
                    mpu.get_tensor_model_parallel_world_size(),
                    cp_size,
                    get_thd_quant_align_size(self.tf_config),
                    self.engine_config.pad_to_length_bucket if self.engine_config.pad_to_length else None,
                    cp_layout,
                )
                if cp_layout == "contiguous" and self.engine_config.use_fused_kernels:
                    token_budget = tu.get_non_tensor_data(data, "max_token_len_per_gpu", default=None) * cp_size
                    padded_min_rows = self.tf_config.csa_window_size * cp_size
                    if self.engine_config.pad_to_length:
                        padded_min_rows = roundup_divisible(padded_min_rows, batch_alignment)
                    if padded_min_rows > token_budget:
                        raise ValueError("max_token_len_per_gpu cannot accommodate the minimum THD rows")
            micro_batches, indices = prepare_micro_batches(
                data=data,
                dp_group=self.get_data_parallel_group(),
                num_batches_divided_by=num_batches_divided_by,
                same_micro_num_in_dp=True,
                min_num_micro_batch=None,
                sequence_length_alignment=sequence_alignment,
                batch_length_alignment=batch_alignment,
            )

        if num_batches_divided_by is not None:
            assert len(micro_batches) % num_batches_divided_by == 0, (
                f"micro_batches {micro_batches} must be divisible by num_batches_divided_by "
                f"{num_batches_divided_by} for megatron backend"
            )

        # compute input shapes for pp stages
        n_micro_batch = len(micro_batches)

        enable_routing_replay = tu.get_non_tensor_data(data, key="enable_routing_replay", default=False)
        record_r2_routes = (
            enable_routing_replay
            and forward_only
            and self.engine_config.router_replay.mode == "R2"
            and data.get("routed_experts", None) is None
        )

        for micro_batch in micro_batches:
            tu.assign_non_tensor(micro_batch, num_micro_batch=n_micro_batch)
            tu.assign_non_tensor(micro_batch, record_r2_routes=record_r2_routes)

        forward_backward_func = get_forward_backward_func()

        postprocess_micro_batch_func = partial(
            self.postprocess_micro_batch_func,
            forward_only=forward_only,
            loss_function=loss_function,
        )

        tu.assign_non_tensor(data, num_micro_batch=n_micro_batch)

        forward_step = partial(
            self.forward_step,
            logits_processor_func=loss_function,
            postprocess_micro_batch_func=postprocess_micro_batch_func,
        )

        if enable_routing_replay:
            # Set to REPLAY mode: for R3 mode or actor update phase in R2 mode
            RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
            if record_r2_routes:
                # In R2 mode, forward_only calls (e.g., compute_log_probs) need to record routing information
                RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)

        # batch should be a list of batches inside micro-batches
        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.module))

        # TODO: we may use the new schedule instead
        # for flash-attn: (seq_len, batch_size, hidden_size) = (mbs*seq_len, 1, hidden_size)
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=batch_generator,
            model=self.module,
            num_microbatches=n_micro_batch,
            seq_length=1,  # the communication shape is obtained via p2p comm
            micro_batch_size=1,  # the communication shape is obtained via p2p comm
            forward_only=forward_only,
        )

        if self.model_config.mtp.enable and mpu.is_pipeline_last_stage(ignore_virtual=True):
            # All CP ranks must participate in the all_reduce inside get_megatron_mtp_loss,
            # because save_loss_to_tracker uses avg_group=DP+CP group.
            # Only collect metrics on the src rank afterward.
            metrics = get_megatron_mtp_loss(n_micro_batch)
            if self.is_mp_src_rank_with_outputs():
                if "metrics" not in losses_reduced[0]:
                    losses_reduced[0]["metrics"] = {}
                losses_reduced[0]["metrics"].update(metrics)

        if record_r2_routes:
            if not self.mini_layer_topk_idx_list:
                raise RuntimeError("R2 RECORD completed without capturing any router routes.")
            if self.tf_config.virtual_pipeline_model_parallel_size is not None:
                # config = self.actor_module[0].module.module.config
                vp_size = len(self.module)
                microbatch_group_size_per_vp_stage = self.tf_config.microbatch_group_size_per_vp_stage
                bs = n_micro_batch
                topk_idx_td = reorder_and_merge_vpp_layers(
                    self.mini_layer_topk_idx_list, bs, vp_size, microbatch_group_size_per_vp_stage
                )
            else:
                topk_idx_td = merge_nested_router_maps(self.mini_layer_topk_idx_list)
            self.mini_layer_topk_idx_list = []

            layers_topk_idx = pp_gather(topk_idx_td, self.tf_config)
            use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
            if use_dynamic_bsz and indices is not None:
                layers_topk_idx = restore_dynamic_batch(layers_topk_idx, indices)
            if dcp_group is not None and mpu.is_pipeline_last_stage(ignore_virtual=True):
                # This rank only recorded routes for its scheduled samples, in
                # micro-batch order. Hand them per micro-batch to the leader
                # collection below, which restores the original sample order.
                _attach_dcp_recorded_routes(losses_reduced, layers_topk_idx)

        output = {}
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            if dcp_group is not None:
                output = postprocess_dynamic_cp_batch(
                    losses_reduced, len(data), dcp_group, include_model_output=self.is_mp_src_rank_with_outputs()
                )
            else:
                output = postprocess_batch_func(output_lst=losses_reduced, indices=indices, data=data)
            if record_r2_routes and dcp_group is None:
                output["model_output"]["routed_experts"] = layers_topk_idx
        if enable_routing_replay:
            RouterReplay.clear_global_indices()
            RouterReplay.clear_global_router_replay_action()
        return output

    def _mbridge_export_tasks(self):
        """Cache static export tasks while preserving Bridge's specialized FP8 task planning."""
        if getattr(self.bridge, "export_weight_dtype", None) == "fp8":
            return None
        if self._hf_export_tasks is None:
            self._hf_export_tasks = self.bridge.get_conversion_tasks(self.module)
        return self._hf_export_tasks

    def _is_deepseek_v4_passthrough(self) -> bool:
        """DeepSeek-V4's Megatron-Bridge exports private mixed FP8/FP4 weights directly."""
        if getattr(self._rollout_weight_quantizer, "passthrough", False):
            return True
        model_cfg = getattr(self, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None)
        model_types = {
            getattr(hf_cfg, "model_type", None),
            getattr(getattr(hf_cfg, "text_config", None), "model_type", None),
        }
        return bool({"deepseek_v4", "deepseek_v41"} & model_types)

    def _rollout_quantizer_supports_fp32(self) -> bool:
        """Return True when the rollout path accepts FP32 master weights (including unquantized rollout)."""
        quantizer = self._rollout_weight_quantizer
        if quantizer is None:
            return True
        if getattr(quantizer, "passthrough", False):
            return False
        from verl.workers.qat.compressed_tensors import NVFP4PerTokenWeightQuantizer

        if isinstance(quantizer, NVFP4PerTokenWeightQuantizer):
            try:
                from verl.workers.qat.kernel.nvfp4 import quantize_nvfp4
            except ImportError:
                return False
            return "allow_fp32" in inspect.signature(quantize_nvfp4).parameters
        return True

    def _can_export_fp32_master_weights(self) -> bool:
        """Return True when Megatron can stream FP32 optimizer master weights instead of BF16/FP16 module params."""
        if (
            not getattr(self.engine_config, "export_fp32_master_weights", True)
            or self.is_value_model
            or self.peft_cls is not None
            or self._qat_enabled
            or self._real_nvfp4_enabled
            or bool(self.engine_config.override_transformer_config.get("fp8"))
            or self.engine_config.use_megatron_fsdp
            or getattr(self.bridge, "export_weight_dtype", None) == "fp8"
            or self._is_deepseek_v4_passthrough()
        ):
            return False
        if self.optimizer is None:
            return True
        from verl.workers.engine.megatron.utils.master_export import world_can_export_fp32_master_weights

        return world_can_export_fp32_master_weights(self.optimizer)

    def _should_export_fp32_master_weights(self) -> bool:
        """Return True when rollout weight sync should stream FP32 master weights (default behavior)."""
        return self._rollout_quantizer_supports_fp32() and self._can_export_fp32_master_weights()

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        allow_fp32_master = kwargs.get("export_fp32_master", True)
        peft_config = None
        non_merge_lora_sync = self.peft_cls is not None and not self.model_config.lora.get("merge", False)
        adapter_only = base_sync_done and non_merge_lora_sync
        if non_merge_lora_sync:
            peft_config = build_peft_config_for_vllm(self.model_config.lora)
        # when lora adapter only, we only load adapter weights when base sync is done, otherwise load all weights
        load_megatron_model_to_gpu(self.module, load_grad=False, load_frozen_params=not adapter_only)
        use_fp32_export = (
            allow_fp32_master
            and not adapter_only
            and not non_merge_lora_sync
            and self._should_export_fp32_master_weights()
        )
        conversion_tasks = None
        if adapter_only:
            export_kwargs = {}
            if (
                self.model_config.lora.get("experts_shared_outer_loras", False)
                and getattr(self, "rollout_name", "vllm") == "vllm"
            ):
                is_3d_moe = False
                if not getattr(self, "vllm_enable_mixed_moe_lora_format", False):
                    try:
                        from verl.workers.engine.megatron.utils.peft_utils import is_3d_moe_vllm_model

                        # Mixed-format LoRA uses vLLM's 2D wrapper even for 3D model weights.
                        is_3d_moe = is_3d_moe_vllm_model(self.model_config.hf_config)
                    except ModuleNotFoundError:
                        pass

                vllm_shared = getattr(self, "vllm_enable_moe_shared_loras", False)
                if vllm_shared:
                    export_kwargs["moe_shared_loras"] = True
                elif is_3d_moe:
                    export_kwargs["stack_3d_moe"] = True
                else:
                    export_kwargs["expand_shared_outer"] = True
            per_tensor_param = self.bridge.export_adapter_weights(self.module, **export_kwargs)
        else:
            conversion_tasks = self._mbridge_export_tasks()
            if use_fp32_export and conversion_tasks is not None:
                if self._optimizer_has_fp32_state:
                    from verl.workers.engine.megatron.utils.master_export import iter_fp32_master_conversion_tasks

                    device = torch.device(get_device_name(), get_device_id())
                    conversion_tasks = iter_fp32_master_conversion_tasks(conversion_tasks, self.optimizer, device)
                else:
                    from verl.workers.engine.megatron.utils.master_export import iter_prestep_fp32_conversion_tasks

                    conversion_tasks = iter_prestep_fp32_conversion_tasks(conversion_tasks, self.optimizer)
                per_tensor_param = self.bridge.export_hf_weights(
                    self.module,
                    conversion_tasks=conversion_tasks,
                    show_progress=False,
                )
            else:
                if conversion_tasks is not None:
                    from verl.workers.engine.megatron.utils.master_export import ensure_tasks_mapping_spec_mode

                    ensure_tasks_mapping_spec_mode(conversion_tasks, "module")
                per_tensor_param = (
                    self.bridge.export_hf_weights(
                        self.module,
                        conversion_tasks=conversion_tasks,
                        merge_adapter_weights=False,
                    )
                    if non_merge_lora_sync
                    else self.bridge.export_hf_weights(self.module, conversion_tasks=conversion_tasks)
                )

        if self._qat_enabled:
            per_tensor_param = ((name, tensor) for name, tensor in per_tensor_param if "_quantizer." not in name)
        if use_fp32_export and self.optimizer is None and self._fp32_overlay_hf_path:
            from verl.workers.engine.megatron.utils.master_export import overlay_fp32_checkpoint_weights

            per_tensor_param = overlay_fp32_checkpoint_weights(
                per_tensor_param,
                self._fp32_overlay_hf_path,
                allow_dtype_promotion=True,
            )
        if self._rollout_weight_quantizer is not None and not adapter_only:
            # QAT-trained master weights quantize to the same values the fake quant used in training.
            per_tensor_param = self._rollout_weight_quantizer(per_tensor_param)

        return per_tensor_param, peft_config

    def set_rollout_weight_quantizer(self, quantizer) -> None:
        self._rollout_weight_quantizer = quantizer

    def _megatron_params_on_device(self) -> bool:
        if not self.module:
            return False

        from megatron.core.distributed import DistributedDataParallel as DDP

        for model_chunk in self.module:
            if isinstance(model_chunk, DDP):
                for buffers in (model_chunk.buffers, model_chunk.expert_parallel_buffers):
                    for buf in buffers:
                        if buf.param_data.storage().size() == 0:
                            return False
                for param in model_chunk.module.parameters():
                    if not param.requires_grad and param.device.type == "cpu":
                        return False
            else:
                for param in model_chunk.parameters():
                    if param.device.type == "cpu":
                        return False
        return True

    def _ensure_megatron_params_on_device(self) -> None:
        if not getattr(self, "_is_offload_param", False) and self._megatron_params_on_device():
            return
        load_megatron_model_to_gpu(self.module, load_grad=False)

    def _mcore_export_index(self, *, publish_all_replicas: bool = False):
        """Build the HF row index and retain each raw source for snapshots."""
        if publish_all_replicas:
            index = getattr(self, "_shard_export_index_all_replicas", None)
            if index is None:
                from .utils.delta_export import build_export_index

                assert self.peft_cls is None, "megatron delta_sharded does not support LoRA"
                if not hasattr(self, "_delta_slot_cache"):
                    self._delta_slot_cache = {}
                index = build_export_index(
                    self.bridge,
                    self.module,
                    self._delta_slot_cache,
                    publish_all_replicas=True,
                )
                self._shard_export_index_all_replicas = index
                self._shard_export_by_name_all_replicas = {rec.megatron_name: rec for rec in index}
            return index

        index = getattr(self, "_delta_export_index", None)
        if index is None:
            from .utils.delta_export import build_export_index

            assert self.peft_cls is None, "megatron delta_sharded does not support LoRA"
            if not hasattr(self, "_delta_slot_cache"):
                self._delta_slot_cache = {}
            raw_index = []
            index = build_export_index(
                self.bridge,
                self.module,
                self._delta_slot_cache,
                raw_index=raw_index,
                publish_all_replicas=False,
            )
            self._raw_export_index = raw_index
            self._delta_export_index = index
            self._delta_export_by_name = {rec.megatron_name: rec for rec in index}
        return index

    def _mcore_local_shards(self, *, raw: bool = False):
        from .utils.delta_export import mcore_local_shards

        self._ensure_megatron_params_on_device()
        index = self._mcore_export_index(publish_all_replicas=False)
        return mcore_local_shards(self._raw_export_index if raw else index, get_device_id())

    def _export_mcore_shards(
        self,
        *,
        with_indices: bool,
        meta_only: bool,
        replay=None,
        publish_all_replicas: bool = False,
    ):
        from .utils.delta_export import (
            McoreShardPlan,
            mcore_local_shards,
            mcore_unified_hf_shard_export,
        )

        if replay is not None and not replay[0]:
            return iter(())

        self._ensure_megatron_params_on_device()
        self._mcore_shard_publish_all_replicas = publish_all_replicas
        if replay is None:
            rows = self._mcore_export_index(publish_all_replicas=publish_all_replicas)
            selected_entries = None
        else:
            rows, selected_entries = replay
        plan_attr = "_mcore_shard_plan_all_replicas" if publish_all_replicas else "_mcore_shard_plan"
        shard_plan = getattr(self, plan_attr, None)
        if shard_plan is None:
            shard_plan = McoreShardPlan()
            setattr(self, plan_attr, shard_plan)
        by_name = self._shard_export_by_name_all_replicas if publish_all_replicas else self._delta_export_by_name
        model_type = getattr(getattr(getattr(self, "model_config", None), "hf_config", None), "model_type", None)
        gen = mcore_local_shards(rows, get_device_id())
        return mcore_unified_hf_shard_export(
            gen,
            rows,
            by_name,
            self._delta_slot_cache,
            shard_plan,
            with_indices=with_indices,
            meta_only=meta_only,
            model_type=model_type,
            selected_entries=selected_entries,
        )

    def get_per_tensor_param_shard(
        self,
        with_indices: bool = True,
        meta_only: bool = False,
        publish_all_replicas: bool = False,
        **kwargs,
    ):
        """Yield each rank's *local* HF-mapped shard ``(hf_name, local_flat, ShardSpec)``.

        Pure ``weight -> HF safetensor`` mapping (unquantized), unified across
        Megatron, VeOmni, and FSDP backends: ``megatron_to_hf`` probing, grouped
        MoE expansion, and ETP RowParallel coalescing happen inside this backend
        method; rollout quantization is applied uniformly by the consuming
        checkpoint engine. ``with_indices=False`` reuses cached source runs and
        placements without allocating HF index tensors.
        """
        return (
            self._export_mcore_shards(
                with_indices=with_indices,
                meta_only=meta_only,
                publish_all_replicas=publish_all_replicas,
            ),
            None,
        )

    def _compile_mcore_shard_replay(self, active_ordinals: tuple[int, ...]):
        """Compile a rank-local sparse replay factory for ``ShardSpecHFShardSource``."""
        from .utils.delta_export import compile_mcore_sparse_replay

        publish_all_replicas = bool(getattr(self, "_mcore_shard_publish_all_replicas", False))
        plan_attr = "_mcore_shard_plan_all_replicas" if publish_all_replicas else "_mcore_shard_plan"
        replay = compile_mcore_sparse_replay(
            self._mcore_export_index(publish_all_replicas=publish_all_replicas),
            getattr(self, plan_attr),
            active_ordinals,
        )
        return partial(
            self._export_mcore_shards,
            with_indices=False,
            meta_only=False,
            replay=replay,
            publish_all_replicas=publish_all_replicas,
        )

    def _build_hf_shard_source(self):
        from ..hf_shard import ShardSpecHFShardSource

        return ShardSpecHFShardSource(self, replay_compiler=self._compile_mcore_shard_replay)

    def prime_delta_snapshots(self) -> None:
        """Snapshot raw local Megatron shards as the delta diff base."""
        from verl.utils.distributed.device import is_cuda_available
        from verl.workers.engine.utils import prime_delta_snapshots

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen = self._mcore_local_shards(raw=True)
        prime_delta_snapshots(gen, self._delta_shard_snap, pin=is_cuda_available and self.delta_pin_snapshots)

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Yield FINAL HF-coordinate deltas per parameter or declared fusion group.

        Requires a prior :meth:`prime_delta_snapshots` call.
        """
        from .utils.delta_export import mcore_hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen = self._mcore_local_shards()
        return mcore_hf_delta_export(
            gen, self._delta_export_by_name, self._delta_slot_cache, self._delta_shard_snap
        ), None

    def disable_adapter(self) -> ContextManager:
        return self.peft_cls.disable_adapter(self.module)

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def postprocess_micro_batch_func(self, output, data: TensorDict, forward_only: bool, loss_function):
        raise NotImplementedError("postprocess_micro_batch_func must be implemented in subclass")


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: MegatronEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, MegatronEngine)
        super().__enter__()
        # mcore module is a list of model chunk in each vpp stage
        for module in self.engine.module:
            module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, MegatronEngine)
        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: MegatronEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, MegatronEngine)
        super().__enter__()
        # mcore module is a list of model chunk in each vpp stage
        for module in self.engine.module:
            module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, MegatronEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend="megatron")
class MegatronEngineWithLMHead(MegatronEngine):
    def prepare_model_inputs(self, batch: TensorDict):
        input_ids = batch["input_ids"]
        loss_mask = batch["loss_mask"].to(bool)
        multi_modal_inputs = extract_multi_modal_inputs(batch.get("multi_modal_inputs", []))

        routed_experts = batch.get("routed_experts", None)

        return {
            "input_ids": input_ids,
            "attention_mask": batch.get("attention_mask", None),
            "loss_mask": loss_mask,
            "multi_modal_inputs": multi_modal_inputs,
            "routed_experts": routed_experts,
        }

    def prepare_model_outputs(self, output: dict, data: TensorDict):
        return output

    def _lm_head_logits_processor(
        self,
        logits,
        label,
        temperature,
        *,
        calculate_sum_pi_squared: bool,
        calculate_entropy: bool,
        distillation_use_topk: bool,
        distillation_only: bool,
        score_centering: bool,
        logits_processor_func: Callable,
        batch: TensorDict,
        data_format: str,
        pad_to_length_bucket: int | None = None,
        cp_layout: str = "zigzag",
        local_cp_size: int | None = None,
    ):
        assert logits.shape[:2] == label.shape[:2]
        # avoid non-positive temperature such as padding
        temperature[temperature <= 0] = 1e-8
        assert torch.all(temperature > 0).item(), f"temperature tensor must be positive. Got {temperature}"
        logits.div_(temperature.unsqueeze(dim=-1).to(logits.dtype))
        ret = {}
        # sum_pi_squared is non-destructive — must run before vocab_parallel_entropy.
        if calculate_sum_pi_squared:
            ret["sum_pi_squared"] = vocab_parallel_sum_pi_squared(logits)
        if calculate_entropy:
            logits_bak = logits.clone()
            # # disable the hint until the fused_kernel is optimized for triton>=3.3
            # if torch.distributed.get_rank() == 0:
            #     logger.warning_once(
            #         "For memory-efficient computation, enable fused kernels via "
            #         "`actor_rollout_ref.model.use_fused_kernels=True`. "
            #         "The current `clone()` operation ensures correctness but increases memory usage."
            #     )
            if self.engine_config.entropy_from_logits_with_chunking:
                entropy = vocab_parallel_entropy_with_chunking(
                    logits,
                    chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                )
            else:
                entropy = vocab_parallel_entropy(logits)

            ret["entropy"] = entropy
        else:
            logits_bak = logits

        # logits_processor_func return tensors with shape (1, total_nnz/cp_size)
        if distillation_use_topk or score_centering:
            from verl.workers.engine.megatron.models.util import get_thd_quant_align_size

            # the top-k tensors are packed like the student inputs: the same padding, CP layout and CP group
            ret.update(
                logits_processor_func(
                    student_logits=logits_bak,
                    data=batch,
                    data_format=data_format,
                    quant_align_size=get_thd_quant_align_size(self.tf_config),
                    pad_to_length_bucket=pad_to_length_bucket,
                    cp_layout=cp_layout,
                    local_cp_size=local_cp_size,
                )
            )
        if not distillation_only:
            # the cross entropy shifts fp32 logits in place; the score centering hook re-reads them in backward
            ret["log_probs"] = vocab_parallel_log_probs_from_logits(
                logits_bak.clone() if score_centering else logits_bak, label
            )

        return ret

    def forward_step(
        self, batch_iter: Iterator[TensorDict], model, logits_processor_func, postprocess_micro_batch_func
    ):
        batch: TensorDict = next(batch_iter)

        batch = batch.to(get_device_id())
        use_fused_kernels = tu.get_non_tensor_data(
            batch, key="use_fused_kernels", default=self.engine_config.use_fused_kernels
        )
        if bool(use_fused_kernels) != bool(self.engine_config.use_fused_kernels):
            raise RuntimeError(
                "Per-batch use_fused_kernels must match the Megatron engine setting because fused forward is "
                "installed when the model is initialized."
            )
        calculate_entropy = tu.get_non_tensor_data(batch, key="calculate_entropy", default=False)
        calculate_sum_pi_squared = tu.get_non_tensor_data(batch, key="calculate_sum_pi_squared", default=False)
        distillation_use_topk = tu.get_non_tensor_data(batch, key="distillation_use_topk", default=False)
        distillation_only = tu.get_non_tensor_data(batch, key="distillation_only", default=False)
        score_centering = tu.get_non_tensor_data(batch, key="score_centering", default=False)
        pad_to_length_bucket = self.engine_config.pad_to_length_bucket if self.engine_config.pad_to_length else None

        if calculate_sum_pi_squared and use_fused_kernels:
            raise NotImplementedError(
                "calculate_sum_pi_squared=True is not supported with use_fused_kernels=True: "
                "fused kernels do not materialize the full logits tensor needed for Σπ²."
            )
        pad_mode = tu.get_non_tensor_data(batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        temperature = batch["temperature"]
        model_inputs = self.prepare_model_inputs(batch)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        multi_modal_inputs = model_inputs["multi_modal_inputs"]
        local_cp_size = tu.get_non_tensor_data(data=batch, key="local_cp_size", default=None)
        if self.engine_config.dynamic_context_parallel and local_cp_size is None:
            raise RuntimeError("Dynamic CP micro-batch is missing local_cp_size")
        router_padding_mask = None
        if self.engine_config.dynamic_context_parallel:
            router_padding_mask = tu.get_non_tensor_data(data=batch, key=DCP_PADDING_MASK, default=None)
            if router_padding_mask is None:
                raise RuntimeError("Dynamic CP micro-batch is missing its router padding mask")
            router_padding_mask = router_padding_mask.to(input_ids.device, non_blocking=True).unsqueeze(0)
        loss_mask = model_inputs["loss_mask"]

        unwrapped_model = unwrap_model(model)
        cp_layout = self._get_context_parallel_layout(unwrapped_model)
        min_local_rows = (
            self.tf_config.csa_window_size
            if getattr(self.tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
            else None
        )
        if hasattr(unwrapped_model, "vp_stage"):
            vp_rank = unwrapped_model.vp_stage
        else:
            vp_rank = 0

        if self.enable_routing_replay and RouterReplayHelper.is_replay_backward_action(
            self.tf_config, vp_rank, model=unwrapped_model
        ):
            set_model_router_replay_action(unwrapped_model, RouterReplayAction.REPLAY_FORWARD)

        if self.enable_routing_replay and RouterReplayHelper.is_replay_forward_action(
            self.tf_config, vp_rank, model=unwrapped_model
        ):
            layers_topk_idx = model_inputs["routed_experts"]
            if layers_topk_idx is None:
                raise RuntimeError(
                    "router_replay REPLAY: micro_batch has no routed_experts. "
                    "R2 compute_log_prob must record and preserve routes before actor update."
                )
            replay_mask = None
            if self.engine_config.router_replay.mode == "R3":
                layers_topk_idx = align_r3_router_replay_data(layers_topk_idx, input_ids)
                replay_mask = build_r3_replay_mask(input_ids, batch["response_mask"])
            set_router_replay_data(
                layers_topk_idx,
                attention_mask,
                self.tf_config,
                vp_rank,
                replay_mask=replay_mask,
                local_cp_size=local_cp_size,
                pad_to_length_bucket=pad_to_length_bucket,
                model=unwrapped_model,
            )

        if pad_mode == DatasetPadMode.NO_PADDING:
            label = input_ids.clone()
        else:
            raise NotImplementedError(f"Pad mode {pad_mode} is not supported for megatron engine")

        if use_fused_kernels:
            temperature_value = _resolve_fused_temperature(temperature)

        if use_fused_kernels:
            from verl.workers.engine.megatron.models import get_mcore_forward_fused_model_engine_fn
            from verl.workers.engine.megatron.models.util import get_thd_quant_align_size

            fused_forward_fn = get_mcore_forward_fused_model_engine_fn(self.model_config.hf_config)
            topk_labels = None
            auxiliary_logits_processor = None
            if distillation_use_topk or score_centering:
                topk_key = "teacher_ids" if distillation_use_topk else "rollout_topk_ids"
                topk_labels = batch[topk_key]
                auxiliary_logits_processor = partial(
                    logits_processor_func,
                    data=batch,
                    data_format="thd",
                    quant_align_size=get_thd_quant_align_size(self.tf_config),
                    min_local_rows=min_local_rows,
                    pad_to_length_bucket=pad_to_length_bucket,
                    cp_layout=cp_layout,
                    local_cp_size=local_cp_size,
                )
            output = fused_forward_fn(
                model=model,
                input_ids=input_ids,
                labels=label,
                multi_modal_inputs=multi_modal_inputs,
                temperature=temperature_value,
                calculate_entropy=calculate_entropy,
                pad_token_id=self.model_config.tokenizer.pad_token_id,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
                router_padding_mask=router_padding_mask,
                pad_to_length_bucket=pad_to_length_bucket,
                position_ids=batch.get("position_ids", None),
                topk_labels=topk_labels,
                auxiliary_logits_processor=auxiliary_logits_processor,
                distillation_only=distillation_only,
            )
        else:
            if not isinstance(temperature, torch.Tensor):
                temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

            temperature = temperature.to(torch.float32)
            assert temperature.shape[0] == input_ids.shape[0]
            temperature = verl_F.expand_as_nested(temperature, input_ids)  # (bsz, j1)
            from verl.workers.engine.megatron.models import get_mcore_engine_forward_fn

            forward_fn = get_mcore_engine_forward_fn(self.model_config.hf_config)
            data_format = "thd"

            logits_processor = partial(
                self._lm_head_logits_processor,
                calculate_sum_pi_squared=calculate_sum_pi_squared,
                calculate_entropy=calculate_entropy,
                distillation_use_topk=distillation_use_topk,
                distillation_only=distillation_only,
                score_centering=score_centering,
                logits_processor_func=logits_processor_func,
                batch=batch,
                data_format=data_format,
                pad_to_length_bucket=pad_to_length_bucket,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
            )

            response_attention_mask = None
            if attention_mask is not None and not loss_mask.is_nested:
                response_attention_mask = attention_mask[:, -loss_mask.shape[-1] :]
            logits_processor_args = {
                "label": label,
                "temperature": temperature,
                "loss_mask": loss_mask,
                "response_attention_mask": response_attention_mask,
            }

            mtp_loss_normalization_factor = None
            if (
                self.model_config.mtp.enable
                and self.model_config.mtp.enable_train
                and self.tf_config.calculate_per_token_loss
            ):
                batch_num_tokens = tu.get_non_tensor_data(batch, key="batch_num_tokens", default=0)
                routed_num_tokens = tu.get_non_tensor_data(batch, key="routed_num_tokens", default=0)
                if batch_num_tokens > 0:
                    mtp_loss_normalization_factor = routed_num_tokens / batch_num_tokens

            output = forward_fn(
                model,
                input_ids,
                multi_modal_inputs,
                logits_processor=logits_processor,
                logits_processor_args=logits_processor_args,
                vision_model=hasattr(self.model_config.hf_config, "vision_config"),
                pad_token_id=self.model_config.tokenizer.pad_token_id,
                data_format=data_format,
                mtp_enable_train=self.model_config.mtp.enable and self.model_config.mtp.enable_train,
                local_cp_size=local_cp_size,
                router_padding_mask=router_padding_mask,
                mtp_loss_normalization_factor=mtp_loss_normalization_factor,
                pad_to_length_bucket=pad_to_length_bucket,
                cp_layout=cp_layout,
                position_ids=batch.get("position_ids", None),
            )

        # Router replay: record routing decisions for R2 mode
        if tu.get_non_tensor_data(batch, key="record_r2_routes", default=False):
            merge_router_topk_indices(
                attention_mask,
                input_ids,
                self.mini_layer_topk_idx_list,
                self.tf_config,
                vp_rank,
                local_cp_size=local_cp_size,
                pad_to_length_bucket=pad_to_length_bucket,
                model=unwrapped_model,
            )

        # Router replay: switch to backward replay mode for next backward pass
        if self.enable_routing_replay and RouterReplayHelper.is_replay_forward_action(
            self.tf_config, vp_rank, model=unwrapped_model
        ):
            set_model_router_replay_action(unwrapped_model, RouterReplayAction.REPLAY_BACKWARD)

        return output, partial(postprocess_micro_batch_func, data=batch, local_cp_size=local_cp_size)

    def postprocess_micro_batch_func(
        self, output, data: TensorDict, forward_only: bool, loss_function, local_cp_size=None
    ):
        # For memory efficiency
        # We move calculation of entropy to compute_log_probs, forward_only == True
        device = data["input_ids"].device
        model_output = self.prepare_model_outputs(output, data)

        if loss_function is not None:
            # TODO(baiyan): How to support hybrid context parallel with dp_group,
            # now the dp_group is not used, so just leave it as is, but what if we need to use it?
            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
            # scale loss by num_micro_batch because megatron will scale loss
            # by n_micro_batch inside pp schedule
            scaled_loss = loss * data["num_micro_batch"]
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device)
            scaled_loss = loss
            metrics = {}
        output = {"loss": loss.detach().item(), "metrics": metrics}
        if forward_only or not self.engine_config.dynamic_context_parallel:
            # Detach before this reaches Megatron's forward_data_store; see detach_tree.
            output["model_output"] = detach_tree(model_output)
        if self.engine_config.dynamic_context_parallel:
            output[DCP_SAMPLE_IDS] = tu.get_non_tensor_data(data, key=DCP_SAMPLE_IDS, default=None)
            output[DCP_GROUP_LEADER] = tu.get_non_tensor_data(data, key=DCP_GROUP_LEADER, default=False)

        # calculate_per_token_loss=True (auto-enabled by Megatron-Bridge at CP>1) puts
        # Megatron in its per-token regime: loss_func must return (loss_sum, num_tokens,
        # output), and finalize_model_grads divides every gradient by the accumulated
        # total_num_tokens. That division is what cancels the MoE router's pre-multiplication
        # of the aux/z loss by num_tokens; a 2-tuple leaves total_num_tokens=0, so the factor
        # is never cancelled (the ~1e4 grad_norm blow-up at CP>1).
        if self.tf_config is not None and self.tf_config.calculate_per_token_loss and loss_function is not None:
            if self.engine_config.dynamic_context_parallel:
                local_num_tokens = tu.get_non_tensor_data(data, key=DCP_LOCAL_NUM_TOKENS, default=None)
                if local_num_tokens is None:
                    raise ValueError("Dynamic CP micro-batch is missing its local token count")
                local_num_tokens = torch.as_tensor(local_num_tokens, device=device, dtype=torch.int)
            else:
                # Static CP replicas contain the same real tokens, so report one CP share.
                cp_size = self.engine_config.context_parallel_size
                local_num_tokens = (self._routed_num_tokens(data) // cp_size).to(torch.int)
            # n_i is the global routed-token count (all-reduced in forward_backward_batch);
            # scaling loss by the same value makes Sum(L_i)/Sum(n_i) recover the loss. Falls
            # back to local counts when not plumbed (single-rank / tests).
            routed_num_tokens = tu.get_non_tensor_data(data, key="routed_num_tokens", default=None)
            if routed_num_tokens is None:
                routed_num_tokens = self._routed_num_tokens(data)
            dp_size = tu.get_non_tensor_data(data, key="dp_size", default=1)
            local_sum = loss * routed_num_tokens / dp_size
            return local_sum, local_num_tokens, output

        # return loss and stats
        return scaled_loss, output


@EngineRegistry.register(model_type="value_model", backend="megatron")
class MegatronEngineWithValueHead(MegatronEngineWithLMHead):
    # for value head
    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        batch: TensorDict = next(batch_iter)
        batch = batch.to(get_device_id())
        model_inputs = self.prepare_model_inputs(batch)
        input_ids = model_inputs["input_ids"]
        multi_modal_inputs = model_inputs["multi_modal_inputs"]
        cp_layout = self._get_context_parallel_layout(unwrap_model(model))

        from verl.workers.engine.megatron.models import get_mcore_engine_forward_fn

        forward_fn = get_mcore_engine_forward_fn(self.model_config.hf_config)

        output = forward_fn(
            model,
            input_ids,
            multi_modal_inputs,
            value_model=True,
            vision_model=hasattr(self.model_config.hf_config, "vision_config"),
            pad_token_id=self.model_config.tokenizer.pad_token_id,
            data_format="thd",
            pad_to_length_bucket=(
                self.engine_config.pad_to_length_bucket if self.engine_config.pad_to_length else None
            ),
            cp_layout=cp_layout,
            position_ids=batch.get("position_ids", None),
        )

        return output, partial(postprocess_micro_batch_func, data=batch)

    def prepare_model_outputs(self, output: dict | torch.Tensor, data: TensorDict):
        return {"values": output}
