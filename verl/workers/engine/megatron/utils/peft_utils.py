# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""Utilities for PEFT (Parameter-Efficient Fine-Tuning) of Megatron in VERL."""


def count_adapter_parameters(model):
    """Count the number of trainable adapter parameters.

    Args:
        model: PyTorch model

    Returns:
        Tuple of (adapter_params, total_params, percentage)
    """
    from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, list):
        unwrapped = unwrapped[0]

    adapter_params = 0
    total_params = 0

    for name, param in unwrapped.named_parameters():
        total_params += param.numel()
        if "lora" in name.lower() or "adapter" in name.lower():
            if param.requires_grad:
                adapter_params += param.numel()

    percentage = 100 * adapter_params / total_params if total_params > 0 else 0

    return adapter_params, total_params, percentage


def print_adapter_info(model):
    """Print information about adapter parameters in the model."""
    adapter_params, total_params, percentage = count_adapter_parameters(model)

    print(f"\n{'=' * 60}")
    print("PEFT Adapter Information:")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Adapter parameters:   {adapter_params:,}")
    print(f"  Trainable percentage: {percentage:.2f}%")
    print(f"{'=' * 60}\n")


def check_lora_parallelism(model):
    """Megatron-Bridge pre-wrap hook: reject adapters that Bridge would silently train or export wrongly.

    Megatron-Bridge was archived before its fixes were merged: pull requests 5635 and 7091 for the tensor-parallel
    conditions, 7093 for sequential experts. Drop a condition once the Megatron-LM that verl uses has the fix.
    """
    from megatron.core import parallel_state

    # Ask the process groups, not the config: null means the TP size, and colocated engines share the first engine's.
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    ep_size = parallel_state.get_expert_model_parallel_world_size()
    expert_tp_size = parallel_state.get_expert_tensor_parallel_world_size()
    for chunk in model:
        for name, module in chunk.named_modules():
            if not hasattr(module, "adapter"):
                continue
            if ".experts." in name and expert_tp_size > 1:
                setting, issue = (
                    f"expert_tensor_parallel_size=1 on every Megatron engine (it is {expert_tp_size}; null means "
                    "tensor_model_parallel_size). A larger expert_model_parallel_size keeps the expert memory per GPU",
                    5634,
                )
            elif ".experts.local_experts." in name and ep_size > 1:
                setting, issue = "override_transformer_config.moe_grouped_gemm=True", 7092
            elif (
                name.endswith(".shared_experts.linear_fc2")
                and tp_size > 1
                and module.to_wrap.config.moe_shared_expert_overlap
            ):
                setting, issue = "override_transformer_config.moe_shared_expert_overlap=False", 5634
            else:
                continue
            raise NotImplementedError(
                f"LoRA on {name} needs {setting}. Megatron-Bridge would otherwise train or export a wrong adapter "
                f"without an error, see https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/{issue}. Please change "
                "the setting, or leave this layer out of lora.target_modules."
            )
    return model


def build_peft_config_for_vllm(lora_config: dict) -> dict:
    """Build the ``peft_config`` every rollout backend receives, from megatron's LoRA config.

    Args:
        lora_config: Megatron lora configuration dictionary.

    Returns:
        A dict accepted by both vLLM's PEFTHelper.from_dict() and SGLang's adapter loader.
    """
    from peft import PeftType, TaskType

    return {
        "task_type": TaskType.CAUSAL_LM,
        "peft_type": PeftType.LORA,
        "r": lora_config.get("rank", 0),
        "lora_alpha": lora_config.get("alpha", 32),
        # vLLM doesn't really use target_modules to determine which modules
        # to apply LoRA to, so we set "all-linear" as a placeholder.
        "target_modules": "all-linear",
        "bias": "none",
        "lora_dropout": lora_config.get("dropout", 0.0),
    }


def is_3d_moe_vllm_model(hf_config) -> bool:
    """Whether the vLLM rollout target treats this model as a 3D-MoE LoRA model.

    vLLM classifies a model as 3D-MoE when the model class sets
    ``is_3d_moe_weight = True`` (a ``ClassVar`` on the vLLM model class, *not* an HF
    config field) and ``enable_mixed_moe_lora_format`` is off — see
    ``vllm/lora/model_manager.py``'s ``_is_3d_moe_model``. The flag is set on the class
    definition (e.g. ``Qwen3_5MoeForConditionalGeneration``,
    ``Qwen3VLMoeForConditionalGeneration``, ``GptOssForCausalLM``,
    ``InternS1ProForConditionalGeneration``); pure-text MoE classes such as
    ``Qwen3_5MoeForCausalLM`` do *not* set it.

    The training/export side only has the HF config (no live vLLM model), so this
    resolves the vLLM model class from the HF ``architectures`` field via vLLM's
    registry and reads the static class attribute — no model instantiation. Returns
    ``False`` for unknown architectures, non-vLLM setups, or any import failure.
    """
    architectures = getattr(hf_config, "architectures", None) or []
    if not architectures:
        return False
    try:
        import importlib

        from vllm.model_executor.models.registry import _VLLM_MODELS
    except Exception:
        return False

    for arch in architectures:
        entry = _VLLM_MODELS.get(arch)
        if entry is None:
            continue
        module_path, class_name = entry
        try:
            mod = importlib.import_module(f"vllm.model_executor.models.{module_path}")
            cls = getattr(mod, class_name, None)
        except Exception:
            continue
        if cls is not None and bool(getattr(cls, "is_3d_moe_weight", False)):
            return True
    return False


__all__ = [
    "count_adapter_parameters",
    "print_adapter_info",
    "check_lora_parallelism",
    "build_peft_config_for_vllm",
    "is_3d_moe_vllm_model",
]
