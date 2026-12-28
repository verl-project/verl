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
import importlib.machinery
import importlib.util
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING
from transformers import AutoConfig

from verl.base_config import BaseConfig
from verl.plugin.platform import get_platform
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.misc.fs import copy_to_local
from verl.utils.misc.import_utils import import_external_libs
from verl.utils.tensor.model import get_generation_config, update_model_config

__all__ = [
    "BaseModelConfig",
    "HFModelConfig",
    "MtpConfig",
    "SharedVisionEncoderConfig",
    "get_hf_head_dtype",
    "resolve_fused_kernel_backend",
]

_AUTO_FUSED_KERNEL_BACKEND = "auto"
_ASCEND_950_DEVICE_NAMES = ("Ascend910_95", "Ascend950")


def get_hf_head_dtype(hf_config: Any) -> Any:
    """Read LM head precision after HFModelConfig has applied overrides to the checkpoint config."""
    requested = getattr(hf_config, "head_dtype", None)
    if isinstance(requested, str):
        requested = requested.lower()
        return {"half": "fp16", "float": "fp32"}.get(requested, requested)
    return requested


def _is_tilelang_available(vendor_name: str) -> bool:
    """Check whether TileLang (and its Ascend backend on Huawei NPU) is installed without importing it."""
    try:
        tilelang_spec = importlib.util.find_spec("tilelang")
    except (ModuleNotFoundError, ValueError):
        return False
    if tilelang_spec is None:
        return False
    if vendor_name != "huawei":
        return True
    if "tilelang.ascend" in sys.modules:
        return True
    search_locations = tilelang_spec.submodule_search_locations
    if search_locations:
        return importlib.machinery.PathFinder.find_spec("tilelang.ascend", search_locations) is not None
    try:
        return importlib.util.find_spec("tilelang.ascend") is not None
    except (ModuleNotFoundError, ValueError):
        return False


def resolve_fused_kernel_backend(
    impl_backend: Optional[str],
    *,
    defer_if_unavailable: bool = False,
) -> Optional[str]:
    """Resolve ``"auto"`` fused-kernel backend selection for the active accelerator platform.

    Args:
        impl_backend: Requested backend name (e.g. ``"auto"``, ``"triton"``, ``"tilelang"``, ``"liger"``).
        defer_if_unavailable: When ``True`` and no accelerator runtime is visible in the current
            process (such as a CPU-only Ray coordinator actor), keep ``"auto"`` unresolved so worker
            processes with real accelerators resolve it locally.

    Returns:
        The resolved backend name, or ``impl_backend`` unchanged if not ``"auto"`` (or deferred).
    """
    if impl_backend != _AUTO_FUSED_KERNEL_BACKEND:
        return impl_backend

    platform = get_platform()
    is_available = platform.is_available() if hasattr(platform, "is_available") else True
    if not is_available:
        return _AUTO_FUSED_KERNEL_BACKEND if defer_if_unavailable else "triton"

    if platform.vendor_name == "nvidia":
        return "tilelang" if _is_tilelang_available("nvidia") else "triton"
    if platform.vendor_name != "huawei":
        return "triton"

    try:
        device_name = platform.device_module.get_device_name()
    except RuntimeError:
        return "triton"
    if any(name in device_name for name in _ASCEND_950_DEVICE_NAMES) and _is_tilelang_available("huawei"):
        return "tilelang"
    return "triton"


_resolve_fused_kernel_backend = resolve_fused_kernel_backend


@dataclass
class BaseModelConfig(BaseConfig):
    """Base configuration for a model.
    Contains core settings for loading and initializing a pretrained model checkpoint.

    Args:
        path (str): Path to pretrained model weights.
        tokenizer_path (Optional[str]): Tokenizer path (defaults to actor's model path if not set).
        override_config (dict): Hugging Face config override.
        external_lib (Optional[str]): External model implementation (optional).
        trust_remote_code (bool): Whether to trust remote code from Hugging Face models.
        lora (dict[str, Any]): LoRA configuration dictionary.
    """

    path: str = "~/models/deepseek-llm-7b-chat"
    tokenizer_path: Optional[str] = None
    override_config: dict[str, Any] = field(default_factory=dict)
    external_lib: Optional[str] = None
    trust_remote_code: bool = False
    lora: dict[str, Any] = field(default_factory=dict)


@dataclass
class MtpConfig(BaseConfig):
    """
    Configuration for MTP model.

    enable: Enable loading and saving of MTP parameters, but do not use them

    enable_train: Whether to enable using MTP parameters during training
    enable_rollout: Whether to enable using MTP parameters during rollout

    Training parameters:
        detach_encoder: Whether to detach encoder parameters during MTP training
        mtp_loss_scaling_factor: Loss scaling factor during MTP training

    vLLM rollout parameters:
        method: "mtp"
        num-speculative-tokens: 1

    SGLang rollout parameters:
        speculative-algorithm: EAGLE
        speculative-num-steps: 3
        speculative-eagle-topk: 1
        speculative-num-draft-tokens: 4
    """

    enable: bool = False
    enable_train: bool = False
    enable_rollout: bool = False

    detach_encoder: bool = False
    mtp_loss_scaling_factor: float = 0.1

    speculative_algorithm: str = "EAGLE"
    speculative_num_steps: int = 3
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 4

    method: str = "mtp"
    num_speculative_tokens: int = 1


@dataclass
class SharedVisionEncoderConfig(BaseConfig):
    """Configuration for shared frozen vision encoder (encode once, reuse in rollout & training)."""

    enable: bool = False
    num_workers: int = 1
    device: str = "auto"
    dtype: str = "bfloat16"
    strip_train_vision_tower: bool = True
    offload_to_cpu: bool = False
    # Path B-1 deduplicated storage & async prefetch settings ("transfer_queue" or "inline")
    storage_mode: str = "transfer_queue"
    store_partition: str = "shared_vision_embeds"
    prefetch_depth: int = 2
    worker_cache_max_gb: float = 4.0
    reattach_vision_on_save: bool = True
    # Path B-3 rollout-side vLLM ECConnector settings (zero-fork plugin via ec_connector_module_path)
    vllm_ec_transfer: bool = False
    ec_shared_storage_path: str = "/dev/shm/verl_sve_ec"


@dataclass
class HFModelConfig(BaseConfig):
    # note that we separate model_path, model_config_path and tokenizer_path in case they are different
    _mutable_fields = {
        "model_type",
        "hf_config_path",
        "tokenizer_path",
        "hf_config",
        "generation_config",
        "tokenizer",
        "processor",
        "local_path",
        "architectures",
        "local_hf_config_path",
        "local_tokenizer_path",
        "mtp",
        "shared_vision_encoder",
    }

    path: str = MISSING
    local_path: Optional[str] = None
    hf_config_path: Optional[str] = None
    local_hf_config_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    local_tokenizer_path: Optional[str] = None

    # model type, e.g., "language_model", "value_model"
    model_type: str = "language_model"

    # whether to load tokenizer. This is useful when we only want to load model config
    load_tokenizer: bool = True

    hf_config: Any = None
    generation_config: Any = None
    tokenizer: Any = None
    processor: Any = None

    # whether to use shared memory
    use_shm: bool = False
    trust_remote_code: bool = False

    # custom chat template for the model
    custom_chat_template: Optional[str] = None

    external_lib: Any = None

    override_config: dict = field(default_factory=dict)

    enable_gradient_checkpointing: bool = True
    enable_activation_offload: bool = False

    use_remove_padding: bool = True

    # TODO: unify fsdp and megatron lora config
    # fsdp lora related. We may setup a separate config later
    lora_rank: int = 0
    lora_alpha: int = 16
    target_modules: Optional[Any] = "all-linear"  # allow both "all-linear" and ["q_proj","k_proj"]
    target_parameters: Optional[list[str]] = None  # for lora adapter on nn.Parameter

    exclude_modules: Optional[str] = None

    # megatron lora config
    lora: dict[str, Any] = field(default_factory=dict)

    # path to pre-trained LoRA adapter to load for continued training
    lora_adapter_path: Optional[str] = None
    use_liger: bool = False

    use_fused_kernels: bool = True
    fused_kernel_options: dict = field(default_factory=dict)

    architectures: Optional[list[str]] = None

    mtp: MtpConfig = field(default_factory=MtpConfig)

    shared_vision_encoder: SharedVisionEncoderConfig = field(default_factory=SharedVisionEncoderConfig)

    def __post_init__(self):
        import_external_libs(self.external_lib)

        if self.fused_kernel_options is not None:
            impl_backend = self.fused_kernel_options.get("impl_backend", _AUTO_FUSED_KERNEL_BACKEND)
            # In CPU-only Ray actors (e.g. RL trainer TaskRunnerV1), accelerators are hidden
            # (platform.is_available() is False). Defer resolving "auto" until the config reaches
            # a real GPU/NPU worker instead of locking it to "triton" on the controller actor.
            self.fused_kernel_options["impl_backend"] = resolve_fused_kernel_backend(
                impl_backend, defer_if_unavailable=True
            )

        if self.hf_config_path is None:
            self.hf_config_path = self.path
        if self.tokenizer_path is None:
            self.tokenizer_path = self.path

        self.local_path = copy_to_local(self.path, use_shm=self.use_shm)

        # construct tokenizer
        if self.load_tokenizer:
            self.local_tokenizer_path = copy_to_local(self.tokenizer_path, use_shm=self.use_shm)
            self.tokenizer = hf_tokenizer(self.local_tokenizer_path, trust_remote_code=self.trust_remote_code)
            self.processor = hf_processor(self.local_tokenizer_path, trust_remote_code=self.trust_remote_code)

        # For base models (e.g. Qwen3.5-2b-Base), the processor may not have a chat_template
        # while the tokenizer does. Sync it so that processor.apply_chat_template() works.
        if (
            self.processor is not None
            and not getattr(self.processor, "chat_template", None)
            and getattr(self.tokenizer, "chat_template", None)
        ):
            self.processor.chat_template = self.tokenizer.chat_template

        if self.custom_chat_template is not None:
            if self.processor is not None:
                self.processor.chat_template = self.custom_chat_template
            else:
                self.tokenizer.chat_template = self.custom_chat_template

        self.local_hf_config_path = copy_to_local(self.hf_config_path, use_shm=self.use_shm)
        self.generation_config = get_generation_config(
            self.local_hf_config_path, trust_remote_code=self.trust_remote_code
        )

        # construct hf_config
        attn_implementation = self.override_config.get("attn_implementation", "flash_attention_2")
        try:
            self.hf_config = AutoConfig.from_pretrained(
                self.local_hf_config_path,
                trust_remote_code=self.trust_remote_code,
                attn_implementation=attn_implementation,
            )
        except ValueError as error:
            lookup_error = error.__cause__ or error.__context__
            if isinstance(lookup_error, KeyError) and lookup_error.args == ("deepseek_v4",):
                from vllm.transformers_utils.config import get_config

                self.hf_config = get_config(
                    self.local_hf_config_path,
                    trust_remote_code=self.trust_remote_code,
                    attn_implementation=attn_implementation,
                )
            elif isinstance(lookup_error, KeyError) and lookup_error.args == ("deepseek_v41",):
                from veomni.models.auto import build_config

                self.hf_config = build_config(
                    self.local_hf_config_path,
                    trust_remote_code=self.trust_remote_code,
                    attn_implementation=attn_implementation,
                )
            else:
                raise

        override_config_kwargs = {}

        if self.tokenizer is not None:
            override_config_kwargs.update(
                {
                    "bos_token_id": self.tokenizer.bos_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "pad_token_id": self.tokenizer.pad_token_id,
                }
            )

        # TODO: (vermouth1992). self.config.model in megatron differs from that of fsdp in the override_config.
        override_config = (
            self.override_config["model_config"] if "model_config" in self.override_config else self.override_config
        )
        override_config_kwargs.update(override_config)
        update_model_config(self.hf_config, override_config_kwargs=override_config_kwargs)

        self.share_embeddings_and_output_weights = getattr(self.hf_config, "tie_word_embeddings", False)

        # get model architectures
        self.architectures = getattr(self.hf_config, "architectures", None)
        assert self.architectures is not None and len(self.architectures) == 1, (
            "Expect only one architecture, got {}".format(self.architectures)
        )

        # per model patch
        if getattr(self.hf_config, "model_type", None) == "kimi_vl":
            self.hf_config.text_config.topk_method = "greedy"

        # When MTP is disabled, zero out MTP layer counts from hf_config so that
        # downstream engine/worker code does not need to handle each MTP field format
        # individually. Supports both DeepSeek-style (num_nextn_predict_layers) and
        # Qwen3.5-style (mtp_num_hidden_layers, possibly nested under text_config).
        if not self.mtp.enable:
            if hasattr(self.hf_config, "num_nextn_predict_layers"):
                self.hf_config.num_nextn_predict_layers = 0
            if hasattr(self.hf_config, "mtp_num_hidden_layers"):
                self.hf_config.mtp_num_hidden_layers = 0
            if hasattr(self.hf_config, "text_config") and hasattr(self.hf_config.text_config, "mtp_num_hidden_layers"):
                self.hf_config.text_config.mtp_num_hidden_layers = 0

        # Ensure target_modules is a str or list[str] (only if not None)
        if self.target_modules is not None:
            if not isinstance(self.target_modules, (str | list)):
                raise TypeError(
                    "target_modules must be a string or a list of strings, "
                    f"but got {type(self.target_modules).__name__}"
                )
            if isinstance(self.target_modules, list):
                for x in self.target_modules:
                    if not isinstance(x, str):
                        raise TypeError(
                            f"All elements in target_modules list must be strings, but found {type(x).__name__}"
                        )

    def get_processor(self):
        return self.processor if self.processor is not None else self.tokenizer
