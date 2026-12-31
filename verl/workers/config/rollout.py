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
import json
import math
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING, DictConfig, OmegaConf

from verl.base_config import BaseConfig
from verl.utils.profiler import ProfilerConfig
from verl.utils.tensor.torch_dtypes import PrecisionType
from verl.workers.config.disaggregation import DisaggregationConfig
from verl.workers.config.kv_cache_pool import KVCachePoolConfig
from verl.workers.config.model import MtpConfig, get_hf_head_dtype

__all__ = [
    "SamplingConfig",
    "MultiTurnConfig",
    "CustomAsyncServerConfig",
    "AgentLoopConfig",
    "TraceConfig",
    "ServerConfig",
    "PrometheusConfig",
    "RolloutConfig",
    "PrefixCacheSaltConfig",
    "RolloutQuantizationConfig",
    "CheckpointEngineConfig",
]


def validate_min_p(min_p: float) -> None:
    """Validate the training or validation min-p sampling threshold."""
    if not 0.0 <= min_p <= 1.0:
        raise ValueError(f"min_p must be in [0, 1], got {min_p!r}.")


def validate_rollout_min_p(rollout: BaseConfig | DictConfig) -> None:
    """Validate both sampling rules before vLLM can silently clear min_p in greedy mode."""
    validation = rollout.get("val_kwargs") or {}
    for prefix, rule in (("", rollout), ("val_kwargs.", validation)):
        min_p = rule.get("min_p", 0.0)
        validate_min_p(min_p)
        if min_p > 0 and rollout.get("name") == "vllm" and rule.get("temperature", 1.0) <= 0:
            raise ValueError(
                f"vLLM {prefix}min_p > 0 requires stochastic sampling with a positive {prefix}temperature."
            )


def validate_support_rollout_config(rollout: BaseConfig | DictConfig) -> None:
    """Require a stochastic vLLM law that the actor can score with its dense logits."""
    engine_kwargs = [(rollout.get("engine_kwargs") or {}).get("vllm") or {}]
    disaggregation = rollout.get("disaggregation") or {}
    if disaggregation.get("enabled"):
        engine_kwargs.extend(disaggregation.get(f"{role}_engine_kwargs") or {} for role in ("prefill", "decode"))
    vllm_options = [
        {key.replace("-", "_"): value for key, value in options.items() if value is not None}
        for options in engine_kwargs
    ]
    if rollout.get("name") != "vllm" or not rollout.get("calculate_log_probs", False):
        raise ValueError("Support-aware rollout correction requires rollout.name=vllm and calculate_log_probs=true.")
    mode = rollout.get("logprobs_mode", "processed_logprobs")
    if mode != "processed_logprobs" or any(opts.get("logprobs_mode", mode) != mode for opts in vllm_options):
        raise ValueError("Support-aware rollout correction requires vLLM logprobs_mode=processed_logprobs.")
    temperature = rollout.get("temperature", 1.0)
    # vLLM SamplingParams rounds any smaller positive temperature up to 0.01.
    if not math.isfinite(temperature) or temperature < 0.01 or not rollout.get("do_sample", True):
        raise ValueError("Support-aware rollout correction requires stochastic training with temperature >= 0.01.")
    top_k = rollout.get("top_k", -1)
    if type(top_k) is not int or top_k < -1:
        raise ValueError("Support-aware sampling requires top_k=-1, 0 or a positive integer.")
    head_size = rollout.get("topk_log_probs", 0)
    if type(head_size) is not int or head_size < 0:
        raise ValueError("Support-aware rollout.topk_log_probs must be a nonnegative integer.")
    if not 0 < rollout.get("top_p", 1.0) <= 1 or not 0 <= rollout.get("min_p", 0.0) <= 1:
        raise ValueError("Support-aware sampling requires 0 < top_p <= 1 and 0 <= min_p <= 1.")
    if rollout.get("repetition_penalty", 1.0) != 1.0 or any(opts.get("logits_processors") for opts in vllm_options):
        raise ValueError("Support-aware sampling requires repetition_penalty=1 and no custom vLLM logits_processors.")


def validate_support_sampling_params(params: Any, expected: dict) -> None:
    """Check the effective vLLM request after hooks and SamplingParams canonicalization."""
    if params.logprobs is None:
        raise ValueError("Support-aware rollout requires sampled-token logprobs.")
    for name, value in expected.items():
        actual = getattr(params, name)
        if name == "top_k" and actual in (-1, 0) and value in (-1, 0):
            continue
        if actual != value:
            raise ValueError(f"Support-aware rollout expected {name}={value!r}, effective vLLM value is {actual!r}.")
    for name in ("thinking_token_budget", "trace_decode_token_ids"):
        if getattr(params, name, None) is not None:
            raise ValueError(f"Support-aware rollout cannot reconstruct vLLM {name}.")
    for name in (
        "presence_penalty",
        "frequency_penalty",
        "min_tokens",
        "logit_bias",
        "allowed_token_ids",
        "bad_words",
        "structured_outputs",
        "logits_processors",
        "logprob_token_ids",
    ):
        if getattr(params, name, None):
            raise ValueError(f"Support-aware rollout cannot reconstruct vLLM sampling with {name} enabled.")


@dataclass
class SamplingConfig(BaseConfig):
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    do_sample: bool = True
    n: int = 1
    min_p: float = 0.0

    def __post_init__(self):
        validate_min_p(self.min_p)


@dataclass
class MultiTurnConfig(BaseConfig):
    _mutable_fields = {"max_assistant_turns", "max_user_turns"}

    enable: bool = False
    max_assistant_turns: Optional[int] = None
    tool_config_path: Optional[str] = None
    function_tool_path: Optional[str] = None
    max_user_turns: Optional[int] = None
    max_parallel_calls: int = 1
    max_tool_response_length: int = 256
    tool_response_truncate_side: str = "middle"
    use_inference_chat_template: bool = False
    tokenization_sanity_check_mode: str = "strict"
    format: str = "hermes"
    num_repeat_rollouts: Optional[int] = None


@dataclass
class CustomAsyncServerConfig(BaseConfig):
    path: Optional[str] = None
    name: Optional[str] = None


@dataclass
class AgentLoopConfig(BaseConfig):
    num_workers: int = 8
    default_agent_loop: str = "single_turn_agent"
    agent_loop_config_path: Optional[str] = None
    custom_async_server: CustomAsyncServerConfig = field(default_factory=CustomAsyncServerConfig)
    # Fully qualified class name for custom AgentLoopManager (e.g., "mypackage.module.MyManager").
    # Security: This class will be dynamically imported via importlib. Only use trusted class paths.
    agent_loop_manager_class: Optional[str] = None


@dataclass
class TraceConfig(BaseConfig):
    project_name: Optional[str] = None
    experiment_name: Optional[str] = None
    backend: Optional[str] = None
    token2text: bool = False
    max_samples_per_step_per_worker: Optional[int] = None
    enable_otel: bool = False

    def __post_init__(self):
        if self.max_samples_per_step_per_worker is not None and self.max_samples_per_step_per_worker < 0:
            raise ValueError("`max_samples_per_step_per_worker` must be a non-negative integer or null.")


@dataclass
class ServerConfig(BaseConfig):
    """
    Configuration for SGLang server when running in server mode
    """

    timeout: float = 60.0
    max_attempts: int = 3
    retry_delay: float = 2.0
    max_connections: int = 1000
    max_start_wait_time: float = 300.0


@dataclass
class PrefixCacheSaltConfig(BaseConfig):
    """Prefix-cache salting and salt lifetime policy, decoupled from ``external_kv_cache_invalidation``.

    Both external KV invalidation (``external_kv_cache_invalidation="salt"``) and local keep-mode
    prefix isolation (e.g. ``pause_generation(mode="keep", clear_cache=False)``) share the same
    underlying salt mechanism. Enabling this sub-config turns on versioned prefix-cache salting
    (``"<run>:<version>"``) without altering ``external_kv_cache_invalidation`` (leaving external KV
    connector resets and connector compatibility checks untouched).
    """

    # Enable versioned prefix-cache salting independently of external_kv_cache_invalidation.
    enable: bool = False

    # Maximum weight-version age a session's initial salt may be carried across weight updates before
    # re-pinning to the current version (0 = strict per-version salt, no cross-version carry).
    # Requires enable=True and cannot be combined with external_kv_cache_invalidation="salt".
    carried_max_age: int = 0

    def __post_init__(self) -> None:
        if self.carried_max_age < 0:
            raise ValueError(f"rollout.prefix_cache_salt.carried_max_age must be >= 0, got {self.carried_max_age}")
        if self.carried_max_age > 0 and not self.enable:
            raise ValueError(
                "rollout.prefix_cache_salt.carried_max_age > 0 requires rollout.prefix_cache_salt.enable=True"
            )


@dataclass
class PrometheusConfig(BaseConfig):
    """
    Configuration for Prometheus server
    """

    # whether enable prometheus on server mode rollout
    enable: bool = False
    # Port number that Prometheus listens on, default is 9090
    port: int = 9090
    # Path to Prometheus configuration file
    file: str = "/tmp/ray/session_latest/metrics/prometheus/prometheus.yml"
    # Specify served_model_name to avoid displaying overly long model paths in Grafana
    served_model_name: Optional[str] = None


@dataclass
class CheckpointEngineConfig(BaseConfig):
    """
    Configuration for checkpoint engine to update weights from trainer to rollout
    """

    _mutable_fields = {"backend"}

    # Backend for checkpoint engine: naive, nccl, nixl, hccl, delta_sharded,
    # vllm_ipc, vllm_nccl, vllm_sparse_nccl, vllm_sharded_rdt, vllm_nccl_m2n
    backend: Optional[str] = "naive"
    # Bucket size in MB to transfer multiple weights at one time
    update_weights_bucket_megabytes: int = 2048
    # Additional keyword arguments for checkpoint engine
    engine_kwargs: dict = field(default_factory=dict)
    # If set, this Python module is imported on every worker process before the
    # backend is instantiated, allowing custom backends to register themselves
    # in CheckpointEngineRegistry.
    custom_backend_module: Optional[str] = None


@dataclass
class RolloutQuantizationConfig(BaseConfig):
    """Low-precision rollout as a compressed-tensors ``quantization_config``; the trainer quantizes the weights.

    Either pick compressed-tensors presets per layer kind (``linear`` / ``moe`` / ``ignore``),
    or point ``config_file`` at a complete compressed-tensors ``quantization_config`` JSON.
    """

    # Preset for dense linear layers (attention, dense MLP, shared experts), e.g. FP8_BLOCK.
    linear: Optional[str] = None
    # Preset for routed experts, e.g. FP8_BLOCK.
    moe: Optional[str] = None
    # Activation override for the routed experts, as vLLM's quantization_config.moe.activation;
    # moe=NVFP4 defaults to nvfp4_per_token.
    moe_activation: Optional[str] = None
    # Extra "re:" patterns kept in high precision.
    ignore: list[str] = field(default_factory=list)
    # compressed-tensors quantization_config JSON, used as is; exclusive with the fields above.
    config_file: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return bool(self.linear or self.moe or self.config_file)

    def build_quantization_config(self, model_path: str) -> dict[str, Any]:
        """HF ``quantization_config`` the rollout engine starts from and the trainer quantizes refits to."""
        from verl.workers.qat.quant_config import build_compressed_tensors_config

        return build_compressed_tensors_config(
            linear=self.linear,
            moe=self.moe,
            ignore=self.ignore,
            config_file=self.config_file,
            model_path=model_path,
            moe_activation=self.moe_activation,
        )


def validate_vllm_head_dtype(hf_config: Any, vllm_model_config: Any) -> None:
    """Check the actor's configured LM head precision against vLLM's resolved projection dtype."""
    requested = get_hf_head_dtype(hf_config)
    if requested is None:
        return

    expected = vllm_model_config.dtype if requested == "model" else PrecisionType.to_dtype(requested)
    actual = getattr(vllm_model_config, "head_dtype", None)
    if actual != expected:
        raise RuntimeError(
            f"Actor head_dtype resolves to {expected}, but vLLM resolved {actual}. "
            "Check rollout.engine_kwargs.vllm.hf_overrides.head_dtype."
        )


# vLLM KV connectors that key their store by vLLM's prefix block hashes, which carry the cache_salt.
# Whether or not they implement reset_cache(), old-version entries are never matched under "salt".
# Others (e.g. LMCacheConnectorV1, which looks up by raw token ids) would serve old-version KV.
# AscendStoreConnector keys its store by vLLM block hashes, same as MooncakeStoreConnector.
# kv_cache_pool emits one of those two, chosen by platform at engine start.
_SALTED_VLLM_KV_CONNECTORS = (
    "MooncakeStoreConnector",
    "AscendStoreConnector",
    "OffloadingConnector",
    "LMCacheMPConnector",
    "HF3FSKVConnector",
)


def _last_cli_bool(mapping, name: str) -> bool | None:
    """Return the boolean CLI value for ``name``, preferring the hyphen key over the underscore key."""
    if not mapping:
        return None
    underscore_value = None
    hyphen_value = None
    for key, value in mapping.items():
        if isinstance(value, bool) and str(key).replace("-", "_") == name:
            if "-" in str(key):
                hyphen_value = value
            else:
                underscore_value = value
    return hyphen_value if hyphen_value is not None else underscore_value


def _has_kv_transfer_payload(mapping) -> bool:
    """True when either CLI spelling carries a non-empty kv transfer payload."""
    if not mapping:
        return False
    return any(mapping.get(key) for key in ("kv_transfer_config", "kv-transfer-config"))


def _pool_prefix_caching_disabled(vllm_kwargs, disaggregation) -> bool:
    """True when the flag vLLM receives would turn prefix caching off."""
    shared = _last_cli_bool(vllm_kwargs, "enable_prefix_caching")
    if not disaggregation.enabled:
        return shared is False
    for role_kwargs in (disaggregation.prefill_engine_kwargs, disaggregation.decode_engine_kwargs):
        effective = shared
        role_value = _last_cli_bool(role_kwargs, "enable_prefix_caching")
        if role_value is not None:
            effective = role_value
        if effective is False:
            return True
    return False


def _check_salted_kv_connectors(engine_kwargs) -> None:
    vllm_kwargs = (engine_kwargs or {}).get("vllm", {}) or {}
    # Keys reach vLLM as CLI flags spelled as written, so both spellings set the connector.
    transfer = vllm_kwargs.get("kv_transfer_config") or vllm_kwargs.get("kv-transfer-config")
    if isinstance(transfer, str):
        transfer = json.loads(transfer)
    pending = [transfer] if transfer else []
    while pending:
        connector = pending.pop()
        name = connector.get("kv_connector")
        if name == "MultiConnector":
            pending.extend((connector.get("kv_connector_extra_config") or {}).get("connectors", []))
        elif name not in _SALTED_VLLM_KV_CONNECTORS:
            raise ValueError(
                f"external_kv_cache_invalidation='salt' keeps the KV connector's store across weight updates, "
                f"so it requires a connector keyed by vLLM block hashes {_SALTED_VLLM_KV_CONNECTORS}; got {name!r}"
            )


SGLANG_SAMPLING_MASK_TIE_HEADROOM = 256


def validate_sglang_score_centering_sampling(
    top_k: int, top_p: float, min_p: float = 0.0, *, temperature: float | None = None
) -> None:
    if temperature is not None and (not math.isfinite(temperature) or temperature < 1e-6):
        raise ValueError(
            "SGLang score centering requires stochastic sampling with temperature >= 1e-6 "
            "(SGLang treats lower temperatures as greedy)."
        )
    if not (0.0 < top_p <= 1.0 and 0.0 <= min_p <= 1.0):
        raise ValueError("SGLang score centering requires top_p in (0, 1] and min_p in [0, 1].")
    if top_k <= 0 and (top_p < 1.0 or min_p > 0.0):
        raise ValueError(
            "SGLang score centering requires sampling top_k > 0 when top_p < 1 or min_p > 0. "
            "Set a finite rollout.top_k > 0 or use untruncated sampling (top_k=-1, top_p=1.0, min_p=0.0)."
        )


def validate_sglang_sampling_mask_config(
    *,
    mtp: Mapping[str, Any] | None,
    engine_kwargs: Mapping[str, Any],
    disaggregation: Mapping[str, Any] | None,
) -> None:
    """Validate server settings for score centering with finite top_k."""
    if mtp is not None and mtp.get("enable", False) and mtp.get("enable_rollout", False):
        algorithm = mtp.get("speculative_algorithm", MtpConfig.speculative_algorithm)
    else:
        sglang_kwargs = engine_kwargs.get("sglang")
        algorithm = sglang_kwargs.get("speculative_algorithm") if sglang_kwargs is not None else None
    if algorithm is not None and (
        not isinstance(algorithm, str) or algorithm.upper() not in ("", "NONE", "DFLASH", "DSPARK")
    ):
        raise ValueError(
            "SGLang return_sampling_mask requires speculative decoding to be disabled or to use DFlash/DSPARK; "
            f"got speculative_algorithm={algorithm!r}."
        )

    if disaggregation is not None and disaggregation.get("enabled", False):
        enabled = os.getenv("SGLANG_ENABLE_DISAGG_SAMPLING_MASK", "").lower()
        if enabled not in ("1", "true", "yes", "y"):
            warnings.warn(
                "SGLang return_sampling_mask with disaggregated serving requires "
                "SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on both prefill and decode servers. "
                "The flag is disabled in the driver environment. Remote prefill and decode workers "
                "in multi-node Ray deployments may set it independently.",
                UserWarning,
                stacklevel=2,
            )


@dataclass
class RolloutConfig(BaseConfig):
    _mutable_fields = {
        "max_model_len",
        "max_num_batched_tokens",
        "load_format",
        "engine_kwargs",
        "prompt_length",
        "response_length",
        "expert_parallel_size",
        "moe_tensor_parallel_size",
        "full_determinism",
        "max_num_seqs",
        "prefix_cache_namespace",
    }

    name: Optional[str] = MISSING
    mode: str = "async"
    nnodes: int = 0
    n_gpus_per_node: int = 8

    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    do_sample: bool = True
    n: int = 1
    repetition_penalty: float = 1.0
    min_p: float = 0.0

    # Whether to enable full determinism for reproducibility.
    full_determinism: bool = False

    # Random seed for rollout. Used as the seed for vLLM sampling and
    # enable_full_determinism() when full_determinism is True. With SGLang
    # deterministic inference, per-request sampling seeds are derived from it.
    seed: int = 42

    # Early termination threshold for multi-turn rollout in sglang.
    # Abort remaining requests when (1 - over_sample_rate) * total_requests are completed.
    over_sample_rate: float = 0.0

    prompt_length: int = 512
    response_length: int = 512

    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.5
    standalone_gpu_memory_utilization: Optional[float] = None
    ignore_eos: bool = False
    enforce_eager: bool = False
    cudagraph_capture_sizes: Optional[list] = None
    free_cache_engine: bool = True
    data_parallel_size: int = 1
    expert_parallel_size: int = 1
    tensor_model_parallel_size: int = 2
    pipeline_model_parallel_size: int = 1
    moe_tensor_parallel_size: int = 1
    max_num_batched_tokens: int = 8192
    logprobs_mode: Optional[str] = "processed_logprobs"
    scheduling_policy: Optional[str] = "fcfs"

    # TODO: enable train_kwargs
    # train_sampling_config: SamplingConfig = field(default_factory=SamplingConfig)

    val_kwargs: SamplingConfig = field(default_factory=SamplingConfig)

    max_model_len: Optional[int] = None
    max_num_seqs: int = 1024

    # Ray max_concurrency of the rollout server actor.
    ray_actor_max_concurrency: int = 1024

    # note that the logprob computation should belong to the actor
    log_prob_micro_batch_size: Optional[int] = None
    log_prob_micro_batch_size_per_gpu: Optional[int] = None
    log_prob_use_dynamic_bsz: bool = True
    log_prob_max_token_len_per_gpu: int = 16384

    disable_log_stats: bool = True

    multi_stage_wake_up: bool = False
    engine_kwargs: dict = field(default_factory=dict)

    calculate_log_probs: bool = False

    # Sampler top-k log-probs per generated token and support-recording budget for score centering; 0 disables.
    topk_log_probs: int = 0

    agent: AgentLoopConfig = field(default_factory=AgentLoopConfig)

    trace: TraceConfig = field(default_factory=TraceConfig)

    multi_turn: MultiTurnConfig = field(default_factory=MultiTurnConfig)

    # Server configuration for sglang server mode
    server: ServerConfig = field(default_factory=ServerConfig)

    # Use Prometheus to collect and monitor rollout statistics
    prometheus: PrometheusConfig = field(default_factory=PrometheusConfig)

    # Extension point for custom configurations
    custom: Optional[dict] = None

    # Fully qualified class name for a custom CheckpointEngineManager. When set, the trainer
    # loads this class instead of the built-in CheckpointEngineManager.
    checkpoint_manager_class: Optional[str] = None

    # Checkpoint Engine config for update weights from trainer to rollout
    checkpoint_engine: CheckpointEngineConfig = field(default_factory=CheckpointEngineConfig)

    profiler: Optional[ProfilerConfig] = None

    enable_chunked_prefill: bool = True

    enable_prefix_caching: bool = True

    # "reset" or "salt"; see rollout.yaml.
    external_kv_cache_invalidation: str = "reset"

    # Local prefix-cache salting and salt lifetime policy, decoupled from external_kv_cache_invalidation.
    prefix_cache_salt: PrefixCacheSaltConfig = field(default_factory=PrefixCacheSaltConfig)

    # Run-unique part of the cache salt when prefix-cache salting is active, filled in by RolloutReplica. Internal.
    prefix_cache_namespace: Optional[str] = None

    load_format: str = "dummy"

    layered_summon: bool = False

    layer_name_map: dict = field(default_factory=dict)

    sglang_engine_mode: str = "local"

    limit_images: Optional[int] = None

    skip_tokenizer_init: bool = True

    quantization: RolloutQuantizationConfig = field(default_factory=RolloutQuantizationConfig)

    enable_rollout_routing_replay: bool = False
    moe_load_balance_metrics_interval: int = 0

    enable_sleep_mode: bool = True

    mtp: MtpConfig = field(default_factory=MtpConfig)

    disaggregation: DisaggregationConfig = field(default_factory=DisaggregationConfig)

    kv_cache_pool: KVCachePoolConfig = field(default_factory=KVCachePoolConfig)

    router_config_path: Optional[str] = None

    def __post_init__(self):
        """Validate the rollout config"""
        validate_rollout_min_p(self)
        # Deprecation warning for mode field - only async mode is supported
        if self.mode == "sync":
            raise ValueError(
                "Rollout mode 'sync' has been removed. Please set "
                "`actor_rollout_ref.rollout.mode=async` or remove the mode setting entirely."
            )
        if self.mode != "async":
            warnings.warn(
                f"Unknown rollout mode '{self.mode}'. Only 'async' mode is supported. "
                "The 'mode' field is deprecated and will be removed in a future version.",
                DeprecationWarning,
                stacklevel=2,
            )

        if self.prompt_length <= 0:
            raise ValueError(f"rollout.prompt_length must be positive; got {self.prompt_length}.")

        if self.name != "trtllm" and self.expert_parallel_size > 1:
            assert self.expert_parallel_size == (self.tensor_model_parallel_size * self.data_parallel_size), (
                "expert_parallel_size must be equal to tensor_model_parallel_size * data_parallel_size"
            )

        if self.moe_tensor_parallel_size is not None and self.moe_tensor_parallel_size > 1:
            assert self.name == "trtllm", "moe_tensor_parallel_size is only supported for trtllm"

        if self.name == "trtllm":
            # If either expert_parallel_size or moe_tensor_parallel_size is at default 1,
            # convert to None so TensorRT-LLM treats it as unspecified.
            # When both unspecified: moe_ep_size=1, moe_tp_size=moe_world_size (no EP, all TP).
            # When only one set: the other is auto-derived from tensor_model_parallel_size.
            if self.expert_parallel_size is not None and self.expert_parallel_size == 1:
                self.expert_parallel_size = None
            if self.moe_tensor_parallel_size is not None and self.moe_tensor_parallel_size == 1:
                self.moe_tensor_parallel_size = None
            if self.expert_parallel_size is not None and self.moe_tensor_parallel_size is not None:
                assert self.moe_tensor_parallel_size * self.expert_parallel_size == self.tensor_model_parallel_size, (
                    "moe_tensor_parallel_size * expert_parallel_size must equal tensor_model_parallel_size "
                    f"(got {self.moe_tensor_parallel_size} * {self.expert_parallel_size} = "
                    f"{self.moe_tensor_parallel_size * self.expert_parallel_size}, "
                    f"tensor_model_parallel_size={self.tensor_model_parallel_size})"
                )

        if self.external_kv_cache_invalidation not in ("reset", "salt"):
            raise ValueError(
                f"rollout.external_kv_cache_invalidation must be 'reset' or 'salt', "
                f"got {self.external_kv_cache_invalidation!r}"
            )
        if self.prefix_cache_salt is None:
            object.__setattr__(self, "prefix_cache_salt", PrefixCacheSaltConfig())
        elif isinstance(self.prefix_cache_salt, Mapping) and not isinstance(
            self.prefix_cache_salt, PrefixCacheSaltConfig
        ):
            object.__setattr__(
                self,
                "prefix_cache_salt",
                PrefixCacheSaltConfig(**{k: v for k, v in self.prefix_cache_salt.items() if k != "_target_"}),
            )
        if self.prefix_cache_salt.carried_max_age > 0:
            if self.external_kv_cache_invalidation == "salt":
                raise ValueError(
                    "rollout.prefix_cache_salt.carried_max_age > 0 cannot be combined with "
                    "external_kv_cache_invalidation='salt' (carrying a salt across weight updates would "
                    "relax external KV cache invalidation)"
                )
            if self.name != "vllm":
                raise ValueError(
                    f"rollout.prefix_cache_salt.carried_max_age > 0 is only supported for rollout.name='vllm', "
                    f"got {self.name!r}"
                )
            if self.full_determinism:
                raise ValueError(
                    "rollout.prefix_cache_salt.carried_max_age > 0 is not supported with full_determinism=True "
                    "(deterministic runs reuse det-{priority} session IDs across batches)"
                )

        if self.pipeline_model_parallel_size > 1:
            if self.name == "vllm" or self.name == "sglang" or self.name == "trtllm":
                raise NotImplementedError(
                    f"Current rollout {self.name=} not implemented pipeline_model_parallel_size > 1 yet."
                )

        # Hydra passes this as dict/DictConfig; coerce to dataclass so
        # downstream .enabled etc. work. BaseConfig is frozen, hence object.__setattr__.
        if isinstance(self.disaggregation, dict):
            object.__setattr__(self, "disaggregation", DisaggregationConfig(**self.disaggregation))
        elif not isinstance(self.disaggregation, DisaggregationConfig):
            if not isinstance(self.disaggregation, DictConfig):
                raise TypeError(
                    f"rollout.disaggregation must be dict, DictConfig, or DisaggregationConfig; "
                    f"got {type(self.disaggregation).__name__}."
                )
            object.__setattr__(
                self,
                "disaggregation",
                DisaggregationConfig(**OmegaConf.to_container(self.disaggregation, resolve=True)),
            )

        if self.disaggregation.enabled and self.name not in ("sglang", "vllm"):
            raise ValueError(
                f"rollout.disaggregation.enabled=True requires rollout.name in ('sglang', 'vllm'); got {self.name!r}."
            )

        if isinstance(self.kv_cache_pool, dict):
            object.__setattr__(self, "kv_cache_pool", KVCachePoolConfig(**self.kv_cache_pool))
        elif not isinstance(self.kv_cache_pool, KVCachePoolConfig):
            if not isinstance(self.kv_cache_pool, DictConfig):
                raise TypeError(
                    f"rollout.kv_cache_pool must be dict, DictConfig, or KVCachePoolConfig; "
                    f"got {type(self.kv_cache_pool).__name__}."
                )
            object.__setattr__(
                self,
                "kv_cache_pool",
                KVCachePoolConfig(**OmegaConf.to_container(self.kv_cache_pool, resolve=True)),
            )

        if self.kv_cache_pool.enabled:
            if self.name != "vllm":
                raise ValueError(f"rollout.kv_cache_pool.enabled=True requires rollout.name='vllm'; got {self.name!r}.")
            if not self.enable_prefix_caching:
                raise ValueError("rollout.kv_cache_pool.enabled=True requires enable_prefix_caching=True.")
            if self.disaggregation.enabled and self.disaggregation.transfer_backend != "mooncake":
                raise ValueError(
                    "rollout.kv_cache_pool.enabled=True requires disaggregation.transfer_backend='mooncake'; "
                    f"got {self.disaggregation.transfer_backend!r}."
                )
            extra_save_decode_cache = (self.kv_cache_pool.extra_config or {}).get("save_decode_cache")
            if extra_save_decode_cache and not self.kv_cache_pool.kv_connector.save_decode_cache:
                raise ValueError(
                    "kv_cache_pool.extra_config cannot set save_decode_cache; "
                    "set kv_cache_pool.kv_connector.save_decode_cache"
                )
            # The pool builds kv_transfer_config itself and would silently overwrite a user payload.
            vllm_kwargs = (self.engine_kwargs or {}).get("vllm") or {}
            if _has_kv_transfer_payload(vllm_kwargs):
                raise ValueError("engine_kwargs.vllm.kv_transfer_config conflicts with kv_cache_pool.enabled=True")
            if _pool_prefix_caching_disabled(vllm_kwargs, self.disaggregation):
                raise ValueError(
                    "kv_cache_pool.enabled=True requires enable_prefix_caching=True. "
                    "engine_kwargs.vllm.enable_prefix_caching and PD prefill_engine_kwargs / "
                    "decode_engine_kwargs cannot set it to false."
                )

        if self.external_kv_cache_invalidation == "salt":
            # PD dispatch runs before the server's pause gate and salts prefill and decode apart.
            if self.disaggregation.enabled:
                raise ValueError("external_kv_cache_invalidation='salt' does not support PD disaggregation yet")
            # The pool's own connector is not in engine_kwargs.
            if self.name == "vllm" and not self.kv_cache_pool.enabled:
                _check_salted_kv_connectors(self.engine_kwargs)
        elif self.prefix_cache_salt.enable and self.disaggregation.enabled:
            raise ValueError("rollout.prefix_cache_salt.enable=True does not support PD disaggregation yet")

        if self.topk_log_probs < 0:
            raise ValueError("rollout.topk_log_probs must be non-negative.")
        if self.topk_log_probs:
            if self.name not in ("vllm", "sglang"):
                raise ValueError("rollout.topk_log_probs requires the vLLM or SGLang rollout.")
            # Note: logprobs_mode is forwarded to vLLM; SGLang uses sampling_logprobs_mode="support" / SGLANG_RETURN_ORIGINAL_LOGPROB.  # noqa: E501
            if not self.calculate_log_probs or self.logprobs_mode != "processed_logprobs":
                raise ValueError(
                    "rollout.topk_log_probs needs calculate_log_probs=True and logprobs_mode='processed_logprobs' "
                    "so the returned head uses the sampling distribution."
                )
            if self.name == "sglang":
                validate_sglang_score_centering_sampling(
                    self.top_k, self.top_p, self.min_p, temperature=self.temperature
                )
                if self.top_k > 0:
                    validate_sglang_sampling_mask_config(
                        mtp=self.mtp, engine_kwargs=self.engine_kwargs, disaggregation=self.disaggregation
                    )
            if self.topk_log_probs < self.top_k:
                warnings.warn(
                    f"rollout.topk_log_probs={self.topk_log_probs} is smaller than the sampling top_k={self.top_k}. "
                    "Increasing topk_log_probs can allow score centering to align the full sampling support. "
                    "Actual coverage determines whether the trainer-tail approximation is used.",
                    UserWarning,
                    stacklevel=2,
                )
            if self.name == "vllm":
                vllm_kwargs = self.engine_kwargs.setdefault("vllm", {})
                vllm_kwargs["max_logprobs"] = max(vllm_kwargs.get("max_logprobs", 0), self.topk_log_probs)
            elif self.top_k > 0:
                sglang_kwargs = self.engine_kwargs.get("sglang")
                if sglang_kwargs is None:
                    sglang_kwargs = {}
                    self.engine_kwargs["sglang"] = sglang_kwargs
                # SGLang's top-k cutoff can retain extra tokens with tied scores.
                # TODO: revisit once SGLang exposes a top-K + support_size contract.
                required_max_tokens = self.top_k + SGLANG_SAMPLING_MASK_TIE_HEADROOM
                configured_max_tokens = sglang_kwargs.get("sampling_mask_max_tokens")
                if (4096 if configured_max_tokens is None else configured_max_tokens) < required_max_tokens:
                    sglang_kwargs["sampling_mask_max_tokens"] = required_max_tokens
            elif self.disaggregation.enabled:
                sglang_kwargs = self.engine_kwargs.get("sglang")
                if sglang_kwargs is None:
                    sglang_kwargs = {}
                    self.engine_kwargs["sglang"] = sglang_kwargs
                configured_disagg_top_k = sglang_kwargs.get("disaggregation_max_top_logprobs_num")
                if (128 if configured_disagg_top_k is None else configured_disagg_top_k) < self.topk_log_probs:
                    sglang_kwargs["disaggregation_max_top_logprobs_num"] = self.topk_log_probs
