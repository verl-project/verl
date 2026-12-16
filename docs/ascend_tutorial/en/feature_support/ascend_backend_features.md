# Ascend Backend Features Guide

Last updated: 11/17/2026.

Dotted configuration snippets are Hydra overrides appended to the training command, not shell variable assignments. `+` adds a new key, and `++` adds or overwrites a key. `override_transformer_config` is passed through to the selected Megatron/MindSpeed backend, and its fields do not need to all appear in the verl dataclass or MindSpeed CLI parameters. The backend default values differ from the explicit settings in the example YAML: in the example, `use_fused_rotary_pos_emb=True` and `use_fused_swiglu=True` do not change the default value `False` of the `store_true` CLI; model-specific override values must be verified against the installed backend version.

Ascend fully supports the verl ecosystem development. This document introduces the adaptation work and backend feature support for verl on NPUs to provide a reference for developers.

---

## Inference Backend

Currently, verl supports two mainstream inference backends, vLLM and SGLang, both of which can run on the Ascend NPU.

### 1. vLLM

Ascend supports the vLLM inference backend through the vLLM Ascend plugin. This plugin is the recommended method for the vLLM community to support the Ascend backend. It follows [[RFC]](https://github.com/vllm-project/vllm/issues/11162) and provides a pluggable interface to decouple the Ascend NPU from vLLM.

#### Parameter Feature Support

| vLLM parameter | Corresponding verl general parameter | Description |
| --- | --- | --- |
| `model_path` | `actor_rollout_ref.model.path` | Path to the model weight file. |
| `gpu_memory_utilization` | `actor_rollout_ref.rollout.gpu_memory_utilization` | Controls the amount of GPU memory available in each stage. It is specified as a fraction between 0.0 and 1.0, where:<br>- 0.8 indicates 80% of the total GPU memory<br>- 1.0 indicates 100% of the total GPU memory (not recommended, no reserved buffer) |
| `enforce_eager`| `actor_rollout_ref.rollout.enforce_eager` | Disables graph mode. The default value in verl is False. |
| `enable_chunked_prefill`| `actor_rollout_ref.rollout.enable_chunked_prefill` | Chunked prefill allows splitting a large prefill into smaller chunks and batching them with decoding requests. |
| `free_cache_engine`| `actor_rollout_ref.rollout.free_cache_engine`  | Unloads the KVCache after the deployment generation phase. The default value is True. |
| `max_model_len` | `actor_rollout_ref.rollout.max_model_len` | The maximum sequence length that the model can process. It limits the maximum length of a single input sequence. |
| `tp_size`|  `actor_rollout_ref.rollout.tensor_model_parallel_size * data_parallel_size`| TP parallelism degree |
| `dp_size`| `actor_rollout_ref.rollout.data_parallel_size`| DP parallelism degree |
| `ep_size`| `actor_rollout_ref.rollout.expert_parallel_size`| EP parallelism degree |
| `node_rank`| `None, automatically calculated based on actual instances and device count` | Node rank in the instance |
| `load_format`|  `actor_rollout_ref.rollout.load_format` | The format of the model weights to load. |
| `disable_log_stats`|  `actor_rollout_ref.rollout.disable_log_stats`| Controls whether to record rollout statistics logs. |
| `nnodes`|  None, automatically calculated based on actual instances and device count | The number of nodes contained in each instance. |
| `trust_remote_code`| `actor_rollout_ref.model.trust_remote_code`| Whether to allow defining custom models on the Hub and writing them into your own modeling files. |
| `max_num_seqs` | `actor_rollout_ref.rollout.max_num_seqs` | The maximum number of running requests. |
| `max_num_batched_tokens`| `actor_rollout_ref.rollout.max_num_batched_tokens` | The maximum total number of tokens that can be processed in a single batch. |
| `skip_tokenizer_init`| `actor_rollout_ref.rollout.skip_tokenizer_init` | Skips initializing the tokenizer and passes input_ids to the inference request. |
| `enable_prefix_caching` | `actor_rollout_ref.rollout.enable_prefix_caching` | Enables automatic prefix caching. |
| `quantization`| `actor_rollout_ref.rollout.engine_kwargs.vllm.quantization`, not set by default| `Quantization method` |

### 2. SGLang

For the SGLang inference backend, Ascend NPU supports related features through continuous development and maintenance directly in the SGLang community.
Additionally, using SGLang in verl involves the following components:

| Component| Description|
| --- | --- |
| [sgl_kernel_npu](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/sgl_kernel_npu/README.md) | A collection of Ascend NPU SGL optimized inference kernels, including attention mechanisms, normalization, activation functions, LoRA adapters, and so on. |
| [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md) |  The Ascend implementation of DeepEP, providing highly optimized expert parallelism (EP) communication kernels for MoE models |

#### Parameter Feature Support

In verl, you manage the inference backend parameters through the rollout config, including general parameters and custom parameters passed through `engine_kwargs`.
The following list shows the SGLang feature parameters commonly set in verl. For more information about the parameters, refer to [SGLang community NPU feature support](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu_support_features).

| SGLang parameter | Corresponding verl general parameter | Description |
| --- | --- | --- |
| model_path | actor_rollout_ref.model.path | The path to the model weight file |
| mem_fraction_static | actor_rollout_ref.rollout.gpu_memory_utilization | The proportion of memory used for static allocation (the model weight and key-value cache memory pool) |
| disable_cuda_graph | actor_rollout_ref.rollout.enforce_eager | Disables graph mode. The default value in verl is False. |
| enable_memory_saver | None. The default value in verl is True. | Allows using release_memory_occupation and resume_memory_occupation to save memory. |
| base_gpu_id | None. Automatically calculated based on the actual instances and number of devices. | The initial ID used for allocating compute device resources on each instance. |
| gpu_id_step | None. The default value is 1. | The difference between the IDs of the consecutive compute devices used. |
| tp_size | actor_rollout_ref.rollout.tensor_model_parallel_size * data_parallel_size | The TP parallelism degree. |
| dp_size | actor_rollout_ref.rollout.data_parallel_size | The DP parallelism degree. |
| ep_size | actor_rollout_ref.rollout.expert_parallel_size | The EP parallelism degree. |
| node_rank | None. Automatically calculated based on the actual instances and number of devices. | The node rank in the instance. |
| load_format | actor_rollout_ref.rollout.load_format | The format of the model weights to load. |
| dist_init_addr | None. Automatically calculated. | The host address used to initialize the distributed backend. |
| nnodes | None. Automatically calculated based on the actual instances and number of devices. | The number of nodes contained in each instance. |
| trust_remote_code | actor_rollout_ref.model.trust_remote_code | Whether to allow defining a custom model on the Hub and writing it into your own modeling file. |
| max_running_requests | actor_rollout_ref.rollout.max_num_seqs | The maximum number of running requests. |
| log_level | None. The default value is error. | The log level of the logger. |
| skip_tokenizer_init | actor_rollout_ref.rollout.skip_tokenizer_init | Skips initializing the tokenizer and passes input_ids to the inference request. |
| skip_server_warmup | None. The default value is True. | Skips warmup. |
| quantization | actor_rollout_ref.rollout.engine_kwargs.sglang.quantization. Not set by default. | The quantization method. |
| attention_backend | actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend | The attention kernel. For NPUs, this should be set to ascend. |

---

## Training backend

### 1. FSDP

Ascend NPU provides FSDP support capabilities through torch_npu. For the current PyTorch API support level, refer to the [Release Notes](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/nativeapi/docs/en/api/native_api/pytorch_2-12-0/torch-distributed-fsdp.md).

#### FSDP1

##### Parameter Feature Support

| verl parameter | Description |
| --- | --- |
| `actor_rollout_ref.actor.fsdp_config.param_offload` |Whether to offload model weights to the CPU. The default value is False.|
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` |Whether to offload optimizer states to the CPU. The default value is False.|
| `actor_rollout_ref.actor.fsdp_config.reshard_after_forward` |Controls the parameter behavior after forward computation to balance memory and communication. The default value is True: reshard parameters after the forward pass and re-allgather during the backward pass.|
| `actor_rollout_ref.actor.fsdp_config.fsdp_size` | The number of NPUs in each FSDP shard group. The default value -1 indicates automatic configuration.|
| `actor_rollout_ref.actor.fsdp_config.forward_prefetch`  |Prefetches the all-gather for the next forward pass before the current forward computation completes. This is only used for FSDP1. The default value is False.|
| `actor_rollout_ref.actor.fsdp_config.use_orig_params` | Whether FSDP uses the original parameters of the module for initialization. This is only used for FSDP1. The default value is False.|
| `actor_rollout_ref.actor.ulysses_sequence_parallel_size`|The Ulysses sequence parallelism size.|
| `actor_rollout_ref.actor.entropy_from_logits_with_chunking`|Calculates entropy using chunking to reduce peak device memory. The default value is False.|
| `actor_rollout_ref.actor.entropy_from_logits_chunk_size` | The chunk size when calculating entropy using chunking. The default value is 2048. When both FSDP entropy checkpointing and chunking are enabled, the checkpoint call uses a fixed default value of 2048. |
| `actor_rollout_ref.actor.fsdp_config.entropy_checkpointing`|Enables recomputation for entropy calculation during training to reduce peak device memory. The default value is False.|
| `actor_rollout_ref.actor.fsdp_config.forward_only` |Whether to perform forward computation only. The default value is False.|

#### FSDP2

##### Parameter Feature Support

| verl Parameter | Description|
| --- | --- |
| `actor_rollout_ref.actor.fsdp_config.param_offload` |Whether to offload model weights to CPU. The default value is False|
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` |Whether to offload optimizer states to CPU. The default value is False|
| `actor_rollout_ref.actor.fsdp_config.reshard_after_forward` |Controls the parameter behavior after forward computation, balancing memory and communication. The default value is True: reshard parameters after forward, and all-gather again during backward|
| `actor_rollout_ref.actor.fsdp_config.fsdp_size` | The number of NPUs in each FSDP shard group. The default value -1 indicates automatic.|
| `actor_rollout_ref.actor.ulysses_sequence_parallel_size`|The Ulysses sequence parallelism size|
| `actor_rollout_ref.actor.entropy_from_logits_with_chunking`|Reduces device memory peak by computing entropy in chunks. The default value is False|
| `actor_rollout_ref.actor.entropy_from_logits_chunk_size` | The chunk size when computing entropy in chunks. The default value is 2048. When both FSDP entropy checkpointing and chunking are enabled, the checkpoint call uses a fixed default value of 2048 |
| `actor_rollout_ref.actor.fsdp_config.entropy_checkpointing`|Enables recomputation for entropy calculation during training to reduce device memory peak. The default value is False|
| `actor_rollout_ref.actor.fsdp_config.forward_only` |Whether to perform forward computation only. The default value is False|

### 2. Megatron

Megatron is a training framework repository introduced by NVIDIA that focuses on model parallelism. If a repository (for example, verl) uses Megatron as its training backend and you want to run it on an NPU, additionally install MindSpeed. This provides underlying support. The following describes how MindSpeed seamlessly replaces key components in Megatron to adapt it to the NPU.

The underlying replacement mechanism of MindSpeed uses the Monkey Patch technique.

* MindSpeed Monkey Patch framework

In verl, `from mindspeed.megatron_adaptor import repatch` triggers the patch. The call stack is as follows:

~~~text
from mindspeed.megatron_adaptor import repatch
├── Execute the megatron_adaptor.py module import
├── Import the features_manager module
├── Execute mindspeed/features_manager/__init__.py  
├── The @AutoExecuteFunction decorator is triggered
├── patch_features() is automatically executed
└── Perform the `apply_features_pre_patches` and `apply_features_patches` operations
~~~

The `Patch` class is the core of the entire patch system and implements dynamic replacement of functions and classes.

The following snippet is a simplified interface illustration that omits the implementation and is not a complete patch that you can directly apply. For the complete implementation, see the installed MegatronAdaptor `patch_manager.py` and MindSpeed `patch_utils.py`.

~~~python
class Patch:
    ...
~~~

The `parse_path` method implements dynamic module import and creation.

~~~python
def parse_path(module_path, function_name, create_dummy):
    ...
~~~

The patch system supports stacking multiple layers of decorators.

~~~python
def apply_patch(self):  
    final_patch_func = self.orig_func  
    if self.patch_func is not None:  
        final_patch_func = self.patch_func  

    # Apply all decorators  
    for wrapper in self.wrappers:  
        final_patch_func = wrapper(final_patch_func)
    return final_patch_func
~~~

* MindSpeedPatchesManager class

`MindSpeedPatchesManager` manages all patches as a global singleton.

~~~python
class MindSpeedPatchesManager:  
    patches_info: Dict[str, Patch] = {}
    ...
~~~

* Feature integration mode

Each feature integrates into the patch system by inheriting the `MindSpeedFeature` base class.

~~~python
class MindSpeedFeature:
    """Base class for mindspeed features."""

    def __init__(self, feature_name: str, optimization_level: int = 2):
        self.feature_name = feature_name.lower().strip().replace('-', '_')
        self.optimization_level = optimization_level
        self.default_patches = self.optimization_level == 0

    def is_need_apply(self, args):
        """Check the feature is need to apply."""
        return (self.optimization_level <= args.optimization_level and getattr(args, self.feature_name, None)) \
            or self.default_patches

    def register_args(self, parser: ArgumentParser):
        """Register cli arguments to enable the feature."""
        pass

    def pre_validate_args(self, args: Namespace):
        """Validate the arguments of mindspeed before megatron args validation
        and store some arguments of the mindspeed temporarily,
        in case that megatron validate fails.
        for example:
            ```python
            origin_context_parallel_size = args.context_parallel_size
            args.context_parallel_size = 1
            ```
        """
        pass

    def validate_args(self, args: Namespace):
        """Restore the arguments of the mindspeed.

        for example:
        ```python
        args.context_parallel_size = origin_context_parallel_size
        ```
        """
        pass

    def post_validate_args(self, args: Namespace):
        """validate mindspeed arguments after megatron arguments validation."""
        pass

    def pre_register_patches(self, patch_manager: MindSpeedPatchesManager, args: Namespace):
        """Register all patch functions before import megatron"""
        pass

    def register_patches(self, patch_manager: MindSpeedPatchesManager, args: Namespace):
        """Register all patch functions the feature is related."""
        pass

    def incompatible_check(self, global_args, check_args):
        """Register all incompatible functions the feature is related."""
        if getattr(global_args, self.feature_name, None) and getattr(global_args, check_args, None):
            raise AssertionError('{} and {} are incompatible.'.format(self.feature_name, check_args))

    def dependency_check(self, global_args, check_args):
        """Register all dependency functions the feature is related."""
        if getattr(global_args, self.feature_name, None) and not getattr(global_args, check_args, None):
            raise AssertionError('{} requires {}.'.format(self.feature_name, check_args))

    @staticmethod
    def add_parser_argument_choices_value(parser, argument_name, new_choice):
        """Add a new choice value to the existing choices of a parser argument."""
        for action in parser._actions:
            exist_arg = isinstance(action, argparse.Action) and argument_name in action.option_strings
            if exist_arg and action.choices is not None and new_choice not in action.choices:
                action.choices.append(new_choice)
~~~

#### Parameter Feature Support

| verl parameter | Description |
| --- | --- |
| `actor_rollout_ref.actor.megatron.optimizer_offload` | Whether to offload the model optimizer to the CPU. The default value is False. |
| `actor_rollout_ref.actor.megatron.use_mbridge` | The engine uses Megatron-Bridge to construct the model and convert HuggingFace weights. Ascend adaptation is provided by MindSpeed and MindSpeed-Bridge. You can enable this parameter together with `use_dist_checkpointing`. |
| `actor_rollout_ref.actor.megatron.param_offload` | Whether to offload model weights to the CPU. The default value is False. |
| `actor_rollout_ref.actor.megatron.tensor_model_parallel_size` | Tensor parallelism size. The default value is 1. |
| `actor_rollout_ref.actor.megatron.pipeline_model_parallel_size`  | Pipeline parallelism size. The default value is 1. |
| `actor_rollout_ref.actor.megatron.expert_model_parallel_size` | Expert parallelism size. The default value is 1. |
| `actor_rollout_ref.actor.megatron.expert_tensor_parallel_size`| TP extended EP size. The default value is null. |
| `actor_rollout_ref.actor.megatron.context_parallel_size`| Sequence parallelism size. The default value is 1. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs`| After tensors are sent to the next pipeline stage, the output data is released to reduce the peak device memory. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm` | Whether to use persistent LayerNorm. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm` | Whether to use Group GEMM. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype` | Data type used for routing and weighted average of expert outputs. Using fp32 or fp64 can improve stability, especially when there are many experts. The base default value in Megatron is None, and you can explicitly set it to fp32 as needed. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_loss_in_pipeline_split` | If set to True, the loss layer is treated as a standard Transformer layer in the partition and placement strategy of pipeline parallelism. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_embedding_in_pipeline_split` | If set to True, the input embedding layer is treated as a standard Transformer layer in the partition and placement strategy of pipeline parallelism. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity` | Granularity for recomputing activations. Options are 'full', 'selective', and 'none'. 'full' means recomputing the entire transformer layer. 'selective' means recomputing only the core attention part of the transformer layer. The default value is 'none'. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method` | This parameter takes effect only when `recompute_granularity` is set to 'full'. Options are 'uniform' and 'block'. The default value is None. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers` | You must set `recompute_granularity=full`. In `uniform` mode, this value is the number of Transformer layers in each recomputation unit, and it must divide the number of layers managed by this process. For example, `recompute_num_layers=4` means recomputing 4 layers per group. Select an appropriate group size for peak device memory through testing. The default value is `None`. |
| `actor_rollout_ref.actor.megatron.use_dist_checkpointing` | When set to True, the `model` slot uses Megatron `dist_checkpointing` sharding (`model/dist_ckpt/`). This parameter is independent of `use_mbridge`: both can be True at the same time to save/load shards and export HuggingFace models. The default value is False. |
| `actor_rollout_ref.actor.megatron.dist_checkpointing_path` | Distributed weights path. The default value is null. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn` | Whether to use Flash Attention. The default value is true. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb` | Whether to use fused rotary position embedding. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu` | Whether to use fused SwiGLU. The default value is False. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_first_pipeline_stage` | Number of layers in the first pipeline stage. The default value is none. |
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_last_pipeline_stage` | Number of layers in the last pipeline stage. The default value is none. |

### 3. VeOmni

VeOmni is a unified reinforcement learning training backend, designed for efficient training of large-scale models. It is built on FSDP and provides comprehensive parallel strategies and optimization features. It is particularly suitable for MoE models and large-scale distributed training scenarios.

#### Parameter Feature Support

| verl parameter | Description|
| --- | --- |
| `actor_rollout_ref.actor.veomni.param_offload` | Whether to offload model weights to CPU. The default value is False.|
| `actor_rollout_ref.actor.veomni.optimizer_offload` | Whether to offload optimizer states to CPU. The default value is False.|
| `actor_rollout_ref.actor.veomni.fsdp_size` | Number of NPUs in each FSDP shard group. The default value -1 indicates automatic configuration.|
| `actor_rollout_ref.actor.veomni.ulysses_parallel_size` | Ulysses sequence parallelism size. The default value is 1.|
| `actor_rollout_ref.actor.veomni.expert_parallel_size` | Expert parallelism size. The default value is 1.|
| `actor_rollout_ref.actor.veomni.mixed_precision` | Whether to enable mixed precision training. The YAML default value is true, and the dataclass fallback value is False.|
| `actor_rollout_ref.actor.veomni.enable_full_shard` | Whether to enable full sharding (ZeRO-3). The YAML default value is true, and the dataclass fallback value is False.|
| `actor_rollout_ref.actor.veomni.forward_prefetch` | Whether to prefetch the all-gather for the next forward pass before the current forward computation completes. The YAML default value is true, and the dataclass fallback value is False.|
| `actor_rollout_ref.actor.veomni.attn_implementation` | Attention implementation. Supports eager, sdpa, flash_attention_2, flash_attention_3, veomni_flash_attention_2_with_sp, veomni_flash_attention_3_with_sp, native-sparse, and so on.|
| `actor_rollout_ref.actor.veomni.moe_implementation` | MoE implementation. Supports eager or fused. The default value is fused.|
| `actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation` | Cross-entropy loss implementation. The default value is eager.|
| `actor_rollout_ref.actor.veomni.rms_norm_implementation` | RMSNorm implementation. The default value is eager.|
| `actor_rollout_ref.actor.veomni.swiglu_mlp_implementation` | SwiGLU MLP implementation. The default value is eager.|
| `actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation` | Rotary position embedding implementation. The default value is eager.|
| `actor_rollout_ref.actor.veomni.load_balancing_loss_implementation` | MoE load balancing loss implementation. The default value is eager.|
| `actor_rollout_ref.actor.veomni.use_torch_compile` | Whether to use torch compile. The YAML default value is false, and the dataclass fallback value is True.|
| `actor_rollout_ref.actor.veomni.forward_only` | Whether to perform forward computation only. The default value is false.|
| `actor_rollout_ref.actor.veomni.enable_fsdp_offload` | Whether to enable FSDP CPU offloading. The default value is false.|
| `actor_rollout_ref.actor.veomni.enable_reentrant` | Whether to use reentrant gradient checkpointing. The default value is false.|
| `actor_rollout_ref.actor.veomni.ckpt_manager` | Checkpoint manager. The default value is dcp.|
| `actor_rollout_ref.actor.veomni.init_device` | Model weight initialization device. Supports cpu, cuda, meta, and npu. The default value is meta.|
| `actor_rollout_ref.actor.veomni.enable_async_activation_offload` | Whether to enable async activation offloading based on a separate stream. The default value is false. The VeOmni backend supports only this mode. Setting `actor_rollout_ref.model.enable_activation_offload` directly raises an error.|
| `actor_rollout_ref.actor.veomni.activation_offload_modules` | Module name matching pattern for async activation offloading. The default value is [] (automatically discovered from the model's `_no_split_modules`).|
| `actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb` | Upper limit (GB) of free pinned host buffer retained between steps for async activation offloading. The default value is 4.0.|
| `actor_rollout_ref.rollout.moe_load_balance_metrics_interval` | MoE expert load metrics reporting interval on the rollout side. The default value is 0 (disabled). You must also enable `actor_rollout_ref.rollout.enable_rollout_routing_replay` to record routing decisions.|

#### Router Replay support

You configure the VeOmni MoE Router Replay using `actor_rollout_ref.actor.veomni.router_replay`. When you enable R2 or R3, the validator requires `actor_rollout_ref.actor.use_remove_padding=True`. This value inherits `actor_rollout_ref.model.use_remove_padding` by default. If you explicitly override the actor configuration, you must also set it to `True`. When you enable replay, explicitly setting it to `False` triggers a `RuntimeError` during actor configuration initialization.

| Parameter | Description |
| --- | --- |
| `mode` | Router replay mode. Supports disabled, R2 (records and replays routing decisions), and R3 (records and replays on the rollout side).|
| `record_file` | The file path for recording routing decisions. Required in R2/R3 mode.|
| `replay_file` | The file path for loading routing decisions for replay. Required in replay mode.|

#### Usage examples

The VeOmni backend is particularly suitable for GRPO training of large-scale MoE models. The typical configuration is as follows:

```text
# Set the VeOmni training backend
model_engine=veomni

# Configure the parallel strategy
actor_rollout_ref.actor.veomni.fsdp_size=16
actor_rollout_ref.actor.veomni.ulysses_parallel_size=1
actor_rollout_ref.actor.veomni.expert_parallel_size=1

# Configure memory optimization
actor_rollout_ref.actor.veomni.param_offload=True
actor_rollout_ref.actor.veomni.optimizer_offload=True

# Configure the operator implementation
actor_rollout_ref.actor.veomni.attn_implementation=veomni_flash_attention_2_with_sp
actor_rollout_ref.actor.veomni.moe_implementation=fused
```

#### Key Features

- **Efficient parallelism strategies**: Supports flexible combinations of data parallelism, Ulysses sequence parallelism, and expert parallelism
- **Memory optimization**: Supports parameter offloading, optimizer offloading, and activation offloading to effectively reduce device memory usage
- **MoE optimization**: Provides a fused MoE implementation and Router Replay functionality to improve MoE model training efficiency
- **Operator optimization**: Supports multiple attention and MLP operator implementations, allowing you to select the optimal implementation based on the hardware
- **Flexible deployment**: Supports NVIDIA GPUs and Huawei Ascend NPUs, providing good cross-platform compatibility

---

## Checkpoint Engine backend

The Checkpoint Engine is a unified abstraction layer in verl for synchronizing weights between the training side and the inference side. It is mainly used in off-policy scenarios such as the separate async (training/inference separation) of the v1 trainer. This scenario requires configuring a backend other than `naive`. Currently, the Ascend NPU supports two backends: `nccl` (automatically recognized as HCCL) and `mooncake`.

### 1. HCCL

When you configure `actor_rollout_ref.rollout.checkpoint_engine.backend=nccl` on an Ascend NPU, verl automatically recognizes and uses the HCCL backend to synchronize weights. You do not need to modify the configuration. This backend is based on HCCL collective communication. The training side broadcasts weights to each rollout worker.

#### Parameter Feature Support

| verl parameter | Description|
| --- | --- |
| `actor_rollout_ref.rollout.checkpoint_engine.backend` |Checkpoint Engine backend. When set to `nccl` on the NPU, it is automatically recognized as the HCCL backend.|
| `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes` |Bucket size for a single weight transfer (MB). The default value is 2048. HCCL uses double buffering for sending and receiving, and the NPU device memory overhead is twice the bucket size. This value must be greater than the memory usage of the largest weight tensor in the model. If insufficient, increase it (for example, to 4096).|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.group_name` |HCCL process group name. The default value is default.|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group` |Whether to rebuild the HCCL process group on each weight update. The default value is False.|

### 2. Mooncake

Ascend NPUs also support configuring `actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake` to synchronize weights through the Mooncake Transfer Engine using P2P. On the NPU, you must specify the device as npu using engine_kwargs. In this case, the Transfer Engine uses the `ascend_direct` transport protocol.

Note: Mooncake Transfer Engine does not provide a precompiled Ascend package, so you must compile and install it from source. For details, refer to [transfer-engine: ascend direct](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md).

#### Parameter Feature Support

| verl Parameter | Description |
| --- | --- |
| `actor_rollout_ref.rollout.checkpoint_engine.backend` | Checkpoint Engine backend, set to `mooncake` |
| `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes` | Bucket size for a single weight transfer (MB), default value is 2048 |
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device` | Checkpoint Engine running device, set to `npu` on NPU |
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device_name` | Mooncake device name filter, default value is empty |

### Usage Examples

In the v1 trainer separate async scenario, the typical NPU configuration is as follows:

```text
# Set v1 trainer separate async mode
trainer.v1.trainer_mode=separate_async

# Method 1: nccl backend (automatically recognized as HCCL on NPU)
actor_rollout_ref.rollout.checkpoint_engine.backend=nccl

# Method 2: mooncake backend (specify device as npu on NPU)
actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake
+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device=npu
```

## Qwen4 MoE with VeOmni and vLLM on A3

For a Qwen4 MoE checkpoint, set `+actor_rollout_ref.model.override_config.head_dtype=float32`
and `actor_rollout_ref.model.use_fused_kernels=False` to materialize FP32
logits in a VeOmni version with native `qwen4_moe` support. Fused log-probability
kernels can return log probabilities directly without materializing logits. R3 also needs `actor_rollout_ref.rollout.enable_rollout_routing_replay=True`.
A completed rollout with tokens must supply expert IDs for replay.

An untagged vLLM build reporting `0.1.dev` must expose both the routed-expert
option and the auxiliary-output connector. For hybrid EP4 on Ascend, a
parameter-aware worker can use level 2 sleep when the naive checkpoint
backend reloads the complete dummy-initialized base model on every update.
For this path, set `+actor_rollout_ref.rollout.allow_full_weight_sleep=True`
only after verifying full synchronization on every wake-up. The default
keeps level 1 for older Ascend builds, including FSDP-Turbo runs with the
same EP size. Adapter-only, speculative and sparse updates retain level 1.
