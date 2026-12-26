# 昇腾后端特性指南

Last updated: 11/17/2026.

带点号的配置片段是追加到训练命令的 Hydra 覆盖项，不是 shell 变量赋值。`+` 添加新键，`++` 添加或覆盖键。`override_transformer_config` 透传给所选 Megatron/MindSpeed 后端，其字段无需全部出现在 verl dataclass 或 MindSpeed CLI 参数中。后端默认值与示例 YAML 显式设置不同：示例中 `use_fused_rotary_pos_emb=True`、`use_fused_swiglu=True` 不会改变 `store_true` CLI 的默认值 `False`；模型专用覆盖值需核对已安装后端版本。

昇腾全面支持verl生态建设，本文将介绍NPU上对于verl的适配工作及后端特性支持供开发者进行参考。

---

## 推理后端

当前verl支持vLLM/SGLang这两种主流推理后端，均可在昇腾NPU上运行。

### 1. vLLM

昇腾通过vLLM Ascend插件来支持vLLM推理后端，该插件是vLLM社区支持Ascend后端的推荐方法。它遵循[[RFC]](https://github.com/vllm-project/vllm/issues/11162)，提供了一个可插拔接口，将 Ascend NPU与vLLM解耦。

#### 参数特性支持

| vLLM参数| verl对应通用参数 | 简介 |
| --- | --- | --- |
| `model_path` | `actor_rollout_ref.model.path` |模型权重文件的路径|
| `gpu_memory_utilization` | `actor_rollout_ref.rollout.gpu_memory_utilization` |用于控制每个阶段可使用的 GPU 内存量。它被指定为一个介于 0.0 和 1.0 之间的分数，其中：<br>- 0.8 表示 GPU 总内存的 80%<br>- 1.0 表示 GPU 总内存的 100%（不推荐，没有预留缓冲）|
| `enforce_eager`| `actor_rollout_ref.rollout.enforce_eager` |禁用图模式，verl默认为False|
| `enable_chunked_prefill`| `actor_rollout_ref.rollout.enable_chunked_prefill` | 分块预填充允许将大预填充分成更小的块，并将它们与解码请求一起批处理。|
| `free_cache_engine`| `actor_rollout_ref.rollout.free_cache_engine`  |在部署生成阶段之后卸载KVCache，默认值为True。|
| `max_model_len` | `actor_rollout_ref.rollout.max_model_len` | 模型能够处理的最大序列长度。它限制了单个输入序列的最大长度 |
| `tp_size`|  `actor_rollout_ref.rollout.tensor_model_parallel_size * data_parallel_size`|TP并行度|
| `dp_size`| `actor_rollout_ref.rollout.data_parallel_size`|DP并行度|
| `ep_size`| `actor_rollout_ref.rollout.expert_parallel_size`|EP并行度|
| `node_rank`| `无，根据实际实例和卡数自动计算` |实例中的节点排序|
| `load_format`|  `actor_rollout_ref.rollout.load_format` |要加载的模型权重格式|
| `disable_log_stats`|  `actor_rollout_ref.rollout.disable_log_stats`|控制是否记录rollout统计日志 |
| `nnodes`|  无，根据实际实例和卡数自动计算 | 每个实例包含的节点数量 |
| `trust_remote_code`| `actor_rollout_ref.model.trust_remote_code`|是否允许在Hub上定义自定义模型，并将其写入自己的建模文件中|
| `max_num_seqs` | `actor_rollout_ref.rollout.max_num_seqs` |正在运行的请求的最大数量|
| `max_num_batched_tokens`| `actor_rollout_ref.rollout.max_num_batched_tokens` |在一次批处理（batch）中可以处理的最大总Token数|
| `skip_tokenizer_init`| `actor_rollout_ref.rollout.skip_tokenizer_init` |跳过初始化分词器并将input_ids传递到推理请求中|
| `enable_prefix_caching` | `actor_rollout_ref.rollout.enable_prefix_caching` |用于启用自动前缀缓存 |
| `quantization`| `actor_rollout_ref.rollout.engine_kwargs.vllm.quantization`，默认不设置|`量化方法`|

### 2. SGLang

对于SGLang推理后端，昇腾通过直接向SGLang社区进行持续建设与维护来支持相关功能。
此外在verl中使用SGLang还涉及以下组件：

| 组件| 描述|
| --- | --- |
| [sgl_kernel_npu](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/sgl_kernel_npu/README.md) | Ascend NPU SGL优化推理内核集合，包括注意力机制、归一化、激活函数、LoRA适配器等。 |
| [deepep](https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md) |  DeepEP的Ascend实现，为MoE模型提供高度优化的专家并行 (EP) 通信内核 |

#### 参数特性支持

verl中通过rollout config管理推理后端参数使能，包含通用参数和engine_kwargs自定义传参。
以下列举在verl中常见设置的SGLang特性参数，更多参数介绍请参考 [SGLang社区NPU特性支持](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/ascend_npu_support_features)

| SGLang参数| verl对应通用参数 | 简介|
| --- | --- | --- |
| model_path | actor_rollout_ref.model.path|模型权重文件的路径|
| mem_fraction_static| actor_rollout_ref.rollout.gpu_memory_utilization |用于静态分配（模型权重和键值缓存内存池）的内存比例|
| disable_cuda_graph| actor_rollout_ref.rollout.enforce_eager|禁用图模式，verl默认为False|
| enable_memory_saver| 无，verl中默认设置为True | 允许使用 release_memory_occupation 和 resume_memory_occupation 来节省内存 |
| base_gpu_id| 无，根据实际实例和卡数自动计算  |用于分配每个实例上计算卡资源时的初始ID |
| gpu_id_step| 无，默认设置为1| 使用的连续计算卡ID 之间的差值 |
| tp_size|  actor_rollout_ref.rollout.tensor_model_parallel_size * data_parallel_size|TP并行度|
| dp_size| actor_rollout_ref.rollout.data_parallel_size|DP并行度|
| ep_size| actor_rollout_ref.rollout.expert_parallel_size|EP并行度|
| node_rank| 无，根据实际实例和卡数自动计算 |实例中的节点排序|
| load_format|  actor_rollout_ref.rollout.load_format|要加载的模型权重格式|
| dist_init_addr|  无，自动计算|用于初始化分布式后端的主机地址|
| nnodes| 无，根据实际实例和卡数自动计算|每个实例包含的节点数量|
| trust_remote_code| actor_rollout_ref.model.trust_remote_code|是否允许在Hub上定义自定义模型，并将其写入自己的建模文件中|
| max_running_requests| actor_rollout_ref.rollout.max_num_seqs |正在运行的请求的最大数量|
| log_level| 无，默认设置为error |日志记录器的日志级别|
| skip_tokenizer_init| actor_rollout_ref.rollout.skip_tokenizer_init |跳过初始化分词器并将input_ids传递到推理请求中|
| skip_server_warmup| 无，默认设置为True |跳过预热|
| quantization| actor_rollout_ref.rollout.engine_kwargs.sglang.quantization，默认不设置|量化方法|
| attention_backend|actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend|attention内核，NPU应该设置为ascend|

---

## 训练后端

### 1. FSDP

昇腾通过torch_npu提供FSDP相关支持能力，当前PyTorch API支持度参照[版本说明](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/nativeapi/docs/zh/api/native_api/pytorch_2-12-0/torch-distributed-fsdp.md)。

#### FSDP1

##### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.actor.fsdp_config.param_offload` |是否卸载模型权重到CPU，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` |是否卸载优化器状态到CPU，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.reshard_after_forward` |控制前向计算后的参数行为，平衡内存与通信。默认值为True：前向后重新分片参数，反向时重新全收集|
| `actor_rollout_ref.actor.fsdp_config.fsdp_size` | 每个FSDP分片组中的NPU数量；默认值-1表示自动。|
| `actor_rollout_ref.actor.fsdp_config.forward_prefetch`  |在前向计算完成前预取下一次前向传播的all-gather，仅用于FSDP1，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.use_orig_params` | FSDP是否会使用module的原始参数来初始化，仅用于FSDP1，默认值为False|
| `actor_rollout_ref.actor.ulysses_sequence_parallel_size`|Ulysses序列并行大小|
| `actor_rollout_ref.actor.entropy_from_logits_with_chunking`|通过分块计算熵以减少显存峰值，默认值为False|
| `actor_rollout_ref.actor.entropy_from_logits_chunk_size` | 分块计算熵时的块大小，默认为 2048。同时启用 FSDP 熵检查点和分块时，检查点调用使用固定的默认值 2048 |
| `actor_rollout_ref.actor.fsdp_config.entropy_checkpointing`|在训练时对熵计算启用重计算，降低显存峰值，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.forward_only` |是否只进行前向计算，默认值为False|

#### FSDP2

##### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.actor.fsdp_config.param_offload` |是否卸载模型权重到CPU，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.optimizer_offload` |是否卸载优化器状态到CPU，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.reshard_after_forward` |控制前向计算后的参数行为，平衡内存与通信。默认值为True：前向后重新分片参数，反向时重新全收集|
| `actor_rollout_ref.actor.fsdp_config.fsdp_size` | 每个FSDP分片组中的NPU数量；默认值-1表示自动。|
| `actor_rollout_ref.actor.ulysses_sequence_parallel_size`|Ulysses序列并行大小|
| `actor_rollout_ref.actor.entropy_from_logits_with_chunking`|通过分块计算熵以减少显存峰值，默认值为False|
| `actor_rollout_ref.actor.entropy_from_logits_chunk_size` | 分块计算熵时的块大小，默认为 2048。同时启用 FSDP 熵检查点和分块时，检查点调用使用固定的默认值 2048 |
| `actor_rollout_ref.actor.fsdp_config.entropy_checkpointing`|在训练时对熵计算启用重计算,降低显存峰值，默认值为False|
| `actor_rollout_ref.actor.fsdp_config.forward_only` |是否只进行前向计算，默认值为False|

### 2. Megatron

Megatron是NVIDIA推出的一个专注于模型并行的训练框架仓库。如果一个仓库（例如verl）的训练后端使用了Megatron，同时又希望在NPU上运行该仓库，那么就需要额外安装MindSpeed来提供底层支持。下文将介绍MindSpeed是如何实现无感替换Megatron中的关键组件，从而使其能够适配NPU的。

MindSpeed底层的替换原理采用了Monkey Patch技术。

* MindSpeed Monkey Patch框架

在verl里面通过`from mindspeed.megatron_adaptor import repatch`触发patch，调用栈如下：

~~~text
from mindspeed.megatron_adaptor import repatch
├── 执行 megatron_adaptor.py 模块导入
├── 导入 features_manager 模块
├── 执行 mindspeed/features_manager/__init__.py  
├── @AutoExecuteFunction 装饰器触发
├── patch_features() 自动执行
└── 进行`apply_features_pre_patches`和`apply_features_patches`操作
~~~

`Patch`类是整个patch系统的核心，实现了函数/类的动态替换。

以下片段为简化的接口示意，省略了实现，不是可以直接应用的完整补丁。完整实现请参见安装的 MegatronAdaptor `patch_manager.py` 和 MindSpeed `patch_utils.py`。

~~~python
class Patch:
    ...
~~~

`parse_path`方法实现了动态模块导入和创建。

~~~python
def parse_path(module_path, function_name, create_dummy):
    ...
~~~

patch系统支持多层装饰器叠加。

~~~python
def apply_patch(self):  
    final_patch_func = self.orig_func  
    if self.patch_func is not None:  
        final_patch_func = self.patch_func  

    # 应用所有装饰器  
    for wrapper in self.wrappers:  
        final_patch_func = wrapper(final_patch_func)
    return final_patch_func
~~~

* MindSpeedPatchesManager类

`MindSpeedPatchesManager`作为全局单例管理所有patch。

~~~python
class MindSpeedPatchesManager:  
    patches_info: Dict[str, Patch] = {}
    ...
~~~

* Feature集成模式

各个Feature通过继承`MindSpeedFeature`基类集成patch系统。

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

#### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.actor.megatron.optimizer_offload` |是否卸载模型优化器到CPU，默认值为False|
| `actor_rollout_ref.actor.megatron.use_mbridge` |引擎使用Megatron-Bridge构造模型并转换HuggingFace权重，昇腾适配由MindSpeed和MindSpeed-Bridge提供。可与 `use_dist_checkpointing` 同时开启。|
| `actor_rollout_ref.actor.megatron.param_offload` |是否卸载模型权重到CPU，默认值为False|
| `actor_rollout_ref.actor.megatron.tensor_model_parallel_size` | 张量并行大小；默认值为1。|
| `actor_rollout_ref.actor.megatron.pipeline_model_parallel_size`  |流水线并行大小，默认值为1|
| `actor_rollout_ref.actor.megatron.expert_model_parallel_size` | 专家并行大小，默认值为1|
| `actor_rollout_ref.actor.megatron.expert_tensor_parallel_size`|TP拓展EP大小，默认值为null|
| `actor_rollout_ref.actor.megatron.context_parallel_size`|序列并行大小，默认值为1|
| `actor_rollout_ref.actor.megatron.override_transformer_config.deallocate_pipeline_outputs`|张量在发送到下一个pp stage后,输出数据被释放，降低显存峰值，默认值为False|
| `actor_rollout_ref.actor.megatron.override_transformer_config.persist_layer_norm` |是否使用持久化 LayerNorm，默认值为False|
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_grouped_gemm` |是否使用Group GEMM，默认值为False|
| `actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype` |用于路由和专家输出加权平均的数据类型。使用 fp32 或 fp64 可以提高稳定性，尤其是在专家数量较多时，Megatron 基础默认值为 None，可按需显式设为 fp32|
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_loss_in_pipeline_split` |如果设置为 True，在流水线并行的划分和放置策略中，loss 层会被视为一个标准的 Transformer 层来处理。默认为False。|
| `actor_rollout_ref.actor.megatron.override_transformer_config.account_for_embedding_in_pipeline_split` |如果设置为 True，在流水线并行的划分和放置策略中，输入embedding 层会被视为一个标准的 Transformer 层来处理。默认为False。|
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity` |重新计算激活的粒度，可选项为'full', 'selective' and 'none'。其中full代表重新计算整个transformer layer，selective代表只计算transformer layer中的核心注意力部分。默认为'none'。|
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method` |该参数需将recompute_granularity设置为'full'才生效，可选项为'uniform', 'block'。默认为None。|
| `actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers` | 需设置 `recompute_granularity=full`。在 `uniform` 模式下，该值是每个重计算单元包含的 Transformer 层数，必须能整除本进程负责的层数。例如，`recompute_num_layers=4` 表示每组重计算 4 层。请通过实测选择峰值显存合适的分组大小。默认值为 `None`。 |
| `actor_rollout_ref.actor.megatron.use_dist_checkpointing` |为True时，`model` 槽位使用Megatron `dist_checkpointing` 分片（`model/dist_ckpt/`）。与 `use_mbridge` 独立：两者可同时为True以保存/加载分片 + HF导出。默认False|
| `actor_rollout_ref.actor.megatron.dist_checkpointing_path` |分布式权重路径，默认值为null|
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn` |是否使用Flash Attention，默认值为true|
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_rotary_pos_emb` |是否使用融合旋转位置编码，默认值为False|
| `actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu` |是否使用融合SwiGLU，默认值为False|
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_first_pipeline_stage` |第一个pipeline stage的层数，默认值为none|
| `actor_rollout_ref.actor.megatron.override_transformer_config.num_layers_in_last_pipeline_stage` |最后一个pipeline stage的层数，默认值为none|

### 3. VeOmni

VeOmni是一个统一的强化学习训练后端，专为大规模模型的高效训练而设计。它基于FSDP构建，提供了丰富的并行策略和优化功能，特别适合MoE模型和大规模分布式训练场景。

#### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.actor.veomni.param_offload` | 是否卸载模型权重到CPU，默认值为False|
| `actor_rollout_ref.actor.veomni.optimizer_offload` | 是否卸载优化器状态到CPU，默认值为False|
| `actor_rollout_ref.actor.veomni.fsdp_size` | 每个FSDP分片组中的NPU数量；默认值-1表示自动|
| `actor_rollout_ref.actor.veomni.ulysses_parallel_size` | Ulysses序列并行大小，默认值为1|
| `actor_rollout_ref.actor.veomni.expert_parallel_size` | 专家并行大小，默认值为1|
| `actor_rollout_ref.actor.veomni.mixed_precision` | 是否启用混合精度训练，YAML 默认值为 true，dataclass 回退值为 False|
| `actor_rollout_ref.actor.veomni.enable_full_shard` | 是否启用完全分片（ZeRO-3），YAML 默认值为 true，dataclass 回退值为 False|
| `actor_rollout_ref.actor.veomni.forward_prefetch` | 是否在前向计算完成前预取下一次前向传播的all-gather，YAML 默认值为 true，dataclass 回退值为 False|
| `actor_rollout_ref.actor.veomni.attn_implementation` | Attention实现方式，支持eager、sdpa、flash_attention_2、flash_attention_3、veomni_flash_attention_2_with_sp、veomni_flash_attention_3_with_sp、native-sparse等|
| `actor_rollout_ref.actor.veomni.moe_implementation` | MoE实现方式，支持eager或fused，默认值为fused|
| `actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation` | 交叉熵损失实现，默认值为eager|
| `actor_rollout_ref.actor.veomni.rms_norm_implementation` | RMSNorm实现，默认值为eager|
| `actor_rollout_ref.actor.veomni.gated_mlp_implementation` | 门控 MLP 实现，默认为 eager |
| `actor_rollout_ref.actor.veomni.linear_implementation` | 稠密投影实现，默认为 eager |
| `actor_rollout_ref.actor.veomni.kv_round_implementation` | 写入 KV 和索引器激活值时使用的舍入实现，默认为 none |
| `actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation` | 旋转位置编码实现，默认值为eager|
| `actor_rollout_ref.actor.veomni.load_balancing_loss_implementation` | MoE负载均衡损失实现，默认值为eager|
| `actor_rollout_ref.actor.veomni.use_torch_compile` | 是否使用torch compile，YAML 默认值为 false，dataclass 回退值为 True|
| `actor_rollout_ref.actor.veomni.forward_only` | 是否只进行前向计算，默认值为false|
| `actor_rollout_ref.actor.veomni.enable_fsdp_offload` | 是否启用FSDP的CPU卸载，默认值为false|
| `actor_rollout_ref.actor.veomni.enable_reentrant` | 是否使用可重入的梯度检查点，默认值为false|
| `actor_rollout_ref.actor.veomni.ckpt_manager` | 检查点管理器，默认值为dcp|
| `actor_rollout_ref.actor.veomni.init_device` | 模型权重初始化设备，支持cpu、cuda、meta、npu，默认值为meta|
| `actor_rollout_ref.actor.veomni.enable_async_activation_offload` | 是否启用基于独立流的异步激活卸载，默认值为false；VeOmni后端仅支持该模式，设置`actor_rollout_ref.model.enable_activation_offload`会直接报错|
| `actor_rollout_ref.actor.veomni.activation_offload_modules` | 异步激活卸载的模块名匹配模式，默认值为[]（从模型的`_no_split_modules`自动发现）|
| `actor_rollout_ref.actor.veomni.activation_offload_host_cache_limit_gb` | 异步激活卸载在步与步之间保留的空闲锁页主机缓冲上限（GB），默认值为4.0|
| `actor_rollout_ref.rollout.moe_load_balance_metrics_interval` | Rollout侧MoE专家负载指标上报间隔，默认值为0（禁用）；需要同时开启`actor_rollout_ref.rollout.enable_rollout_routing_replay`以记录路由决策|

#### Router Replay支持

VeOmni 的 MoE Router Replay 由 `actor_rollout_ref.actor.veomni.router_replay` 配置。启用 R2 或 R3 时，校验器要求 `actor_rollout_ref.actor.use_remove_padding=True`。该值默认继承 `actor_rollout_ref.model.use_remove_padding`。如果显式覆盖了 actor 配置，也需要将其设为 `True`。 启用回放时，显式设为 `False` 会在初始化 actor 配置时触发 `RuntimeError`。

| 参数 | 简介 |
| --- | --- |
| `mode` | Router replay模式，支持disabled（禁用）、R2（记录并重放路由决策）、R3（在rollout端记录并重放）|
| `record_file` | 记录路由决策的文件路径，在R2/R3模式下必需|
| `replay_file` | 加载路由决策进行重放的文件路径，在replay模式下必需|

#### 使用示例

VeOmni后端特别适合大规模MoE模型的GRPO训练，典型配置如下：

```text
# 设置 VeOmni 训练后端
model_engine=veomni

# 配置并行策略
actor_rollout_ref.actor.veomni.fsdp_size=16
actor_rollout_ref.actor.veomni.ulysses_parallel_size=1
actor_rollout_ref.actor.veomni.expert_parallel_size=1

# 配置内存优化
actor_rollout_ref.actor.veomni.param_offload=True
actor_rollout_ref.actor.veomni.optimizer_offload=True

# 配置算子实现
actor_rollout_ref.actor.veomni.attn_implementation=veomni_flash_attention_2_with_sp
actor_rollout_ref.actor.veomni.moe_implementation=fused
```

#### 主要特性

- **高效并行策略**：支持数据并行、Ulysses序列并行、专家并行的灵活组合
- **内存优化**：支持参数卸载、优化器卸载和激活卸载，有效降低显存占用
- **MoE优化**：提供融合的MoE实现和Router Replay功能，提升MoE模型训练效率
- **算子优化**：支持多种attention和MLP算子实现，可根据硬件选择最优实现
- **灵活部署**：支持NVIDIA GPU和华为Ascend NPU，具有良好的跨平台兼容性

---

## Checkpoint Engine后端

Checkpoint Engine是verl用于在训练侧与推理侧之间同步权重的统一抽象层，主要应用于v1 trainer的separate async（训练/推理分离）等off-policy场景，该场景要求配置非 `naive` 的后端。当前昇腾NPU支持 `nccl`（自动识别为HCCL）与 `mooncake` 两种后端。

### 1. HCCL

昇腾NPU上配置 `actor_rollout_ref.rollout.checkpoint_engine.backend=nccl` 时，verl会自动识别并使用HCCL后端完成权重同步，无需额外修改配置。该后端基于HCCL集合通信，由训练侧将权重以broadcast方式发送至各rollout worker。

#### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.rollout.checkpoint_engine.backend` |Checkpoint Engine后端，NPU上设置为 `nccl` 时自动识别为HCCL后端|
| `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes` |单次权重传输的桶大小（MB），默认值为2048。HCCL采用双缓冲收发，NPU显存开销为2倍桶大小；该值需大于模型中最大权重张量的内存占用，不足时可调大（如4096）|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.group_name` |HCCL进程组名称，默认值为default|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.rebuild_group` |是否在每次权重更新时重建HCCL进程组，默认值为False|

### 2. Mooncake

昇腾NPU上同样支持配置 `actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake`，基于Mooncake Transfer Engine以p2p方式同步权重。NPU上需通过engine_kwargs将device指定为npu，此时Transfer Engine使用 `ascend_direct` 传输协议。

注意：Mooncake Transfer Engine没有Ascend预编译包，需从源码编译安装，请参考 [transfer-engine: ascend direct](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md)。

#### 参数特性支持

| verl参数 | 简介|
| --- | --- |
| `actor_rollout_ref.rollout.checkpoint_engine.backend` |Checkpoint Engine后端，设置为 `mooncake`|
| `actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes` |单次权重传输的桶大小（MB），默认值为2048|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device` |Checkpoint Engine运行设备，NPU上需设置为 `npu`|
| `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device_name` |Mooncake设备名过滤，默认值为空|

### 使用示例

v1 trainer separate async场景下在NPU的典型配置如下：

```text
# 设置 v1 trainer separate async 模式
trainer.v1.trainer_mode=separate_async

# 方式一：nccl 后端（NPU 上自动识别为 HCCL）
actor_rollout_ref.rollout.checkpoint_engine.backend=nccl

# 方式二：mooncake 后端（NPU 上需指定 device 为 npu）
actor_rollout_ref.rollout.checkpoint_engine.backend=mooncake
+actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.mooncake.device=npu
```
