# Guide to Migrating Models to NPU

Last updated: 11/17/2026

This guide provides developers with complete practical experience for migrating from GPUs to NPUs or independently adapting models on NPUs. It covers the entire workflow, including preliminary preparation, component integration, precision alignment, performance optimization, and long-running evaluation.

## 1. Preliminary Preparation

Set up a basic running environment that supports NPU operation. This ensures that models load normally and datasets are read smoothly, providing a foundation for subsequent migration, debugging, and running business applications.

### 1.1 Software and Hardware Environment and Dependency Configuration

Refer

### 1.2 Model Weights

BF16 is the **default mixed precision training data type** for training backends such as FSDP and Megatron in the verl framework. Ascend NPU environments uniformly use **BF16** as the baseline precision format, and you must align and dequantize weights to BF16. A2 and A3 models **do not currently support FP8 precision training** and only support BF16 precision; future versions of Ascend 950PR&950DT products will support FP8 low-precision training.

### 1.3 Data Preparation

Refer to [Prepare Data for Post-Training](https://verl.readthedocs.io/en/latest/preparation/prepare_data.html) to preprocess the dataset into parquet format: (1) ensure it contains the necessary fields for computing reinforcement learning rewards; (2) the reading speed is faster.

## 2. Joint debugging and integration of all components

The verl framework adopts a decoupled architecture design that separates the inference engine, training engine, and weight synchronization bridge (Checkpoint Engine). This design achieves deep separation of computation and data, providing a flexible extension foundation for migrating and adapting models to Ascend NPU. When migrating and adapting models on the NPU, we recommend first completing the individual adaptation and verification of each component, including the inference engine, training engine, and Megatron-Bridge. After each component runs stably, proceed with the integration and debugging of the end-to-end verl pipeline. For specific feature support of different verl inference and training backends on Ascend NPU, refer to the [Ascend Backend Feature Guide](../../feature_support/ascend_backend_features.md).

Configuration snippets with `+` or `++` are Hydra overrides appended to the training command: `+` adds new keys, and `++` adds or overwrites keys. They are not independent shell variable assignments or diff markers.

### 2.1 Inference Engine Adaptation

The verl inference engine uses a layered architecture design. Through abstract interfaces and the factory pattern, it provides flexible support for multiple mainstream inference backends such as vllm and sglang. To complete the migration and adaptation from GPU to NPU, follow the recommended process below for inference engine adaptation:

Before running the verl end-to-end pipeline on the NPU, refer to the official model deployment tutorials for [vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/main/docs/source/tutorials/models) and [sglang](https://github.com/sgl-project/sglang/tree/main/docs/docs/basic_usage). Prioritize tuning the **single-instance inference pipeline**. Fully verify **basic inference features** such as model loading and initialization, normal Tokenizer loading, single-turn and batch generation, stop word termination, and long context inference. After the underlying inference engine is stable and available, integrate it into the verl training process.

### 2.2 Training Engine Selection and Adaptation

The verl mainline code abstracts the training engine into the `Engine` class, decoupling the scheduling logic from the underlying training implementation through a standardized interface layer. This architecture design supports flexible, plug-and-play integration of multiple training backends such as FSDP and Megatron. You can integrate these backends without modifying the verl core algorithms and scheduling logic, significantly reducing migration and adaptation costs.

Currently, the NPU has completed automatic device detection through the `is_npu_available` interface and automatically applies the corresponding NPU device adaptation patches. You only need to configure model_engine=fsdp/megatron to switch the training backend to FSDP or Megatron. The system automatically loads the NPU adaptation logic for the corresponding backend, requiring no additional code modifications. verl provides adaptation and optimization for Megatron on Ascend. For specific feature configuration, refer to the [verl-MindSpeed feature documentation](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/en/user-guide/verl.md).

### 2.3 Megatron-Bridge Adaptation

Megatron-Bridge is mainly used in the verl framework to perform bidirectional conversion between the HuggingFace weights required by the inference engine and the mcore weights required by Megatron-Core. You can enable this feature through the following configuration:

```text
actor_rollout_ref.actor.megatron.use_mbridge=True
```

Megatron-Bridge has natively adapted many mainstream model structures in the community. For the supported list, refer to [supported model](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/docs/models/README.md). When you perform model migration and adaptation in an Ascend NPU environment, you can complete the basic configuration based on existing community capabilities. However, some special model structures and scenarios still require supplementary customized adaptation.

This section uses the DSA (DeepSeek Sparse Attention) sparse attention structure as an example to introduce the method for customized adaptation. Ascend MindSpeed supports the DSA capability based on absorption matrices. This feature requires splitting the original `linear_kv_up_proj` operator in Megatron into two independent operators: `linear_k_up_proj` and `linear_v_up_proj`. The weights required for the split must be converted from the HuggingFace format `self_attn.kv_b_proj.weight`. However, the aforementioned native PR does not support this operator splitting logic.

Therefore, you must manually modify and adapt the relevant weight conversion logic to ensure the absorption matrix loads and takes effect properly. Only when the absorption matrix is available can you properly enable the [sparse\_flash\_attention](https://gitcode.com/cann/ops-transformer/tree/master/attention/sparse_flash_attention) and [lightning\_indexer](https://gitcode.com/cann/ops-transformer/tree/master/attention/lightning_indexer) fusion operators. By introducing these two fusion operators, you can significantly reduce memory access frequency, optimize memory usage, and improve computational performance. This ultimately achieves higher operational efficiency and lower resource overhead in large model training and inference pipelines.

### 2.4 End-to-End Network Functionality Integration

Complete the inference engine adaptation verification and training engine adaptation development. Refer to [Training Configuration Parameters and Metrics Description](parameter_and_metrics.md) and configure the relevant parameters of the inference engine and training engine based on actual business requirements. Complete the verl end-to-end functionality integration to ensure stable operation of the entire process.

## 3. Precision Alignment

The localization chain for precision issues in large language model reinforcement learning is complex and involves many factors. Problems in the **training phase, inference phase, and training-inference consistency** typically introduce various precision issues. **Precision alignment** is key to ensuring that the training process is reproducible and that issues are debuggable.

For precision alignment during the training and inference phases, refer to the official documentation: [Precision Alignment Guide](../precision_analysis/precision_alignment.md). Therefore, this section does not reiterate the basic phase alignment process. Instead, it **focuses on training-inference consistency scenarios**, using the msprobe precision tool to implement precision alignment practices and troubleshoot issues.

### 3.1 Precision Monitoring Configuration

After the entire network runs successfully, enable the precision monitoring parameter by setting `actor_rollout_ref.rollout.calculate_log_probs=True`. During training, focus on the following key metrics to determine the training-inference consistency and model training stability:

* **Training and inference consistency reference metrics**:
  * `training/rollout_probs_diff_mean` (mean rollout probability difference). When the model is converging normally, we recommend maintaining this metric below 0.01. If the value consistently exceeds 0.01 or deviates significantly from the GPU baseline, you can determine that a training and inference precision anomaly exists.
  * `training/rollout_probs_diff_max` (maximum rollout probability difference).
  * `training/rollout_actor_probs_pearson_corr` (Pearson correlation coefficient between rollout and actor probabilities).
* **Model training stability metrics**:
  * `actor/grad_norm`: You need to monitor whether it shows an overall downward trend to determine whether the model training is converging normally.

In addition, configure the parameter `trainer.rollout_data_dir=./rollout_dump/` to save the intermediate rollout results during training. Manually check the exported rollout data. Verify whether the model responses meet expectations and whether the output contains garbled text or repeated answers. This further confirms that the inference engine is properly adapted.

### 3.2 Collecting Precision Data

If training/rollout_probs_diff_mean exceeds the reasonable threshold of 0.01 or deviates significantly from the GPU baseline, perform further analysis. Use the [msprobe](../../../en/dev_guide/precision_analysis/precision_debugger.md) precision tool to collect data for root cause analysis.

### 3.3 Troubleshooting and Alignment Practices for Training and Inference Differences

After completing data collection, read the `construct.json` file first to perform module-level data comparison. First ensure that the input data of `layer.0.input_layernorm` is completely consistent. Then verify module by module and layer by layer to locate where the training and inference outputs first become inconsistent.

For large models, minor numerical differences accumulate and amplify layer by layer, causing significant differences between the training and rollout results. Even the output probability of the same token during training and rollout might be 0 and 1, respectively. Therefore, align every difference point to be exactly equal as much as possible.

After you locate the difference node, adapting the modification scheme is also a key challenge. Various open-source communities in the industry have multiple different implementations for related modules. To ensure the correctness of the model implementation logic, you need to refer to multiple authoritative source code repositories and technical reports. Use these references to comprehensively determine the final alignment scheme.

#### 3.3.1 Common Training and Inference Inconsistencies

In the practice of large language model reinforcement learning, you can group the typical root causes of training-inference inconsistency into the following five categories:

1. **Framework implementation inconsistency**: This is caused by different implementation logic between training and inference frameworks. Sometimes it is "semantically correct" (for example, different operator splitting methods that are mathematically equivalent), and sometimes it is "semantically incorrect" (for example, a missing scaling factor or an extra operation). You need to strictly verify this by examining the source code and technical reports.
2. **Precision type differences**: For example, the training side uses BF16 throughout, while the inference side implicitly upgrades to FP32 for computation in sensitive operators such as normalization and then downgrades the precision, causing truncation errors.
3. **Hyperparameter inconsistency**: For example, the hardcoded `eps` value in the LayerNorm module is not unified.
4. **Parallelism strategy**: Tensor parallelism during training versus continuous batching during inference causes differences in floating-point accumulation order.
5. **Randomness control**: Implementation deviations of Dropout and sampling strategies between the training and inference stages.

The following are typical cases of training and inference inconsistencies encountered during the GLM-5 model migration and adaptation process.

#### 3.3.2 Case 1: Inconsistent framework implementations of the FFN activation function

Compare the outputs sequentially from top to bottom. The investigation reveals that the output is inconsistent at the MLP activation function of the first layer.

The inference side uses the NPU-optimized `npu_swiglu` fused operator, but the training side still executes the native GLU small operator implementation.

* **Root cause**: Although the `swiglu` enable configuration is added to the verl parameters, Megatron-Bridge does not explicitly configure `provider.bias_activation_fusion=True` in the NPU adaptation PR. As a result, the code does not enter the NPU fused operator branch.
* **Fix**: Add a configuration item in Megatron-Bridge so that the training side correctly calls the fused operator:

* **Root cause**: Although the `swiglu` enable configuration has been added to the verl parameters, Megatron-Bridge in the NPU adaptation PR does not explicitly configure `provider.bias_activation_fusion=True`, causing the code to not enter the NPU fused operator branch.
* **Fix**: Add configuration items in Megatron-Bridge so that the training side correctly calls the fused operator:
  ```
  +actor_rollout_ref.actor.megatron.override_transformer_config.swiglu=True \
  +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_swiglu=True \
  ```

#### 3.3.3 Case 2: Precision of indexer_k_norm is inconsistent with hyperparameters

During the strict alignment process, an inconsistency between the precision type and hyperparameters was found at `indexer_k_norm`:

* **Precision difference**: The inference side upcasts to FP32 in LayerNorm using `F.layer_norm( x.float(), (self.dim,), self.weight, self.bias, self.eps).type_as(x)`. The training side Megatron implements it as BF16. The tiny difference cannot be ignored after accumulating through multiple layers.
* **Fix solution**: Unify the training side code to add upcast and downcast operations.
* **Hyperparameter difference**: The GLM5 inference side vLLM inherits the DeepSeek-V3.2 logic and hardcodes the EPS value of `k_norm` to `1e-6`. The training engine and official technical report uniformly adopt `1e-5`.
* **Fix solution**: Modify the inference side EPS to `1e-5` to align with the training side.

```diff
-self.k_norm = LayerNorm(self.head_dim, eps=1e-6)
+self.k_norm = LayerNorm(self.head_dim, eps=1e-5)
```

#### 3.3.4 Case 3: Missing and redundant logic in the lightning_indexer module

Investigation reveals that the lightning_indexer module has inconsistent implementations between the training and inference sides. The specific behaviors are as follows:

* **Missing (omission on the inference side)**: The inference side is missing the scaling logic for `weights`. The standard implementations on the Megatron training side, slime, and transformers all include this scaling. Therefore, it is added on the inference side to align the forward pass:

```diff
weights, _ = self.weights_proj(x)
+weights = weights * (self.n_head**-0.5) * (self.head_dim**-0.5)
```

* **Redundancy (redundant erroneous implementation on the training side)**: The training-side Megatron implementation includes an additional `rotate_activation` (Hadamard transform). Extensive research confirms that this operation is exclusively for quantization scenarios and is an erroneous implementation in BF16 format. Based on the conclusion in [Transformer PR#45017](https://github.com/huggingface/transformers/pull/45017) that "rotate_activation only serves FP8 quantization scenarios", this redundant logic on the training side was removed.

```diff
class DSAIndexer(MegatronModule):
    def forward_with_scores(
-        q = rotate_activation(q)
-        k = rotate_activation(k)
```

### 3.4 General Routing Stability Solution for Large MoE Models

In a typical reinforcement learning (RL) training workflow, you typically use an efficient inference engine such as vLLM to perform sampling; you then feed the sampled data into a training framework such as Megatron for model training optimization.

For regular dense models, implementation and environment differences between inference and training frameworks only produce minor numerical deviations. However, for **large-scale MoE models**, this problem is drastically amplified. The core root cause lies in the MoE dynamic routing mechanism. Even minor differences in framework implementation or runtime environment can route the same input token to completely different expert combinations, resulting in entirely different computation paths.

This inconsistency in routing decisions may cause instability in the RL training of MoE models. It makes the "experience" obtained from the inference phase completely different for the training phase. This distorts the optimization signal and ultimately leads to catastrophic consequences.

To solve this common problem, the industry introduced the **Routing Replay** mechanism. Its core idea is to lock the expert routing paths at specific stages, shielding routing decisions from minor perturbations to ensure model training stability. Currently, the mainstream variants include R2 and R3:

* **(1) Vanilla Routing Replay (R2)**: (This corresponds to `actor_rollout_ref.actor.megatron.router_replay.mode="R2"`, and for VeOmni it is `actor_rollout_ref.actor.veomni.router_replay.mode="R2"`)

  * **Mechanism**: During the gradient update phase, it replays the expert path computed by the training engine in the previous sampling phase.
  * **Purpose**: It mainly mitigates the impact of **policy staleness** on routing. As the policy updates, the routing computed in the current forward pass may be inconsistent with the routing used when the old data was generated. R2 maintains the continuity of the optimization signal by replaying the old routing.
* **(2) Rollout Routing Replay (R3)**: (Corresponds to `actor_rollout_ref.actor.megatron.router_replay.mode="R3"`)

  * **Mechanism**: The mechanism captures the routing distribution of the inference engine during sequence generation and directly replays it to the training engine.
  * **Function**: The function simultaneously solves the two problems of **training-inference bias** and **policy staleness**. It ensures that the expert paths used to calculate the loss during training are absolutely consistent with those used in actual inference generation.

Therefore, whether for R2 focused on mitigating policy staleness or R3 achieving full-link alignment, the Routing Replay mechanism effectively bridges the routing gap between inference and training frameworks. In the training-inference consistency alignment for **large-scale MoE models**, this mechanism has become a core approach to ensuring accuracy alignment and training stability. Currently, mainstream large language models such as DeepSeek-V3.2, GLM-5, and MiMo-V2 have all adopted the Routing Replay technology in R3 mode.

Therefore, for large-scale MoE models, it is generally recommended to use the R3 mode with more thorough alignment in practical configurations:

```
actor_rollout_ref.actor.megatron.router_replay.mode="R3" \
actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
```

For the VeOmni backend, use `actor_rollout_ref.actor.veomni.router_replay.mode="R3"` instead. The top-level `actor.router_replay` is removed and no longer takes effect.

## 4. Performance optimization

When you optimize the training performance of large model RL (reinforcement learning) on Ascend NPUs, refer to the official documentation for basic configuration tuning: [perf_tuning.rst](../../../../perf/perf_tuning.rst). To achieve more efficient optimization, follow the standardized process of **data collection → bottleneck identification → configuration tuning → iterative validation**. This process can significantly improve the throughput of core stages such as Rollout, Reward, and Update, while effectively reducing resource idling and load imbalance issues. For specific operations of performance analysis and tuning, strictly refer to the following official guidelines:

1. [Ascend Performance Analysis Guide](../performance/ascend_performance_analysis_guide.md)
2. [Profiling Collection Guide](../performance/ascend_profiling.rst)

### 4.1 Inference Performance Optimization

The rollout phase is the core inference component of large language model (LLM) reinforcement learning training. Its inference time accounts for the vast majority of the entire training process. The following are common performance optimization methods for this phase:

1. **Enable graph mode**: Graph mode compiles and optimizes the entire computation graph in advance. It enables deep optimizations such as operator fusion, memory reuse, and constant folding, significantly improving execution efficiency.
2. **Accelerate operator dispatch using CPU core binding**: Using CPU core binding improves operator dispatch efficiency. Since vllm-ascend v0.18.0rc1, this capability is enabled by default on ARM architecture Ascend servers.
3. **Configure the HCCL communication algorithm to AIV mode**: Set the environment variable `HCCL_OP_EXPANSION_MODE` to `AIV` mode. This specifies that the orchestration and expansion logic of the communication algorithm runs on the Vector Core computing unit on the device side.
4. **Enable asynchronous scheduling**: This eliminates the gap between two consecutive execute_model executions by the Worker. The Worker can directly obtain the scheduled SchedulerOutput for model inference without blocking to wait for scheduling.

The corresponding configuration parameters are as follows:

```
# Enable graph mode
actor_rollout_ref.rollout.enforce_eager=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[2, 4, 8, 16, 24, 32]"
# CPU core binding
++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=True
# Enable asynchronous scheduling
++actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=True
# HCCL communication algorithm AIV mode (environment variable, must be exported before running the training command)
export HCCL_OP_EXPANSION_MODE="AIV"
```

### 4.2 Training Performance Optimization

The update phase of large language model (LLM) reinforcement learning training has characteristics such as large sequence length variance and high device memory consumption. In addition to basic operator fusion, you also need to combine sequence parallelism and device memory-computation trade-off strategies to break through the bottleneck. For common training performance optimization features, refer to the [MindSpeed-verl documentation](https://gitcode.com/Ascend/MindSpeed/blob/master/docs/en/user-guide/verl.md) to enable them. The core optimization methods include:

1. **Operator fusion**: Enable fused operators such as RoPE, SwiGLU, RMSNorm, and DSA. Operator fusion reduces computing overhead and device memory, improving training efficiency.
2. **Remove padding**: In RL training, the lengths of responses vary. Traditional padding strategies cause significant invalid computation. After you enable Remove padding, you can pack multiple short sequences to fill the tensor, greatly improving the utilization of NPU computing units (MFU).

## 5. Evaluation and Verification

After the training is complete, evaluate and validate the model on the target dataset to ensure that the business performance after model migration meets the standard. The evaluation steps are the same for different models; the following uses GLM-5 as an example to describe the evaluation process in detail (using the AISBench tool, which supports evaluation of multiple inference backends such as vllm/sglang).

The evaluation uses the mathematical dataset aime2025 and the graduate-level professional science dataset gpqa. This verifies that the score increases in the target direction and that catastrophic forgetting of knowledge does not occur in irrelevant directions.

### 5.1 Installing AISBench

Install AISBench in the shell or container where you run the evaluation client. You can also install it on a standalone host that can access the inference service. When reusing a local repository, set `AIS_BENCH_ROOT`. The [official Gitee repository](https://gitee.com/aisbench/benchmark) is also an acquisition channel. If the network is unreachable, download the source code and dependencies on a networked machine and transfer them. The Python configuration below follows the [verified upstream streaming template](https://github.com/AISBench/benchmark/blob/5205238fbaaff7dfb1894c5f7745cc1eae00529b/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py). Class names and import paths in older versions may differ, so ensure consistency with the template bundled with your selected AISBench version.

```bash
export AIS_BENCH_ROOT="${AIS_BENCH_ROOT:-${HOME}/benchmark}"
if [ ! -d "${AIS_BENCH_ROOT}/ais_bench" ]; then
    git clone https://github.com/aisbench/benchmark.git "$AIS_BENCH_ROOT"
fi
cd "$AIS_BENCH_ROOT"
pip install -e .
pip install math_verify latex2sympy2_extended
pip check
ais_bench --help
```

### 5.2 Preparing the Evaluation Dataset

```bash
cd "$AIS_BENCH_ROOT"
mkdir -p ais_bench/datasets
wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime2025.zip -O ais_bench/datasets/aime2025.zip
unzip -o ais_bench/datasets/aime2025.zip -d ais_bench/datasets
test -f ais_bench/datasets/aime2025/aime2025.jsonl
wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip -O ais_bench/datasets/gpqa.zip
unzip -o ais_bench/datasets/gpqa.zip -d ais_bench/datasets
test -f ais_bench/datasets/gpqa/gpqa_diamond.csv
```

The last command verifies the files required for the dataset configuration. If a download timeout occurs, you can retry. Alternatively, download the same archive on a machine with internet access and transfer it to `$AIS_BENCH_ROOT/ais_bench/datasets`. After extraction, the file `ais_bench/datasets/aime2025/aime2025.jsonl` must exist. You can also modify the dataset configuration to use an absolute path. The dataset configuration name (for example, `math500_gen_0_shot_cot_chat_prompt`) is not the archive file name.

### 5.3 Configuring the Streaming Client

Edit `ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py` in the `$AIS_BENCH_ROOT` directory. This nested path belongs to the AISBench repository. Replace `path` with the actual local GLM-5 tokenizer/model directory. Ensure that `model` matches the served model name of the inference service. Adjust `max_out_len` based on the maximum response length of the training. This example uses port 30006. The server must also use the same port.

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="vllm-api-stream-chat",
        path="/path/to/GLM-5",
        model="GLM-5",
        stream=True,
        request_rate=0,
        retry=2,
        host_ip="localhost",
        host_port=30006,
        max_out_len=8192,
        batch_size=1,
        trust_remote_code=False,
        generation_kwargs=dict(temperature=0, seed=1234),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
```

### 5.4 Starting the Inference Server on Multiple Machines

Refer to the [vllm_ascend GLM5 guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/GLM5.md) to start the dual-node A3 inference service. Keep `host_port` consistent with the configuration in the previous section. Set `max_model_len` to the sum of `max_prompt_length` and `max_response_length` used during training.

The server command that matches the client configuration above must set `--port 30006 --served-model-name GLM-5`. If you use a different port or model service name, update the client `host_port` and `model` accordingly.

### 5.5 Starting the vLLM evaluation task

In an environment where AISBench is installed, execute the client command in the `$AIS_BENCH_ROOT` directory. Ensure that the configured service address and port are accessible. When using the vLLM-Ascend source code offline, the GLM guide is located at `docs/source/tutorials/models/GLM5.md` in the repository.

Run the following command to start the online inference evaluation task. This calls the deployed vLLM inference backend and loads the corresponding model configuration to complete the automated evaluation:

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets aime2025_gen_0_shot_chat_prompt gpqa_gen_0_shot_cot_chat_prompt
```

After training, the model's core capability metrics achieve stable improvement. Evaluation scores on the AIME2025 mathematical reasoning dataset steadily increase. Continuous score gains are also achieved on the GPQA graduate-level professional science dataset. There are no knowledge degradation or catastrophic forgetting issues, and the training optimization effect meets expectations.

| Evaluation dataset | GLM5-base | 10step | 15step | 40step | 50step |
| ---------- | --------- | ------ | ------ | ------ | ------ |
| aime2025   | 47.5      | 49.17  | 49.17  | 48.33  | 52.5   |
| gpqa       | 64.65     | 68.81  | 68.43  | 69.07  | 71.21  |

## 6. Summary

This guide comprehensively covers the end-to-end practice of migrating large models from GPUs to Ascend NPUs or independently adapting them on NPUs. It is divided into five key phases: environment setup, component integration, accuracy alignment, performance optimization, and evaluation and verification. It provides developers with actionable and reusable operation guides and solutions to problems.

In the early preparation phase, focus on controlling environment dependency versions, model weight precision, and dataset format to lay the foundation for subsequent adaptation. During component integration, follow the principle of verifying single components first before integrating the entire network. Prioritize ensuring stable adaptation of the inference and training engines and the weight conversion tool, and complete customized modifications for special model structures. Precision alignment is the core of migration and adaptation. Monitor training-inference consistency metrics closely, and resolve common differences in framework implementation and precision types through module-by-module troubleshooting. For MoE models, enable the Routing Replay mechanism to ensure training stability. Performance optimization must follow a standardized process, focusing on the core inference and training phases. Improve efficiency and reduce resource consumption through graph mode, operator fusion, and other methods. Finally, verify through standardized evaluation to ensure that business metrics meet standards and no knowledge degradation occurs after model migration.

Overall, following this workflow reduces NPU migration and adaptation costs. It helps you avoid common pitfalls and run large models stably and efficiently on Ascend NPUs.
