# Precision Alignment Guide

When you perform reinforcement learning (RL) training in the verl framework, **precision alignment** is a key step to ensure a reproducible and debuggable training process.

This document summarizes the methods for precision alignment between NPU and GPU on verl for reference.

Last updated: 11/17/2026.

## 1. Environment and Weight Alignment

### 1.1 Dependency version alignment

Strictly align the versions of verl and transformers; otherwise, the precision results are directly affected.

If you cannot achieve strong alignment for other key dependencies (torch, megatron, vLLM), prioritize keeping them consistent or similar.

### 1.2 Model Weight Alignment

Check whether the model weights and the config.json file are completely consistent.

## 2. Input Data Alignment

The following are Hydra configuration overrides, not shell variable assignments. Append them to the training command along with other training options, for example, `python -m verl.trainer.main_ppo data.shuffle=False data.validation_shuffle=False`. `data.shuffle` controls training data sampling, and `data.validation_shuffle` controls validation data sampling.

```text
data.shuffle=False
data.validation_shuffle=False
```

## 3. Configuration Alignment

When aligning precision between the NPU and GPU, check whether the configurations are fully aligned. This includes:

1. Directly compare the configuration written by the script.
2. Save logs during execution; collect the configurations from the printed logs for comparison. You can compare whether the default parameter configurations are consistent. Ensure that the key parameters are aligned.

## 4. Fixing Determinism

### 4.1 Fixing random seeds

Install in a compatible training environment. First, save the installed versions as constraints to prevent automatically upgrading framework dependencies such as NumPy when installing msprobe:

```bash
pip freeze --exclude-editable | grep -v " @ file://" > /tmp/verl-precision-constraints.txt
pip install -c /tmp/verl-precision-constraints.txt mindstudio-probe
pip check
```

If dependency resolution fails, choose an msprobe version compatible with the training stack. For offline dump analysis, use an independent environment. Do not forcefully mix conflicting NumPy dependencies in the training environment.

Before importing msprobe on the NPU, follow the [installation guide](../../get_start/install_guidance.rst) to mount the driver and CANN library.
Source the `set_env.sh` script of the installed CANN. Confirm that
`python -c "import torch, torch_npu; print(torch.npu.is_available())"` returns `True`.
A missing `libhccl.so` indicates that the CANN environment is not fully configured. `TORCH_DEVICE_BACKEND_AUTOLOAD=0` is only applicable to
pure CPU offline analysis and cannot be used to fix the NPU training environment.


Add a deterministic function at the beginning of the worker file:

```python
from msprobe.pytorch import seed_all
seed_all(mode=True)
```

### 4.2 Fixed Communication Environment Variables

In multi-device communication scenarios:

- Under HCCL communication (default scenario):

  ```bash
  export CLOSE_MATMUL_K_SHIFT=1
  export ATB_MATMUL_SHUFFLE_K_ENABLE=0
  export HCCL_DETERMINISTIC="true"
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  ```

- Under LCCL communication (enabled by running export HCCL_OP_EXPANSION_MODE="AIV"):

  ```bash
  export CLOSE_MATMUL_K_SHIFT=1
  export ATB_MATMUL_SHUFFLE_K_ENABLE=0
  export HCCL_OP_EXPANSION_MODE="AIV"
  export LCCL_DETERMINISTIC=1
  export ATB_LLM_LCOC_ENABLE=0
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  ```

On a single device without communication:

  ```bash
  export CLOSE_MATMUL_K_SHIFT=1
  export ATB_MATMUL_SHUFFLE_K_ENABLE=0
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  ```



## 5. Verifying Training Precision

### 5.1 Training Instrumentation

**Stubbing** means retaining the input and output data of the current stage for comparative analysis of results. When troubleshooting precision issues, you need to perform stubbing to help locate problems. A common stubbing method is to directly dump the data from the rollout stage.

**Step 1: Generate baseline data in the GPU environment**

First, run the GPU script and enable the following configurations:

```text
skip.rollout_tq.enable=True
skip.rollout_tq.dump_dir=/path/to/rollout_dump
skip.rollout_tq.steps=[1,2,3]
skip.rollout_tq.action=cache
```

This saves the TransferQueue trajectory cache for steps 1-3. Copy the cache directory to the same path in the NPU environment, and keep the experiment name, project name, and batch configuration consistent. Do not use JSONL rollout logs as this cache.

**Step 2: Reproduce and verify in the NPU environment**

Enable the following parameters on the NPU, reuse the sequence generated in the previous step, and run end-to-end:

```text
skip.rollout_tq.enable=True
skip.rollout_tq.dump_dir=/path/to/rollout_dump
skip.rollout_tq.steps=[1,2,3]
skip.rollout_tq.action=cache
```

**Step 3: Compare metrics**

Given the same stubbed inference results, a consistent training configuration, and fixed randomness, compare the rewards/pg_loss/grad_norm values between the NPU and the GPU to check for differences.

## 6. Verifying inference precision

### 6.1 resharding

Before formal inference starts, vllm performs a **dummy run**. It evaluates the device memory usage during inference by inferring one token, and then allocates device memory. You can specify the load_format parameter during vLLM LLM initialization to determine whether the dummy run uses randomly initialized weights (dummy) or real weights (safetensors). In verl, you specify this parameter through the **actor_rollout_ref.rollout.load_format** parameter.

When garbled output occurs during inference and the engine initialization method is **load_format=dummy**, the sharding likely has issues. Even if the output becomes normal after switching to safetensors, the sharding still has issues. You need to compare the forward pass.

### 6.2 Inference Result Alignment

```text
trainer.rollout_data_dir=/path/to/rollout_dump
```

Save the inference results of each step as a JSONL file. You can open the JSONL file to quickly verify whether the entire network inference results are garbled. This helps isolate inference precision issues.

Before dumping inference data, if reproducing the inference precision issue consumes excessive resources, you can first try to reduce the reproduction cost. Reduce the reproduction scale and the data that needs to be dumped and compared. In multi-batch and long-sequence scenarios, you can send single-batch requests and reduce the sequence length to attempt reproduction.

## 7. Dump Comparison

[Precision debugging tools](../../../en/dev_guide/precision_analysis/precision_debugger.md). After identifying the stage where the issue occurs, use the msprobe tool to dump data to pinpoint the issue in detail.

During inference or training, the model may produce outputs that deviate from expectations, generate abnormal content, or even encounter numerical instability issues such as NaN/Inf. To identify the root cause, perform fine-grained monitoring of the model execution path. Collect intermediate features, weights, activation values, and the inputs and outputs of key layers. Record context information such as prompts, tensor dtypes, and hardware configurations. By capturing these core tensors and metadata, you can systematically trace the source of precision degradation or numerical errors.
