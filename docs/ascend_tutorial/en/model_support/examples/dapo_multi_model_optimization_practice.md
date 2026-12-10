# DAPO Model Optimization Practice

## DAPO Introduction

Last updated: 12/08/2026.

The DAPO paper can be found at: [DAPO](https://arxiv.org/pdf/2503.14476), which includes the following key technologies.

* **Clip-Higher**: By clipping the upper bound of the importance sampling ratio, it promotes system diversity and avoids entropy collapse.
* **Dynamic Sampling**: Improves training efficiency and stability. DAPO proposes a strategy for performing dynamic sampling and filters out prompt groups with accuracy equal to 1 or 0, thereby keeping the number of prompts with valid gradients consistent across batches.
* **Token-level Policy Gradient Loss**: Crucial in long chain-of-thought reinforcement learning (long-CoT RL) scenarios.
* **Overlong Reward Shaping**: Reduces reward noise and stabilizes training.

In verl, you can make the following settings to run the DAPO algorithm.

- **Reward model management strategy is DAPO**
  In the DAPO algorithm, this must be configured as dapo.

```bash
reward.reward_manager.name=dapo
```

- **Clip-Higher**
  `clip_ratio_low` and `clip_ratio_high` specify $\varepsilon_{\text {low }}$ and $\varepsilon_{\text {high }}$ in the DAPO objective function.

```bash
actor_rollout_ref.actor.clip_ratio_low=0.2  # Lower clip ratio bound, default value is 0.2
actor_rollout_ref.actor.clip_ratio_high=0.28 # Upper clip ratio bound, DAPO override; the verl default is 0.2
```

- **Dynamic sampling**
  With group filtering enabled, the v0.10.0 trainer discards prompt groups whose responses all have the same `acc` score. It draws more prompts until a training batch is full. `max_inflight_gen_batches` controls the number of train-batch-sized groups of prompts that can be in flight during synchronous sampling.

```text
algorithm.filter_groups.enable=True
algorithm.filter_groups.metric=acc
algorithm.filter_groups.max_inflight_gen_batches=1
```

- **Token-level Loss**
  Setting `loss_agg_mode` to `token-mean` means computing the average of the (policy gradient) loss across all tokens in all sequences within a batch.

```text
actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode}
# Note: "token-mean" is the default behavior.
```

- **Reward Model Overlong Response Penalty Configuration**
  Setting `overlong_buffer.enable` to `True` penalizes outputs whose length is too long but still within the hard context limit. Specifically, when the output length exceeds `max_response_length - overlong_buffer.len` and exceeds by 0 to `overlong_buffer.len` tokens, the penalty value increases linearly from `0` to `overlong_buffer.penalty_factor`.

```bash
+reward.reward_kwargs.max_resp_len=${max_response_length}
+reward.reward_kwargs.overlong_buffer_cfg.log=False
+reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} # Enable overlong buffer penalty, enable the penalty mechanism for overlong outputs
+reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}  # Buffer length, defines the buffer tokens, maximum penalty strength
+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor}   # Penalty factor, maximum penalty strength
```

The [Qwen3-VL FSDP launcher](https://github.com/verl-project/verl/blob/release/v0.10.0/examples/grpo_trainer/run_qwen3_vl_30b_a3b_fsdp.sh) runs the release trainer. The DAPO overrides are shown below.

## Hardware Requirements


This example uses two Atlas A3 nodes with eight visible NPUs per node.

## Installing the Base Environment

Use the A3 vLLM environment documented in the [Ascend installation guide](../../get_start/install_guidance.rst). Load CANN on every node before starting Ray. The release specifies these versions.

| Software | Release version |
| --- | --- |
| verl | `release/v0.10.0` |
| Python | 3.12 |
| CANN | 9.2.1 |
| torch | 2.10.0 |
| torch_npu | 2.10.0.post7 |
| triton-ascend | 3.6.0.post2 |
| vLLM / vLLM-Ascend | 0.30.0 |
| transformers | 5.14.1 |

```bash
cd verl
git checkout release/v0.10.0
```

## Model Training

### Dataset Preparation

The Geometry3k dataset is a geometry-specific dataset jointly developed by UCLA and Zhejiang University, primarily designed for Visual Question Answering (VQA) tasks. The dataset contains 3002 samples in total, constructed using both image and text modalities. The text modality covers various geometry problem descriptions, while images present the geometric figures from the problems as visual charts, including basic geometric shapes such as triangles, circles, and quadrilaterals, as well as positional, nesting, and intersection relationships between different figures. You can download the original dataset from Hugging Face: [Geometry3k ](https://huggingface.co/datasets/hiyouga/geometry3k)

```shell
# Download raw data and preprocess
export RAY_DATA_HOME="${RAY_DATA_HOME:-$HOME/verl}"
mkdir -p "$RAY_DATA_HOME/data/geo3k"
python examples/data_preprocess/geo3k.py --local_save_dir "$RAY_DATA_HOME/data/geo3k"
```

### Weight Download

Download the model weights from Hugging Face: [Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)

### jemalloc Installation

To ensure Ray processes can properly reclaim memory, install and enable the jemalloc library for memory management.

#### Ubuntu Operating System

Install jemalloc from the OS package repository (Note: requires Ubuntu version >= 20.04):

```shell
sudo apt install libjemalloc2
```

Before starting the task, execute the following command to import jemalloc through environment variables. First verify the file exists using **find /usr -name libjemalloc.so.2**:

```shell
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

#### OpenEuler Operating System

Package installs usually place the library under `/usr/lib64` on openEuler; a source install with `--prefix=/usr/local` uses `/usr/local/lib`. Locate the actual library using `ldconfig -p` (or set `JEMALLOC_PATH` explicitly) rather than using an Ubuntu architecture path. jemalloc is optional; the runner leaves it disabled until a valid library is selected.

Execute the following command to install jemalloc from the OS package repository

```shell
yum install jemalloc
```

If the above methods do not install correctly, you can build and install from source. Download the latest stable version from the jemalloc official website: https://github.com/jemalloc/jemalloc/releases/

```shell
tar -xvf jemalloc-{version}.tar.bz2
cd jemalloc-{version}
./configure --prefix=/usr/local
make
make install
cd ..
```

### Global Environment Variables

- To ensure Ray processes can properly reclaim memory, install and enable the jemalloc library for memory management. This helps manage memory better and avoids OOM during long-running tasks.

```bash
# Set the jemalloc environment variable according to the actual installation path, for example /usr/local/lib/libjemalloc.so.2 (verify the file exists using find /usr -name libjemalloc.so.2)
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

- Some models are optimized by vllm-ascend. However, in some cases, the optimized model may not be suitable. Setting this value to 0 disables the optimized model.

```bash
export USE_OPTIMIZED_MODEL=0
```

- Enable vLLM V1

```bash
export VLLM_USE_V1=1
```

- Fallback configuration for Ascend multi-card communication. Extends the connection timeout to avoid training startup failures due to slow connections in cluster environments.

```bash
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300}
```

- Controls whether vLLM enables NZ optimization on Ascend chips

```bash
export VLLM_ASCEND_ENABLE_NZ=0
```

### Launch Training

Place the Qwen3-VL weights and the preprocessed parquet files at the same paths on both nodes. Save the following block as `run_dapo.sh` in the verl repository root. It uses the v0.10.0 Qwen3-VL launcher with the DAPO reward manager, group filtering and asymmetric clipping.

```bash
export DEVICE=npu INFER_BACKEND=vllm
export RAY_DATA_HOME="${RAY_DATA_HOME:-$HOME/verl}"
export MODEL_PATH="${MODEL_PATH:-$RAY_DATA_HOME/models/Qwen3-VL-30B-A3B-Instruct}"
export TRAIN_FILE="$RAY_DATA_HOME/data/geo3k/train.parquet"
export TEST_FILE="$RAY_DATA_HOME/data/geo3k/test.parquet"
export NNODES=2 NDEVICES_PER_NODE=8 FSDP_SIZE=16
export TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=16 PPO_MICRO_BATCH_SIZE_PER_GPU=2
export ROLLOUT_N=8 SAVE_FREQ=20

bash examples/grpo_trainer/run_qwen3_vl_30b_a3b_fsdp.sh \
    trainer.device=npu \
    'trainer.logger=[console]' \
    reward.reward_manager.name=dapo \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.metric=acc \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean
```

Follow the [multi-node startup guide](multi-machine_task_startup_practice.rst). In its Ray startup script set `DEFAULT_SH=./run_dapo.sh`, `NNODES=2` and `NPUS_PER_NODE=8`. Set the head address and each node’s network interface before starting Ray. The head runs the training command once all 16 NPUs are registered.

Optional tuning from the original experiment: `CPU_AFFINITY_CONF=2` selects a torch_npu CPU-affinity policy, and `HCCL_OP_EXPANSION_MODE=AIV` selects Device Vector Core communication expansion. Check the torch_npu/CANN version and hardware support before using them. `HCCL_CONNECT_TIMEOUT` is in seconds: the original 5400-second (90-minute) value was a workload-specific override. Start with a shorter value such as 300 for diagnosis and increase only if initialization needs it.

## Optimization Reference

- **Enable Dynamic Batch Size**
  Dynamically adjusts the batch size based on the maximum total tokens per GPU (ppo_max_token_len_per_gpu)

```text
actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
```

- **Maximum Total Tokens per GPU**
  When `use_dynamic_bsz=True`, the maximum number of tokens a single GPU can process in a micro-batch

```text
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
```

- **Micro-batch Size per GPU**
  When `use_dynamic_bsz=True`, this value is not used; the framework derives the number of micro-batches from `ppo_max_token_len_per_gpu`

```text
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
```

- **Enable FSDP2 Framework**
  "Shard model parameters, gradients, and optimizer states across different GPUs" to avoid OOM from loading the full model on a single card.

```text
# Enable FSDP2 framework
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.ref.strategy=fsdp2
critic.strategy=fsdp2

# FSDP2 only: reshards after forward pass to reduce memory usage.
actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
# FSDP2 only: whether to reshard after model forward pass to save memory.
actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
```

- **Enable Expert Parallel Configuration**
  Specifies how many GPUs are used to compute different expert networks in parallel.

```text
# Expert parallel configuration for MoE architecture Actor model
actor_rollout_ref.rollout.expert_parallel_size=8
```

