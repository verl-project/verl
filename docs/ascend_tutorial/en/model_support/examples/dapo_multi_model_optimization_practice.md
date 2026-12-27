# DAPO Model Optimization Practice

## DAPO Introduction

Last updated: 11/19/2026.

For the DAPO paper, refer to [DAPO](https://arxiv.org/pdf/2503.14476), which includes the following key technologies.

* **Clip-Higher**: Promotes system diversity and avoids entropy collapse by clipping the upper bound of the importance sampling ratio.
* **Dynamic Sampling**: Improves training efficiency and stability. DAPO proposes a dynamic sampling strategy that filters out prompt groups with accuracy equal to 1 or 0, maintaining a consistent number of prompts with valid gradients across batches.
* **Token-level Policy Gradient Loss**: Is crucial in long chain-of-thought reinforcement learning (long-CoT RL) scenarios.
* **Overlong Reward Shaping**: Reduces reward noise and stabilizes training.

In verl, you can configure the following settings to run the DAPO algorithm.

- **The reward model management strategy is DAPO**
  In the DAPO algorithm, you must configure it as DAPO.

```bash
reward.reward_manager.name=dapo
```

- **Clip-Higher higher clipping**
  `clip_ratio_low` and `clip_ratio_high` specify $\varepsilon_{\text {low }}$ and $\varepsilon_{\text {high }}$ in the DAPO objective function.

```bash
actor_rollout_ref.actor.clip_ratio_low=0.2  # Lower bound of the clipping ratio. The default value is 0.2.
actor_rollout_ref.actor.clip_ratio_high=0.28 # Upper bound of the clipping ratio. Overridden by DAPO. The default value in verl is 0.2.
```

- **Related configurations for dynamic sampling**
  Setting `filter_groups.enable` to `True` filters out groups with identical `metric` outputs. For example, for the `acc` metric, it filters out groups where the accuracy is all 1s or all 0s.
  The trainer uses `gen_batch_size` for repeated sampling until enough qualifying groups are generated or the upper limit specified by `max_num_gen_batches` is reached.

```text
data.gen_batch_size=${gen_prompt_bsz}
algorithm.filter_groups.enable=${enable_filter_groups} # Dynamic sampling switch
algorithm.filter_groups.metric=${filter_groups_metric} # Use accuracy as the filter criterion
algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} # Maximum number of generation batches, maximum number of times to repeatedly generate data
```

- **Token-level Loss**
  Setting `loss_agg_mode` to `token-mean` means calculating the average of the (policy gradient) loss across all tokens in all sequences within a batch.

```text
actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode}
# Note: "token-mean" is the default behavior.
```

- **Reward model penalty configuration for overly long responses**
  Setting `reward.reward_kwargs.overlong_buffer_cfg.enable` to `True` penalizes outputs that are too long but still do not exceed the hard context limit. Specifically, when the output length exceeds `max_response_length - reward.reward_kwargs.overlong_buffer_cfg.len` by `0` to `reward.reward_kwargs.overlong_buffer_cfg.len` tokens, the penalty value linearly increases from `0` to `reward.reward_kwargs.overlong_buffer_cfg.penalty_factor`.

```bash
+reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} # Enable the overlong buffer penalty; enable the penalty mechanism for overlong outputs
+reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}  # Buffer length; defines the number of tokens in the buffer
+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor}   # Penalty factor; maximum penalty strength
```

For the code related to the relevant parameters, refer to [Recipe: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)](https://github.com/verl-project/verl-recipe/blob/main/dapo/README.md).

## Hardware Requirements


Currently, Atlas A3 training products are supported. This best practice requires 1 head node and 1 worker node, totaling 2 Atlas A3 training products (for single-node verification, set NNODES=1 accordingly). For key software versions, refer to [Ascend Quick Start Guide](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/en/get_start/quick_start.rst).


## Installing the Base Environment

The following table records the dependency combination of the original experiment. It is not a package list for any container, nor does it guarantee compatibility with any new versions. To reproduce the experiment, you must use the matching source code version and the complete set of dependencies. When running the current checkout, set up and re-verify the environment according to the [Ascend Installation Guide](../../get_start/install_guidance.rst). The torch and torch_npu versions must match. vLLM-Ascend is a separate package and cannot be replaced by triton-ascend. Before starting Python/Ray, you must load CANN in the actual training container.

| software      | version                                                    |
| ------------- | ---------------------------------------------------------- |
| Python        | 3.11                                                       |
| CANN          | ==9.0.0.B160 (CANN900B160)                                 |
| torch         | ==2.9.0                                                    |
| torch_npu     | ==2.9.0.post2                                              |
| triton_ascend | ==3.2.1                                                    |
| verl          | main                                                       |
| vllm          | v0.18.0                                                    |
| vllm-ascend   | v0.18.0                                                    |
| transformers  | 5.3.0                                                      |

In this practice, we reproduce the results on the main branch of verl. If you need to pin a version, check out the specific commit ID. Note: Iterative refactoring on the main branch might cause patch issues. If you need a stable version, switch to `release/v0.8.0`.

```bash
cd verl
git checkout main
# Specify the corresponding recipe version
git submodule update --init --recursive recipe
# Keep the recipe commit locked by the submodule (paired with verl main); if you must use recipe main, check out the matching verl commit according to recipe/dapo/REQUIRED_VERL.txt
```

## Model Training

### Dataset Preparation

The Geometry3k dataset is a geometry-specific dataset jointly developed by the University of California, Los Angeles and Zhejiang University. It primarily focuses on research and model training for visual question answering (VQA) tasks. The dataset contains 3002 samples built using image and text modalities. The text modality covers various geometric problem descriptions. The image modality presents geometric figure information from the problems through visual charts, including basic shapes such as triangles, circles, and quadrilaterals. The charts also show relationships between different figures, such as position, nesting, and intersection. You can download the corresponding original dataset from the Hugging Face library: [Geometry3k ](https://huggingface.co/datasets/hiyouga/geometry3k)

```shell
# Download the raw data and preprocess it
python ./examples/data_preprocess/geo3k.py --local_save_dir=./data/geo3k
```

### Weight Download

Download the corresponding model weights from the Hugging Face repository: [Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/tree/main)

### jemalloc installation

To ensure that Ray processes can properly reclaim memory, install and enable the jemalloc library for memory management.

#### Ubuntu operating system

Install jemalloc from the operating system source (Note: requires Ubuntu version >= 20.04):

```shell
sudo apt install libjemalloc2
```

Before starting the task, run the following command to import jemalloc using an environment variable. First, confirm whether the file exists by running **find /usr -name libjemalloc.so.2**:

```shell
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

#### OpenEuler operating system

openEuler package installations are typically located in `/usr/lib64`, and source installations using `--prefix=/usr/local` are located in `/usr/local/lib`. Use `ldconfig -p` to find the actual library, or explicitly set `JEMALLOC_PATH`. Do not directly use the Ubuntu architecture path. jemalloc is an optional configuration, but the recipe training script unconditionally exports `LD_PRELOAD=/usr/local/lib/libjemalloc.so.2`. Enable it only after selecting a valid library.

Run the following command to install jemalloc from the operating system source.

```shell
yum install jemalloc
```

Libraries installed by yum are typically located at `/usr/lib64/libjemalloc.so.2`; however, the `run_dapo_qwen3_vl_30b_fsdp2_npu.sh` script in the recipe unconditionally exports `LD_PRELOAD=/usr/local/lib/libjemalloc.so.2`. When using the yum route, you must link or copy the library to `/usr/local/lib`, or modify the path in the script; otherwise, the preload is ignored.

If the preceding method fails, you can install it by compiling the source code. Go to the official jemalloc website to download the latest stable version. Official website: https://github.com/jemalloc/jemalloc/releases/

```shell
tar -xvf jemalloc-{version}.tar.bz2
cd jemalloc-{version}
./configure --prefix=/usr/local
make
make install
cd ..
```

### Importing Global Variables

- To ensure that the Ray process can properly reclaim memory, install and enable the jemalloc library for memory management. This provides better memory management and prevents out-of-memory (OOM) errors during long-running processes.

```bash
# Set the jemalloc environment variable based on the actual installation path: for yum installation, it is typically /usr/lib64/libjemalloc.so.2; for source compilation with --prefix=/usr/local, it is /usr/local/lib/libjemalloc.so.2. You can verify this by running find /usr -name libjemalloc.so.2
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

- Some models are optimized using vllm ascend. However, in some cases, the optimized models may not be applicable. In this case, set this value to 0 to disable the optimized models.

```bash
export USE_OPTIMIZED_MODEL=0
```

- Enable vLLM V1

```bash
export VLLM_USE_V1=1
```

- This is the fallback configuration for Ascend multi-device communication. It explicitly unifies the connection timeout (in seconds) to avoid startup failures caused by inconsistent values across nodes in a cluster environment. The default HCCL connection timeout is 120 seconds. The example value of 300 is greater than this default value. Increase this value when initialization is slow, and decrease it for troubleshooting.

```bash
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300}
```

- Controls whether to enable NZ optimization for vLLM on the Ascend chip.

```bash
export VLLM_ASCEND_ENABLE_NZ=0
```

### Training
```text
# Model Weights Paths
export MODEL_PATH=hf_weights/Qwen3-VL-30B-A3B-Instruct
export RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
export CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name:-DAPO}/${exp_name:-DAPO-Qwen3-vl-30B}"}

# File System Paths
export TRAIN_FILE=$RAY_DATA_HOME/data/geo3k/train.parquet
export TEST_FILE=$RAY_DATA_HOME/data/geo3k/test.parquet

# Save frequency. -1 means do not save by default. If you need to perform evaluation, modify this parameter.
# Pass trainer.save_freq=-1 as a Hydra override for the training script. Do not put it in the shell variable block.
```

### Start training

First, load CANN on each node according to the [multi-machine task startup guide](multi-machine_task_startup_practice.rst). Set the actual `MASTER_ADDR`, local `SOCKET_IFNAME`, and `NPUS_PER_NODE`. The original experiment used 2 nodes, with 16 logical NPUs per node. If you use other hardware, adjust the parallelism and batch configurations accordingly. `trainer.n_gpus_per_node` is the device count parameter shared by GPUs and NPUs.

Before running the following commands, save the startup code block from this guide as `ray_start.sh` in the root directory of the repository.

```bash
export DEFAULT_SH=recipe/dapo/run_dapo_qwen3_vl_30b_fsdp2_npu.sh
export NNODES=2
: "${MASTER_ADDR:?Set the actual head node IPv4 address}"
: "${SOCKET_IFNAME:?Set the local communication interface}"
: "${NPUS_PER_NODE:?Set the visible logical NPU count}"
bash ray_start.sh
```

For single-node tasks, set `NNODES=1` and use the head launch and check process from the document examples. First, initialize the `recipe` submodule and modify the model, data, and parallel parameters in the recipe. `export MODEL_PATH=hf_weights/Qwen3-VL-30B-A3B-Instruct` is an example local path for the **VL** model and cannot point to the Qwen3-30B-A3B text model. Download or copy the correct model, and point `TRAIN_FILE` and `TEST_FILE` to the parquet files generated by the preprocessing described above.

Among the optional tuning parameters of the original experiment, `CPU_AFFINITY_CONF=2` selects the CPU affinity policy for torch_npu, and `HCCL_OP_EXPANSION_MODE=AIV` selects the Device Vector Core communication expansion mode. You need to verify the torch_npu/CANN version and hardware support. The unit of `HCCL_CONNECT_TIMEOUT` is seconds. The original value of 5400 seconds (90 minutes) is only an override value for specific tasks. For troubleshooting, first use a shorter value such as 300 seconds, and then increase it based on the actual initialization time.

## Optimization Reference

- **Enable dynamic batch size**
  Dynamically adjusts the batch size based on the maximum total tokens per GPU (ppo_max_token_len_per_gpu)

```text
actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
```

- **The maximum total number of tokens a single GPU can process**
  When `use_dynamic_bsz=True`, the maximum number of tokens a single GPU can process in a micro-batch.

```text
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
```

- **Microbatch size per GPU**
  When `use_dynamic_bsz=True`, the framework uses this value as the initial batch size, and then adjusts it up or down based on `ppo_max_token_len_per_gpu`.

```text
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
```

- **Enable the FSDP2 framework**
  "Shard model parameters, gradients, and optimizer states across different GPUs" to avoid device memory overflow caused by loading the full model on a single device.

```text
# Enable the FSDP2 framework
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.ref.strategy=fsdp2
critic.strategy=fsdp2

# Only for FSDP2: Reshard after forward propagation to reduce memory usage.
actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
# Only for FSDP2: Whether to reshard after model forward propagation to save memory.
actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
```

- **Enable expert parallelism configuration**
  Specify how many GPUs are used to compute different expert networks in parallel.

```text
# Expert parallelism configuration for the Actor model in MoE architecture
actor_rollout_ref.rollout.expert_parallel_size=8
```


