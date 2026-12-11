# NPU Qwen3-32B GSPO Optimization Practice

Last updated: 11/19/2026.

The original experiment used verl commit `9d05508f5e3bd8ecb70cf94ab10dc087b57a716d`. Treat that as the historical reproduction revision; it is not the revision of every current image. The script linked below is the current source example, whose dependencies must be checked against the installation guide.

The training script for this practice: [run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh) (`examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh`).

## Algorithm Adaptation

GSPO elevates the optimization granularity from the **token level** to the **sequence level**, avoiding the **sharp variance increase** that GRPO encounters and which leads to training instability. This increases training stability and also improves the convergence speed to some extent.

To successfully invoke the GSPO algorithm in the verl repository, the following configuration is required

```text
# Core algorithm configuration  
algorithm.adv_estimator=grpo # Use GRPO advantage estimator
algorithm.use_kl_in_reward=False # Do not add KL penalty to reward
# GSPO policy loss mode  
actor_rollout_ref.actor.policy_loss.loss_mode=gspo # Enable GSPO policy loss
# Minimal clipping range (GSPO feature)  
actor_rollout_ref.actor.clip_ratio_low=0.0003 # Lower clip bound, paper recommended value
actor_rollout_ref.actor.clip_ratio_high=0.0004 # Upper clip bound, paper recommended value
# KL configuration (GSPO does not use KL loss)  
actor_rollout_ref.actor.use_kl_loss=False # Disable KL loss
actor_rollout_ref.actor.kl_loss_coef=0.0 # Set KL loss coefficient to 0
# Sequence-level loss aggregation mode (GSPO core)  
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean # Sequence-level mean, recommended by GSPO paper
# Batch configuration  
actor_rollout_ref.rollout.n=16 # Generate 16 responses per prompt (group sampling)
```

The entry function is typically `verl.trainer.main_ppo`. For a complete runnable example, see [run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh).

## Base Environment

Currently, Atlas A3 training products are supported. Completing this best practice requires 4 systems from the Atlas A3 training products range.

### Install Base Environment

The table below records the dependency combination used for the original measurements. It is not the package inventory of every container, and it does not assert compatibility with arbitrary newer versions. To reproduce those measurements, use the matching source revision and full dependency set. For a current checkout, follow the [Ascend installation guide](../../get_start/install_guidance.rst) and revalidate the example. Keep torch and torch_npu builds matched; vLLM-Ascend is a separate package and is not supplied by triton-ascend. Source CANN in the actual training container before starting Python/Ray.

| software      | version                                                    |
| ------------- | ---------------------------------------------------------- |
| Python        | 3.11                                                       |
| CANN          | ==9.0.0.B160 (CANN900B160)                                 |
| torch         | ==2.9.0                                                    |
| torch_npu     | ==2.9.0                                                    |
| triton_ascend | ==3.2.1                                                    |
| verl          | main                                                       |
| vllm          | v0.18.0                                                    |
| vllm-ascend   | v0.18.0                                                    |
| transformers  | 5.3.0                                                      |


```bash
cd verl
git rev-parse --short HEAD
# Specify the corresponding recipe version
git submodule update --init --recursive recipe
```

### Obtain Weights

Download the model weights from Hugging Face: [Qwen/Qwen3-32B · Hugging Face](https://huggingface.co/Qwen/Qwen3-32B)

### Dataset Preparation

```bash
# Download the math-17k dataset
git clone https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k

# Download the AIME_2024 test dataset
git clone https://huggingface.co/datasets/Maxwell-Jia/AIME_2024
```

Place the cloned files where the training script expects them: copy `DAPO-Math-17k/data/dapo-math-17k.parquet` and `AIME_2024/aime_2024_problems.parquet` to `${RAY_DATA_HOME}/dataset/` (default `${HOME}/verl/dataset`) and rename them to `dapo-math-17k.parquet` and `aime-2024.parquet`, or export `TRAIN_FILE`/`TEST_FILE` to the actual paths.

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

Before starting the task, execute the following command to import jemalloc through environment variables:

```shell
# Set the environment variable according to the actual installation path, for example /usr/local/lib/libjemalloc.so.2 (verify the file exists using find /usr -name libjemalloc.so.2)
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

### Multi-Node Task Startup

Follow the [multi-node startup guide](multi-machine_task_startup_practice.rst) to load CANN and set the actual `MASTER_ADDR`, local `SOCKET_IFNAME` and `NPUS_PER_NODE` on every node. The original experiment used 4 nodes with 16 logical NPUs each; other hardware needs matching parallelism and batch settings. `trainer.n_gpus_per_node` is the shared accelerator-count option and also applies to NPUs.

Save the startup code block in that guide as `ray_start.sh` in the repository root before running the commands below.

```bash
export DEFAULT_SH=examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh
export NNODES=4
: "${MASTER_ADDR:?Set the actual head node IPv4 address}"
: "${SOCKET_IFNAME:?Set the local communication interface}"
: "${NPUS_PER_NODE:?Set the visible logical NPU count}"
bash ray_start.sh
```

## Performance Tuning

Optimization covers four aspects: training, inference, scheduling, and others.

### Training

#### Dynamic bsz

```bash
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
export SP_SIZE=${SP_SIZE:-4}
export ppo_max_token_len_per_gpu=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) / SP_SIZE))
```

`ppo_max_token_len_per_gpu` is written to `actor_rollout_ref.actor.ppo_max_token_len_per_gpu`, `actor_rollout_ref.ref.log_prob_max_token_len_per_gpu`, and `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` (lines 95/113/128 in `run_qwen3_32b_fsdp.sh`).

**This optimization mainly adjusts `ppo_max_token_len_per_gpu`. Note that setting it too large will cause OOM.**

**It controls the maximum number of tokens processed per GPU in dynamic batch size mode**, for both the Actor PPO update (forward + backward pass) and the Reference policy/Rollout log-probability computation.

### Inference

#### ACLgraph+FULL_DECODE_ONLY

Optimization for inference operator dispatch, providing an average performance gain of about `15%~20%`.

First, let's look at enabling only **ACLgraph**, as follows:

```text
# Enable ACLgraph+FULL_DECODE_ONLY (Note: when set to False, TASK_QUEUE_ENABLE must be set to 1, otherwise an error will occur)
actor_rollout_ref.rollout.enforce_eager=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes='[8,16,32,64,128]'
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode='FULL_DECODE_ONLY'
```

After `FULL_DECODE_ONLY` is successfully enabled, the following output appears:

![FULL_DECODE_ONLY result](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_acl_graph.png)

**`cudagraph_capture_sizes` Parameter Setting Guide**

The values set in cudagraph_capture_sizes correspond to batch sizes. Here, the batch size is not the batch size corresponding to the DP domain in the configuration, but rather the batch size relative to vLLM, measured in **tokens**.

The default generated algorithm is as follows, for reference:

![cudagraph_capture_sizes](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_set_cudagraph_sizes.png)

##### Inference Backend Switching

Usage: `export VLLM_ATTENTION_BACKEND=XFORMERS`

![VLLM_ATTENTION_BACKEND](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_vllm_attn_backend.png)

Note: Some backends are not supported in older vllm-ascend versions.

##### Enable vLLM v1

Usage: `export VLLM_USE_V1=1`

Can be kept on permanently; it generally provides positive gains.

### Scheduling

#### AIV

To enable: set `export HCCL_OP_EXPANSION_MODE="AIV"`

The HCCL_OP_EXPANSION_MODE environment variable configures where communication algorithm orchestration is expanded. Supported values are:

- AI_CPU: The communication algorithm orchestration is expanded on the AI CPU compute unit on the device side.
- AIV: The communication algorithm orchestration is expanded on the Vector Core compute unit on the device side.
- HOST: The communication algorithm orchestration is expanded on the host-side CPU. The device side automatically selects the appropriate scheduler based on the hardware model.
- HOST_TS: The communication algorithm orchestration is expanded on the host-side CPU. The host dispatches tasks to the device's Task Scheduler, which then schedules and executes the tasks.

The following describes two expansion mechanisms:

##### HOST Expansion

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/en/figures/ascend_task_queue1.png" alt="image-20260113194257095" style="zoom:50%;" />

- The software stack runs on the host CPU, expanding communication algorithms into individual tasks.
- Each task calls the runtime interface and is dispatched to the device's rtsqueue.
- STARS fetches tasks sequentially from the rtsqueue.
- Calls SDMA and RDMA engines respectively based on task type.
  **Single operator bottleneck**: hostbound, each task submission takes 2~5us. A communication operator has hundreds of tasks. In single-operator scenarios, tasks are not cached on the device; each is executed as it is dispatched.

##### AICPU Mechanism Expansion

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/en/figures/ascend_task_queue3.png" alt="image-20260113194333218" style="zoom:50%;" />

- The host side does not dispatch individual tasks. Instead, it treats communication operators as kernels and places them on the communication operator kernel queue.
- STARS schedules kernels from the kernel queue stream and places them on the AiCPU for execution.
- AICPU calls the function (kernel), uses a thread to execute the kernel function, expands communication tasks within the function, places tasks on the rtsqueue, and STARS invokes them.
- Reduces host-aicpu interactions from hundreds to one.
- Task submission occurs on AICPU, with partial merging of submissions.

#### TASK_QUEUE_ENABLE

**Usage:** `export TASK_QUEUE_ENABLE=1`

TASK_QUEUE_ENABLE: dispatch optimization. Set to 1 for graph mode (that is, when graph mode is enabled, set this to 1), and 2 for non-graph mode. This practice enables ACLgraph (graph mode), so use 1; use 2 only in non-graph mode.

Schematic diagram:

![ascend task queue](https://raw.githubusercontent.com/wucong25/verl-data/main/en/figures/ascend_task_queue2.png)

##### CPU Affinity Optimization

**Usage:** `export CPU_AFFINITY_CONF=1`

For detailed setting principles, see: https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/environment_variable_reference/CPU_AFFINITY_CONF.md

### Others

The following summarizes tuning configurations for several global environment variables. Since these parameters often provide positive gains in both training and inference phases, and there are currently insufficient fine-grained ablation experiments to strictly distinguish their respective contributions to training or inference, they are grouped here for continued monitoring and further analysis.

#### Enable jemalloc

Usage (note: jemalloc library must be installed first): `JEMALLOC_PATH` + the checked `LD_PRELOAD` setup above

#### Multi-Stream Reuse

Optimization in terms of memory.

To enable: `export MULTI_STREAM_MEMORY_REUSE=1`

Principle introduction: https://www.hiascend.com/document/detail/en/Pytorch/latest/devguide/fwfeatures/docs/en/framework_feature_guide_pytorch/multistream_memory_reuse.md

#### VLLM_ASCEND_ENABLE_FLASHCOMM

Usage: `export VLLM_ASCEND_ENABLE_FLASHCOMM=1`

Enables FLASHCOMM high-speed communication optimization technology specific to Ascend NPU.

Reference: https://vllm-ascend.readthedocs.io/en/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE

Usage: `export VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE=1`

Enables dense computation optimization for large model inference on Ascend NPU.

Reference: https://vllm-ascend.readthedocs.io/en/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_PREFETCH_MLP

Usage: `export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1`

Enables the weight prefetch mechanism for MLP layers.

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/en/figures/ascend_prefetch.png" alt="image-20251124173132677" style="zoom:50%;" />

### verl Framework Parameter Settings

The following are memory-related settings (note: the optimizations here will more or less lead to some degradation in throughput):

```text
# Gradient Checkpointing
# Purpose: Saves memory by recomputing activations, trading computation for memory. It does not save intermediate activations during forward pass and recomputes them during backward pass, which can significantly reduce memory usage and allow larger batch sizes.
actor_rollout_ref.model.enable_gradient_checkpointing=True # Parameter Offload
# Purpose: Offloads model parameters to CPU memory and loads them back to GPU during training.
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.ref.fsdp_config.param_offload=True # Optimizer Offload
# Purpose: Offloads optimizer states (for example, Adam momentum) to CPU. Optimizer states typically occupy a large amount of memory (for Adam, 8 extra bytes per parameter); offloading saves memory.
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True # Free Cache Engine
# Purpose: Releases the inference engine's KV cache and weights during the training phase. This is the core optimization of 3D-HybridEngine, allowing inference and training to alternate on the same GPU, significantly reducing memory requirements.
actor_rollout_ref.rollout.free_cache_engine=True #  Entropy Computation Optimization
# entropy_checkpointing: Enables recomputation for entropy computation during training, reducing peak memory
# entropy_from_logits_with_chunking: Processes logits tensors in chunks (for example, 2048 tokens per group) to avoid loading the entire [bsz*seq_len, vocab] tensor at once
actor_rollout_ref.actor.entropy_checkpointing=True
actor_rollout_ref.ref.entropy_checkpointing=True
actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
actor_rollout_ref.ref.entropy_from_logits_with_chunking=True # Inference Engine Memory Configuration
# gpu_memory_utilization: Controls the proportion of GPU memory used by vLLM (0.90 = 90%)
# enforce_eager=False: Enables CUDA graphs to accelerate inference, but uses additional memory
actor_rollout_ref.rollout.gpu_memory_utilization=0.90
actor_rollout_ref.rollout.enforce_eager=False
```

## NPU Tuning Reference Articles

Environment variables: [Environment Variable List - TorchNPU - Ascend Community](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/environment_variable_reference/env_variable_list.md)

Community performance tuning tutorial: [Model Performance Tuning - TorchNPU - Ascend Community](https://www.hiascend.com/document/detail/en/ModelZoo/traditional_model_train/PyTorch/docs/en/performance_tuning/performance_overview.md)
