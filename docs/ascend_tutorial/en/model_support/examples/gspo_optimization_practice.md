# NPU Qwen3-32B GSPO Optimization Practice

Last updated: 11/19/2026.

The original experiment used verl commit `9d05508f5e3bd8ecb70cf94ab10dc087b57a716d`. This value is a historical version used for reproduction and does not represent any current image version. The link below points to the current source code sample. Check its dependencies against the installation guide.

The training script for this practice is: [run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh) (`examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh`).

## Algorithm Adaptation

By increasing the optimization granularity from the **token level** to the **sequence level**, GSPO avoids the **sharp increase in variance** that GRPO encounters, which causes training instability. This increases training stability. The algorithm also improves the convergence speed to a certain extent.

To successfully invoke the GSPO algorithm in the verl repository, you need to perform the following required configurations

```text
# Core algorithm configuration  
algorithm.adv_estimator=grpo # Use the GRPO advantage estimator
# GSPO policy loss mode  
actor_rollout_ref.actor.policy_loss.loss_mode=gspo # Enable GSPO policy loss
# Minimal clipping range (GSPO feature)  
actor_rollout_ref.actor.clip_ratio_low=0.0003 # Clipping lower bound, recommended value from the paper
actor_rollout_ref.actor.clip_ratio_high=0.0004 # Clipping upper bound, recommended value from the paper
# KL configuration (GSPO does not use KL loss)  
actor_rollout_ref.actor.use_kl_loss=False # Disable KL loss
actor_rollout_ref.actor.kl_loss_coef=0.0 # Set the KL loss coefficient to 0
# Sequence-level loss aggregation mode (GSPO core)  
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean # Sequence-level mean, recommended by the GSPO paper
# Batch configuration  
actor_rollout_ref.rollout.n=16 # Generate 16 responses per prompt (group sampling)
```

Generally, select `verl.trainer.main_ppo` as the entry function. For a complete runnable sample, see [run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh).

## Base Environment

Currently, Atlas A3 training products are supported. You need 4 Atlas A3 training products to complete this best practice.

### Install the basic environment

The following table records the dependency combination of the original experiment. It is not a package list for any arbitrary container, nor does it guarantee compatibility with any new version. To reproduce the experiment, use the matching source code version and the complete set of dependencies. When running the current checkout, set up and re-verify according to the [Ascend installation guide](../../get_start/install_guidance.rst). torch and torch_npu must match. vLLM-Ascend is a separate package and cannot be replaced by triton-ascend. Before starting Python/Ray, load CANN in the actual training container.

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

### Obtaining Weights

Download the corresponding model weights from the Hugging Face repository: [Qwen/Qwen3-32B · Hugging Face](https://huggingface.co/Qwen/Qwen3-32B)

### Dataset Preparation

```bash
# Download the math-17k dataset
git clone https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k

# Download the AIME_2024 test dataset
git clone https://huggingface.co/datasets/Maxwell-Jia/AIME_2024
```

After downloading, copy and rename the parquet files from the dataset repository to the default paths read by the training script: `${RAY_DATA_HOME}/dataset/dapo-math-17k.parquet` and `${RAY_DATA_HOME}/dataset/aime-2024.parquet`. The `RAY_DATA_HOME` variable defaults to `${HOME}/verl`. Alternatively, explicitly export `TRAIN_FILE` and `TEST_FILE` to point to the actual files.

### jemalloc Installation

To ensure that Ray processes can properly reclaim memory, it is recommended to install and enable the jemalloc library for memory management. This optimization is an optional configuration and is disabled by default in the training script. Enable it after selecting a valid library. For details, see the OpenEuler section.

#### Ubuntu operating system

Install jemalloc through the operating system source (Note: this requires Ubuntu version >= 20.04):

```shell
sudo apt install libjemalloc2
```

Before starting the task, execute the following command to import jemalloc through environment variables. First, confirm whether the file exists using **find /usr -name libjemalloc.so.2**:

```shell
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

#### OpenEuler operating system

openEuler package installations are typically located in `/usr/lib64`, and source installations using `--prefix=/usr/local` are located in `/usr/local/lib`. Find the actual library using `ldconfig -p`, or explicitly set `JEMALLOC_PATH`. You cannot directly use the Ubuntu architecture path. jemalloc is an optional configuration. The training script keeps it disabled by default. Enable it after selecting a valid library.

Run the following command to install jemalloc using the operating system source.

```shell
yum install jemalloc
```

If the preceding method does not install properly, you can install it by compiling the source code. Go to the jemalloc official website to download the latest stable version. The official website address is: https://github.com/jemalloc/jemalloc/releases/

```shell
tar -xvf jemalloc-{version}.tar.bz2
cd jemalloc-{version}
./configure --prefix=/usr/local
make
make install
cd ..
```

Before starting the task, run the following command to import jemalloc using environment variables:

```shell
# Set the environment variable based on the actual installation path. For example, if the installation path is /usr/local/lib/libjemalloc.so.2, you can set the environment variable using the following command (you can run find /usr -name libjemalloc.so.2 to check whether the file exists)
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

### Launching multi-node tasks

First, follow the [multi-machine task startup guide](multi-machine_task_startup_practice.rst) to load CANN on each node. Then, set the actual `MASTER_ADDR`, local `SOCKET_IFNAME`, and `NPUS_PER_NODE`. The original experiment uses 4 nodes, with 16 logical NPUs per node. If you use other hardware, adjust the parallelism and batch configurations accordingly. `trainer.n_gpus_per_node` is the device count parameter shared by GPUs and NPUs.

Before running the following command, save the startup code block from this guide as `ray_start.sh` in the repository root directory.

```bash
export DEFAULT_SH=examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh
export NNODES=4
: "${MASTER_ADDR:?Set the actual head node IPv4 address}"
: "${SOCKET_IFNAME:?Set the local communication interface}"
: "${NPUS_PER_NODE:?Set the visible logical NPU count}"
bash ray_start.sh
```

## Performance Tuning

Optimization starts from four aspects: training, inference, scheduling, and others.

### Training

#### Dynamic bsz

```bash
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
SP_SIZE=${SP_SIZE:-4}
seq_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
ppo_max_token_len_per_gpu=$((seq_len / SP_SIZE))
```

`ppo_max_token_len_per_gpu` simultaneously writes to `actor_rollout_ref.actor.ppo_max_token_len_per_gpu`, `actor_rollout_ref.ref.log_prob_max_token_len_per_gpu`, and `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu` (lines 95/113/128 in `run_qwen3_32b_fsdp.sh`).

**This optimization mainly adjusts the above `ppo_max_token_len_per_gpu`. However, note that setting this value too high causes an OOM.**

**This value controls the maximum number of tokens processed by each GPU in dynamic batch size mode**. It also applies to the Actor PPO update (forward + backward propagation) and the log probability calculation of the Reference policy/Rollout.

### Inference

#### ACLgraph+FULL_DECODE_ONLY

Optimizing inference operator dispatch provides an average performance gain of around `15%~20%`.

First, review the configuration for enabling **ACLgraph** and applying **FULL_DECODE_ONLY**, as follows:

```text
# Enable ACLgraph+FULL_DECODE_ONLY (Note: When this parameter is set to False, TASK_QUEUE_ENABLE must be set to 1, otherwise an error occurs)
actor_rollout_ref.rollout.enforce_eager=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes='[8,16,32,64,128]'
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode='FULL_DECODE_ONLY'
```

After you successfully enable `FULL_DECODE_ONLY`, the following output appears:

![FULL_DECODE_ONLY result](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_acl_graph.png)

**`cudagraph_capture_sizes` parameter configuration guide**

The value set in cudagraph_capture_sizes corresponds to the batch size. This batch size is not the batch size corresponding to the DP domain in the configuration. This is the batch size relative to vllm, and the unit is **token**.

The algorithm generated by default is as follows for your reference.

![cudagraph_capture_sizes](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_set_cudagraph_sizes.png)

##### Switching the inference backend

Starting from vllm v0.18.0, the `VLLM_ATTENTION_BACKEND` environment variable is no longer available, and the upstream project has removed the XFORMERS attention backend. To switch the inference backend, use the `--attention-backend` value supported by vLLM instead. If you need to continue using `export VLLM_ATTENTION_BACKEND=XFORMERS`, it only applies to older versions of vllm/vllm-ascend.

![VLLM_ATTENTION_BACKEND](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_vllm_attn_backend.png)

Note: Some backends are not supported in older versions of vllm-ascend.

##### Enabling the vllm v1 version

Usage: `export VLLM_USE_V1=1` (applicable only to old versions of vllm-ascend < v0.9.2rc1; since vllm v0.18.0, V1 is enabled by default, and this environment variable has been removed from the source code)

You can keep it enabled, as it generally provides positive gains.

### Scheduling

#### AIV

To enable: Set `export HCCL_OP_EXPANSION_MODE="AIV"`

The HCCL_OP_EXPANSION_MODE environment variable configures the orchestration expansion location for communication algorithms. The supported values are as follows:

- AI_CPU: Indicates that the communication algorithm is orchestrated and expanded on the AI CPU compute unit on the Device side.
- AIV: Indicates that the communication algorithm is orchestrated and expanded on the Vector Core compute unit on the Device side.
- HOST: Indicates that the communication algorithm is orchestrated and expanded on the Host CPU. The Device side automatically selects the corresponding scheduler based on the hardware model.
- HOST_TS: Indicates that the communication algorithm is orchestrated and expanded on the Host CPU. The Host sends tasks to the Device Task Scheduler, and the Device Task Scheduler schedules and executes the tasks.

The following introduces two expansion mechanisms

##### HOST expansion

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue1.png" alt="image-20260113194257095" style="zoom:50%;" />

- The software stack runs on the host CPU, and the communication algorithm expands into individual tasks.
- Each task calls the runtime interface and is delivered to the rtsqueue on the device.
- STARS sequentially fetches tasks from the rtsqueue.
- It calls the SDMA and RDMA engines respectively based on the task type.
  **Single operator bottleneck**: The hostbound submission of each task takes 2 to 5 microseconds. A communication operator contains hundreds of tasks. In a single operator scenario, tasks are not cached on the device, and each task is submitted and executed one by one.

##### AICPU Mechanism Elaboration

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue3.png" alt="image-20260113194333218" style="zoom:50%;" />

- Instead of issuing tasks one by one, the host treats communication operators as kernels and places them in the communication operator kernel queue.
- STARS schedules the kernels on the kernel queue stream and puts them on the AiCPU for execution.
- AICPU calls the function (kernel) and executes it using a thread. It expands the communication task, places it on the rtsqueue, and STARS calls it.
- This reduces the interaction between the host and AICPU from hundreds of times to once.
- Tasks are submitted on the AICPU, and some submissions are merged.

#### TASK_QUEUE_ENABLE

**Usage:** `export TASK_QUEUE_ENABLE=1`

TASK_QUEUE_ENABLE controls dispatch optimization. Set it to 1 in graph mode (that is, set this to 1 when enabling graph mode) and to 2 in non-graph mode. This practice enables ACLgraph, which belongs to graph mode, so set it to 1. Set it to 2 only in non-graph mode.

Schematic diagram:

![ascend task queue](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue2.png)

#### Core Binding Optimization

**Usage:** `export CPU_AFFINITY_CONF=1`

For detailed configuration principles, see: https://www.hiascend.com/en/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/api/environment_variable/performance_tuning/CPU_AFFINITY_CONF.md

### Other

The following content summarizes several tuning configurations for global environment variables. These parameters often yield positive gains in both the training and inference phases. Currently, no sufficiently fine-grained ablation experiments are available to strictly distinguish their respective contribution proportions to training or inference. Therefore, they are grouped together here for subsequent continuous monitoring and further breakdown analysis.

#### Enable jemalloc

Usage (note that you must install the jemalloc library first): Set `JEMALLOC_PATH` and export `LD_PRELOAD` using the effective scheme confirmed above.

<!-- **Installation and usage tutorial:** [MindSpeed-RL/docs/install_guide.md · Ascend/MindSpeed-RL - AtomGit | GitCode](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/en/install_guide.md#高性能内存库-jemalloc-安装) -->

#### Multi-Stream Multiplexing

Memory usage is optimized.

Enabling method: `export MULTI_STREAM_MEMORY_REUSE=1`

Principles: https://www.hiascend.com/en/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/api/environment_variable/memory_management/MULTI_STREAM_MEMORY_REUSE.md

#### VLLM_ASCEND_ENABLE_FLASHCOMM

Usage: `export VLLM_ASCEND_ENABLE_FLASHCOMM=1`

Enable the FLASHCOMM high-speed communication optimization technology unique to the Ascend NPU.

Address: https://vllm-ascend.readthedocs.io/zh-cn/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE

Usage: `export VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE=1`

Enable Ascend NPU dense computation optimization for large model inference

Note: This environment variable has been removed since vllm-ascend v0.13.0 (#5272), and the dense computation optimization takes effect by default. The preceding usage applies only to vllm-ascend < v0.13.0.

Address: https://vllm-ascend.readthedocs.io/zh-cn/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_PREFETCH_MLP

Usage: `export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1`

Enable the weight prefetching mechanism for the MLP layer.

Note: This environment variable is deprecated in vllm-ascend. For the current version, use the `weight_prefetch_config` configuration item instead, for example, `{"enabled": true, "prefetch_ratio": {"mlp": {"gate_up": 1.0, "down": 1.0}}}`. The preceding environment variable syntax only applies to older versions that have not deprecated this variable.

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_prefetch.png" alt="image-20251124173132677" style="zoom:50%;" />

### verl framework parameter settings

The following are some memory-related configuration switches (note that the optimizations here will more or less cause some degree of throughput degradation)

```text
# Gradient Checkpointing
# Effect: Saves device memory by recomputing activations, trading computation for memory. It skips saving intermediate activations during forward propagation and recomputes them during backward propagation. This significantly reduces device memory usage and allows you to use a larger batch size.
actor_rollout_ref.model.enable_gradient_checkpointing=True
# Parameter Offload
# Effect: Offloads model parameters to CPU memory and loads them back to the GPU during training.
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.ref.fsdp_config.param_offload=True
# Optimizer Offload
# Effect: Offloads optimizer states (such as Adam momentum) to the CPU. Optimizer states typically consume a large amount of device memory (for Adam, each parameter requires an additional 8 bytes). Offloading them saves device memory.
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
# Free Cache Engine
# Effect: Releases the KV cache and weights of the inference engine during the training phase. This is the core optimization of the 3D-HybridEngine, allowing inference and training to alternate on the same GPU and significantly reducing device memory requirements.
actor_rollout_ref.rollout.free_cache_engine=True
# Entropy Computation Optimization
# entropy_checkpointing: Enables recomputation for entropy calculation during training to reduce the peak device memory usage.
# entropy_from_logits_with_chunking: Processes logits tensors in chunks (such as groups of 2048 tokens) to avoid loading the entire [bsz*seq_len, vocab] tensor at once.
actor_rollout_ref.actor.entropy_checkpointing=True
actor_rollout_ref.ref.entropy_checkpointing=True
actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
# Inference Engine Device Memory Configuration
# gpu_memory_utilization: Controls the proportion of GPU device memory used by vLLM (0.90 = 90%).
# enforce_eager=False: Enables CUDA graphs to accelerate inference, but this consumes additional device memory.
actor_rollout_ref.rollout.gpu_memory_utilization=0.90
actor_rollout_ref.rollout.enforce_eager=False
```

## NPU Tuning Reference Articles

For environment variables: [Environment Variable List - TorchNPU - Ascend Community](https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/ENV/docs/en/environment_variable_reference/env_variable_list.md)

Community performance tuning tutorial: [Model Performance Tuning - TorchNPU - Ascend Community](https://www.hiascend.com/document/detail/en/ModelZoo/traditional_model_train/PyTorch/docs/en/performance_tuning/performance_overview.md)
