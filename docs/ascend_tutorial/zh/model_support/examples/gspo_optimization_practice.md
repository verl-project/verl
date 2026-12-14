# NPU Qwen3-32B GSPO 优化实践

Last updated: 11/19/2026.

原实验使用 verl commit `9d05508f5e3bd8ecb70cf94ab10dc087b57a716d`，该值是历史复现版本，不代表任意当前镜像的版本。下方链接指向当前源码示例，其依赖需与安装指南核对。

本实践对应的训练脚本：[run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh)（`examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh`）。

## 算法适配

GSPO通过将优化颗粒度从**token级**提升到**sequence级**，规避了GRPO会遇到的**方差急剧增大**导致训练不稳定的情况，增加了训练的稳定性，同时该算法也在一定程度上提升了算法的收敛速度。

想要成功在verl仓库中调用到GSPO算法，需要进行如下的必要配置

```text
# 核心算法配置  
algorithm.adv_estimator=grpo # 使用GRPO优势估计器
algorithm.use_kl_in_reward=False # 不在奖励中添加KL惩罚
# GSPO策略损失模式  
actor_rollout_ref.actor.policy_loss.loss_mode=gspo # 启用GSPO策略损失
# 极小裁剪范围（GSPO特色）  
actor_rollout_ref.actor.clip_ratio_low=0.0003 # 裁剪下界，论文推荐值
actor_rollout_ref.actor.clip_ratio_high=0.0004 # 裁剪上界，论文推荐值
# KL配置（GSPO不使用KL loss）  
actor_rollout_ref.actor.use_kl_loss=False # 禁用KL损失
actor_rollout_ref.actor.kl_loss_coef=0.0 # KL损失系数设为0
# 序列级损失聚合模式（GSPO核心）  
actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean # 序列级平均，GSPO论文推荐
# 批次配置  
actor_rollout_ref.rollout.n=16 # 每个prompt生成16个响应（组采样）
```

一般选择入口函数为 `verl.trainer.main_ppo`。完整可运行示例见 [run_qwen3_32b_fsdp.sh](../../../../../examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh)。

## 基础环境

当前支持 Atlas A3训练系列产品。完成本次最佳实践需要 4 台 Atlas A3训练系列产品。

### 安装基础环境

下表记录原实验的依赖组合，不是任意容器的包清单，也不代表任意新版均兼容。复现实验需使用匹配的源码版本和整套依赖；运行当前 checkout 时，按[昇腾安装指南](../../get_start/install_guidance.rst)搭建并重新验证。torch 与 torch_npu 必须匹配，vLLM-Ascend 是单独的包，不能由 triton-ascend 替代。启动 Python/Ray 前需在实际训练容器中加载 CANN。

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
# 指定相应的recipe版本
git submodule update --init --recursive recipe
```

### 权重获取

从Hugging Face库下载对应的模型权重：[Qwen/Qwen3-32B · Hugging Face](https://huggingface.co/Qwen/Qwen3-32B)

### 数据集准备

```bash
# 下载math-17k数据集
git clone https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k

# 下载AIME_2024测试数据集
git clone https://huggingface.co/datasets/Maxwell-Jia/AIME_2024
```

下载后需将数据集仓库自带的 parquet 文件复制并重命名到训练脚本默认读取的路径：`${RAY_DATA_HOME}/dataset/dapo-math-17k.parquet` 与 `${RAY_DATA_HOME}/dataset/aime-2024.parquet`（`RAY_DATA_HOME` 默认 `${HOME}/verl`），或显式导出 `TRAIN_FILE`、`TEST_FILE` 指向实际文件。

### jemalloc安装

为了确保 Ray 进程能够正常回收内存，建议安装并使能 jemalloc 库进行内存管理（该优化为可选配置，训练脚本默认关闭，选定有效库后再启用，详见 OpenEuler 一节）。

#### Ubuntu 操作系统

通过操作系统源安装jemalloc（注意：要求ubuntu版本>=20.04）：

```shell
sudo apt install libjemalloc2
```

在启动任务前执行如下命令通过环境变量导入jemalloc，需先通过 **find /usr -name libjemalloc.so.2** 确认文件是否存在 ：

```shell
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

#### OpenEuler 操作系统

openEuler 包安装通常位于 `/usr/lib64`，使用 `--prefix=/usr/local` 的源码安装位于 `/usr/local/lib`。通过 `ldconfig -p` 查找实际库，或显式设置 `JEMALLOC_PATH`，不能直接使用 Ubuntu 架构路径。jemalloc 为可选配置，训练脚本默认保持关闭，选定有效库后再启用。

执行如下命令通过操作系统源安装jemalloc

```shell
yum install jemalloc
```

如果上述方法无法正常安装，可以通过源码编译安装。前往jemalloc官网下载最新稳定版本，官网地址:https://github.com/jemalloc/jemalloc/releases/

```shell
tar -xvf jemalloc-{version}.tar.bz2
cd jemalloc-{version}
./configure --prefix=/usr/local
make
make install
cd ..
```

在启动任务前执行如下命令通过环境变量导入jemalloc：

```shell
#根据实际安装路径设置环境变量，例如安装路径为:/usr/local/lib/libjemalloc.so.2,可通过以下命令来设置环境变量(可通过 find /usr -name libjemalloc.so.2 确认文件是否存在)
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

### 多机任务拉起

先按[多机任务拉起指南](multi-machine_task_startup_practice.rst)在每个节点加载 CANN，并设置真实 `MASTER_ADDR`、本机 `SOCKET_IFNAME` 和 `NPUS_PER_NODE`。原实验使用 4 个节点、每节点 16 个逻辑 NPU；使用其他硬件时，需同步调整并行和 batch 配置。`trainer.n_gpus_per_node` 是 GPU/NPU 共用的设备数参数。

执行下方命令前，将该指南中的启动代码块保存为仓库根目录的 `ray_start.sh`。

```bash
export DEFAULT_SH=examples/ascend_extras/gspo_trainer/run_qwen3_32b_fsdp.sh
export NNODES=4
: "${MASTER_ADDR:?Set the actual head node IPv4 address}"
: "${SOCKET_IFNAME:?Set the local communication interface}"
: "${NPUS_PER_NODE:?Set the visible logical NPU count}"
bash ray_start.sh
```

## 性能调优

优化从训练、推理、调度和其他四个方面入手。

### 训练

#### 动态bsz

```bash
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
SP_SIZE=${SP_SIZE:-4}
seq_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
ppo_max_token_len_per_gpu=$((seq_len / SP_SIZE))
```

`ppo_max_token_len_per_gpu` 同时写入 `actor_rollout_ref.actor.ppo_max_token_len_per_gpu`、`actor_rollout_ref.ref.log_prob_max_token_len_per_gpu` 与 `actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu`（`run_qwen3_32b_fsdp.sh` 中为 95/113/128 行）。

**这个优化点主要调整上面的 `ppo_max_token_len_per_gpu`，不过需要注意该值调整得太大会导致OOM**

**该值用于控制动态批处理(dynamic batch size)模式下每个GPU处理的最大token数量**，同时作用于 Actor 的 PPO 更新（前向+反向传播）以及 Reference policy/Rollout 的 log 概率计算。

### 推理

#### ACLgraph+FULL_DECODE_ONLY

推理算子下发方面的优化，平均能有 `15%~20%`左右的性能收益。

先看开启 **ACLgraph** 并叠加 **FULL_DECODE_ONLY** 的配置，如下：

```text
# 开启ACLgraph+FULL_DECODE_ONLY（注意：当设置此参数为False时，TASK_QUEUE_ENABLE必须设置为1，不然会报错）
actor_rollout_ref.rollout.enforce_eager=False
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes='[8,16,32,64,128]'
+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode='FULL_DECODE_ONLY'
```

`FULL_DECODE_ONLY`开启成功后有如下输出：

![FULL_DECODE_ONLY result](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_acl_graph.png)

**`cudagraph_capture_sizes`参数设置指南**

cudagraph_capture_sizes设置的值对应的是批大小，这里的批大小不是配置里的DP域对应的那个批次大小，这里是相较于vllm来说的批大小，单位为**token**

默认生成的算法如下，可做参考

![cudagraph_capture_sizes](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_set_cudagraph_sizes.png)

##### 推理后端切换

vllm v0.18.0 起已无 `VLLM_ATTENTION_BACKEND` 环境变量，且 XFORMERS 注意力后端已被上游删除。切换推理后端请改用 vLLM 支持的 `--attention-backend` 取值；如需沿用 `export VLLM_ATTENTION_BACKEND=XFORMERS`，仅适用于老版本 vllm/vllm-ascend。

![VLLM_ATTENTION_BACKEND](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_vllm_attn_backend.png)

注：需要注意某些后端在一些比较老的vllm-ascend版本内并不支持

##### 使能vllm v1版本

使用方式：`export VLLM_USE_V1=1`（仅适用于 vllm-ascend < v0.9.2rc1 的老版本；vllm v0.18.0 起 V1 已默认启用，且该环境变量已从源码中移除）

可以常开，一般都是正收益。

### 调度

#### AIV

打开方式：设置 `export HCCL_OP_EXPANSION_MODE="AIV"`

HCCL_OP_EXPANSION_MODE环境变量用于配置通信算法的编排展开位置，支持如下取值：

- AI_CPU：代表通信算法的编排展开位置在Device侧的AI CPU计算单元。
- AIV：代表通信算法的编排展开位置在Device侧的Vector Core计算单元。
- HOST：代表通信算法的编排展开位置为Host侧CPU，Device侧根据硬件型号自动选择相应的调度器。
- HOST_TS：代表通信算法的编排展开位置为Host侧CPU，Host向Device的Task Scheduler下发任务，Device的Task Scheduler进行任务调度执行。

下面介绍两种展开机制

##### HOST展开

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue1.png" alt="image-20260113194257095" style="zoom:50%;" />

- 软件栈工作在host CPU，通信算法展开一个个task
- 每个task调用runtime接口，下发到device的rtsqueue
- STARS从rtsqueue上顺序拿取task
- 根据task类型分别调用SDMA和RDMA引擎。
  **单算子瓶颈**：hostbound 每个task提交是2~5us，一个通信算子有几百个task，单算子场景不会在device上缓存，下发一个执行一个

##### AICPU机制展开

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue3.png" alt="image-20260113194333218" style="zoom:50%;" />

- host侧不下发一个个task，把通信算子作为一个个kernel，放在通信算子kernel的队列上去。
- STARS调度kernel队列流上的kernel，把kernel放到AiCPU上去执行。
- AICPU调用函数（kernel），用一个线程执行kernel 函数，在函数内把通信task展开，把task放到rtsqueue上，STARS调用。
- 降低host和aicpu交互，由几百次降低为一次。
- task的提交在AICPU上提交，做了提交的部分合并。

#### TASK_QUEUE_ENABLE

**使用方式：**`export TASK_QUEUE_ENABLE=1`

TASK_QUEUE_ENABLE，下发优化，图模式设置为1（即开启图模式的时候这个要设置为1），非图模式设置为2。本实践开启 ACLgraph 属图模式，故设为 1；仅非图模式才设为 2。

示意图：

![ascend task queue](https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_task_queue2.png)

#### 绑核优化

**使用方式：**`export CPU_AFFINITY_CONF=1`

详细设置原理可看：https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/api/environment_variable/performance_tuning/CPU_AFFINITY_CONF.md

### 其他

以下内容汇总了若干全局环境变量的调优配置。由于这些参数在训练阶段与推理阶段往往都能带来正向收益，且目前尚缺乏足够精细的消融实验来严格区分它们各自对训练或推理的贡献占比，故统一归拢在此，供后续持续监控与进一步拆解分析。

#### 使能jemalloc

使用方式（注意需要先安装jemalloc库）：设置 `JEMALLOC_PATH`，并按上文已确认有效的方案导出 `LD_PRELOAD`

**安装使用教程：**[MindSpeed-RL/docs/install_guide.md · Ascend/MindSpeed-RL - AtomGit | GitCode](https://gitcode.com/Ascend/MindSpeed-RL/blob/master/docs/zh/install_guide.md#高性能内存库-jemalloc-安装)

#### 多流复用

内存方面有优化

使能方式：`export MULTI_STREAM_MEMORY_REUSE=1`

原理介绍：https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/api/environment_variable/memory_management/MULTI_STREAM_MEMORY_REUSE.md

#### VLLM_ASCEND_ENABLE_FLASHCOMM

使用方式：`export VLLM_ASCEND_ENABLE_FLASHCOMM=1`

启用昇腾 NPU 特有的FLASHCOMM高速通信优化技术

地址：https://vllm-ascend.readthedocs.io/zh-cn/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE

使用方式：`export VLLM_ASCEND_ENABLE_DENSE_OPTIMIZE=1`

启用昇腾 NPU针对大模型推理的稠密计算优化

注：该环境变量自 vllm-ascend v0.13.0 起已被移除（#5272），稠密计算优化默认随之生效；上述写法仅适用于 vllm-ascend < v0.13.0。

地址：https://vllm-ascend.readthedocs.io/zh-cn/latest/user_guide/release_notes.html

#### VLLM_ASCEND_ENABLE_PREFETCH_MLP

使用方式：`export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1`

启用 MLP 层的权重预取机制

注：该环境变量已在 vllm-ascend 中弃用，当前版本请改用 `weight_prefetch_config` 配置项，例如 `{"enabled": true, "prefetch_ratio": {"mlp": {"gate_up": 1.0, "down": 1.0}}}`；上述环境变量写法仅适用于尚未弃用该变量的老版本。

<img src="https://raw.githubusercontent.com/wucong25/verl-data/main/ascend_prefetch.png" alt="image-20251124173132677" style="zoom:50%;" />

### verl框架参数设置

以下是内存方面的一些设置开关（注意，这个里面的优化都或多或少会导致吞吐量有一定程度的劣化）

```text
# 梯度检查点 (Gradient Checkpointing)
# 作用: 通过重新计算激活值来节省显存,以计算换内存。在前向传播时不保存中间激活值,反向传播时重新计算,可以显著降低显存占用,允许使用更大的batch size。
actor_rollout_ref.model.enable_gradient_checkpointing=True
# 参数卸载 (Parameter Offload)
# 作用: 将模型参数卸载到CPU内存,训练时再加载回GPU。
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.ref.fsdp_config.param_offload=True
# 优化器状态卸载 (Optimizer Offload)
# 作用: 将优化器状态(如Adam的动量)卸载到CPU。优化器状态通常占用大量显存(对于Adam,每个参数需要额外8字节),卸载可以节省显存。
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
# 释放推理引擎缓存 (Free Cache Engine)
# 作用: 在训练阶段释放推理引擎的KV cache和权重。这是3D-HybridEngine的核心优化,允许在同一GPU上交替进行推理和训练,显著降低显存需求。
actor_rollout_ref.rollout.free_cache_engine=True
# 熵计算优化
# entropy_checkpointing: 在训练时对熵计算启用重计算,降低显存峰值
# entropy_from_logits_with_chunking: 分块处理logits张量(如2048 tokens一组),避免一次性加载整个[bsz*seq_len, vocab]张量
actor_rollout_ref.actor.entropy_checkpointing=True
actor_rollout_ref.ref.entropy_checkpointing=True
actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
# 推理引擎显存配置
# gpu_memory_utilization: 控制vLLM使用的GPU显存比例(0.90 = 90%)
# enforce_eager=False: 启用CUDA graphs加速推理,但会占用额外显存
actor_rollout_ref.rollout.gpu_memory_utilization=0.90
actor_rollout_ref.rollout.enforce_eager=False
```

## NPU调优参考文章

环境变量相关：[环境变量列表-TorchNPU-昇腾社区](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/ENV/docs/zh/environment_variable_reference/env_variable_list.md)

社区性能调优教程：[模型性能调优-TorchNPU-昇腾社区](https://www.hiascend.com/document/detail/zh/ModelZoo/traditional_model_train/PyTorch/docs/zh/performance_tuning/performance_overview.md)
