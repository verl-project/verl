# DAPO 模型优化实践

## DAPO 介绍

Last updated: 12/08/2026.

DAPO的论文可以参考：[DAPO](https://arxiv.org/pdf/2503.14476)，其中包含以下几个关键技术。

* **Clip-Higher**: 通过对重要性采样比的上限剪裁促进了系统的多样性并避免了熵坍缩（Entropy Collapse）。
* **Dynamic Sampling**: 提高了训练效率和稳定性。DAPO提出了一种执行动态采样的策略，并过滤掉准确率等于1和0的提示组，从而保持批次间具有有效梯度的提示数量一致。
* **Token-level Policy Gradient Loss**: 在长链思维强化学习 (long-CoT RL) 场景中至关重要。
* **Overlong Reward Shaping**: 减少奖励噪声并稳定了训练。

在verl中，可以进行如下设置，从而进行DAPO算法的运行。

- **奖励模型的管理策略为 DAPO**
  在dapo算法中，必须配置成dapo。

```bash
reward.reward_manager.name=dapo
```

- **Clip-Higher 更高裁剪**
  `clip_ratio_low` 和 `clip_ratio_high` 用于指定 DAPO 目标函数中的 $\varepsilon_{\text {low }}$ 和 $\varepsilon_{\text {high }}$。

```bash
actor_rollout_ref.actor.clip_ratio_low=0.2  # 裁剪比例下限，默认值为0.2
actor_rollout_ref.actor.clip_ratio_high=0.28 # 裁剪比例上限，DAPO 覆盖值；verl 默认值为 0.2
```

- **动态采样**
  v0.10.0 训练器启用组过滤后，会丢弃同一提示下所有回复 `acc` 得分相同的组，并继续采样直到凑齐训练批次。同步采样时，`max_inflight_gen_batches` 以训练批次为单位控制同时在途的提示数量。

```text
algorithm.filter_groups.enable=True
algorithm.filter_groups.metric=acc
algorithm.filter_groups.max_inflight_gen_batches=1
```

- **Token-level Loss**
  将 `loss_agg_mode` 设置为 `token-mean` 意味着计算一个批次中所有序列内所有 token 的（策略梯度）损失的平均值。

```text
actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode}
# 注意：“token-mean”是默认行为。
```

- **奖励模型对超长回答的惩罚配置**
  将 `reward.reward_kwargs.overlong_buffer_cfg.enable` 设置为 `True` 将对输出长度过长但仍未超过硬上下文限制的输出进行惩罚。具体来说，当输出的长度超过 `max_response_length - reward.reward_kwargs.overlong_buffer_cfg.len` 且超出 `0` 到 `reward.reward_kwargs.overlong_buffer_cfg.len` 个 token 时，惩罚值会从 `0` 线性增加到 `reward.reward_kwargs.overlong_buffer_cfg.penalty_factor`。

```bash
+reward.reward_kwargs.max_resp_len=${max_response_length}
+reward.reward_kwargs.overlong_buffer_cfg.log=False
+reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} # 启用超长缓冲区惩罚,开启对超长输出的惩罚机制
+reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}  # 缓冲区长度,定义缓冲区的token数
+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor}   #惩罚因子,最大惩罚强度
```

本示例使用 [Qwen3-VL FSDP 启动脚本](https://github.com/verl-project/verl/blob/release/v0.10.0/examples/grpo_trainer/run_qwen3_vl_30b_a3b_fsdp.sh) 运行发布分支的训练器，DAPO 参数见下文。

## 硬件要求


本示例使用两台 Atlas A3 节点，每台节点使用 8 个可见 NPU。

## 安装基础环境

按[昇腾安装指南](../../get_start/install_guidance.rst)准备 A3 vLLM 环境，并在每个节点启动 Ray 前加载 CANN。发布分支的依赖版本如下。

| 软件 | 发布版本 |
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

## 模型训练

### 数据集准备

Geometry3k 数据集是由加利福尼亚大学洛杉矶分校与浙江大学联合研发的几何领域专用数据集，核心面向视觉问答（VQA）任务展开研究与模型训练。该数据集总计包含 3002 个样本，采用图像和文本两种模态数据形式构建，其中文本模态涵盖各类几何问题描述，图像则以可视化图表呈现问题中的几何图形信息，包括三角形、圆形、四边形等基础几何形状，以及不同图形间的位置、嵌套、相交等关联关系。可以从Hugging Face库下载对应的原始数据集：[Geometry3k ](https://huggingface.co/datasets/hiyouga/geometry3k)

```shell
# 下载原始数据并预处理
export RAY_DATA_HOME="${RAY_DATA_HOME:-$HOME/verl}"
mkdir -p "$RAY_DATA_HOME/data/geo3k"
python examples/data_preprocess/geo3k.py --local_save_dir "$RAY_DATA_HOME/data/geo3k"
```

### 权重下载

从Hugging Face库下载对应的模型权重：[Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct)

### jemalloc安装

为了确保 Ray 进程能够正常回收内存，需要安装并使能 jemalloc 库进行内存管理。

#### Ubuntu 操作系统

通过操作系统源安装jemalloc（注意： 要求ubuntu版本>=20.04）：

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

openEuler 包安装通常位于 `/usr/lib64`，使用 `--prefix=/usr/local` 的源码安装位于 `/usr/local/lib`。通过 `ldconfig -p` 查找实际库，或显式设置 `JEMALLOC_PATH`，不能直接使用 Ubuntu 架构路径。选定有效库后，可通过下文的 `LD_PRELOAD` 设置启用 jemalloc。

执行如下命令通过操作系统源安装jemalloc

```shell
yum install jemalloc
```

如果上述方法无法正常安装，可以通过源码编译安装。前往jemalloc官网下载最新稳定版本，官网地址：https://github.com/jemalloc/jemalloc/releases/

```shell
tar -xvf jemalloc-{version}.tar.bz2
cd jemalloc-{version}
./configure --prefix=/usr/local
make
make install
cd ..
```

### 全局变量导入

- 为了确保 Ray 进程能够正常回收内存，需要安装并使能 jemalloc 库进行内存管理，用于更好地管理内存，避免长跑过程中内存 OOM。

```bash
# 根据实际安装路径设置 jemalloc 环境变量：yum 安装通常为 /usr/lib64/libjemalloc.so.2，源码编译 --prefix=/usr/local 时为 /usr/local/lib/libjemalloc.so.2，可通过 find /usr -name libjemalloc.so.2 确认
JEMALLOC_PATH=${JEMALLOC_PATH:-$(ldconfig -p | awk '/libjemalloc[.]so[.]2/ {print $NF; exit}')}
: "${JEMALLOC_PATH:?Set JEMALLOC_PATH to the installed libjemalloc.so.2}"
test -r "$JEMALLOC_PATH"
export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
```

- 某些模型是通过 vllm ascend 进行优化的。但在某些情况下，优化后的模型可能并不适用。此时，将此值设置为 0 即可禁用优化后的模型。

```bash
export USE_OPTIMIZED_MODEL=0
```

- 启用vLLM V1

```bash
export VLLM_USE_V1=1
```

- 昇腾多卡通信的兜底配置，显式统一连接超时时间（单位秒），避免集群环境下各节点取值不一致导致启动失败；HCCL 默认连接超时为 120 秒，示例值 300 大于该默认值，初始化较慢时可调大、排障时可调小。

```bash
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300}
```

- 控制 vLLM 在昇腾芯片上是否启用NZ优化

```bash
export VLLM_ASCEND_ENABLE_NZ=0
```

### 启动 DAPO 训练

将 Qwen3-VL 权重和预处理生成的 parquet 文件放在两个节点的相同路径下，把下面的代码块保存为 verl 仓库根目录下的 `run_dapo.sh`。该脚本使用 v0.10.0 的 Qwen3-VL 启动脚本，启用 DAPO 奖励管理器、组过滤和非对称裁剪。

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

按[多机任务拉起指南](multi-machine_task_startup_practice.rst)启动 Ray。在指南的启动脚本中设置 `DEFAULT_SH=./run_dapo.sh`、`NNODES=2`、`NPUS_PER_NODE=8`，并填入 head 节点地址和各节点的网卡名。16 个 NPU 均注册后，由 head 节点执行训练命令。

原实验的可选调优项中，`CPU_AFFINITY_CONF=2` 选择 torch_npu 的 CPU 亲和性策略，`HCCL_OP_EXPANSION_MODE=AIV` 选择 Device Vector Core 通信展开方式，需核对 torch_npu/CANN 版本和硬件支持。`HCCL_CONNECT_TIMEOUT` 的单位为秒，原来的 5400 秒（90 分钟）仅为特定任务覆盖值；排障可先使用 300 秒等较短值，再根据实际初始化耗时增加。

## 优化参考

- **启动动态批次大小**
  根据单 GPU 的最大 Token 总数（ppo_max_token_len_per_gpu）动态调整批次大小

```text
actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
```

- **单个 GPU 能处理的最大 Token 总数**
  当`use_dynamic_bsz=True`时，单 GPU 在一个微批次中能处理的最大 Token 数量

```text
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
```

- **单个 GPU 微批次大小**
  当`use_dynamic_bsz=True`时，框架会以该值为初始批次大小，再根据`ppo_max_token_len_per_gpu`向上 / 向下调整

```text
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
```

- **启用 FSDP2 框架**
  “将模型参数、梯度、优化器状态分片存储在不同 GPU 上”，避免单卡加载全量模型导致显存溢出。

```text
# 启用 FSDP2 框架
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.ref.strategy=fsdp2
critic.strategy=fsdp2

# 仅用于 FSDP2：前向传播后重新分片以减少内存占用。
actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
# 仅用于 FSDP2：是否在模型前向传播后重新分片以节省内存。
actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
```

- **启用专家并行配置**
  指定有多少个 GPU用于并行计算不同的专家网络。

```text
# MoE 架构 Actor 模型的专家并行配置
actor_rollout_ref.rollout.expert_parallel_size=8
```


