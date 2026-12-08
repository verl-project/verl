# DAPO 模型优化实践

## DAPO 介绍

Last updated: 11/19/2026.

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

- **动态采样的相关配置**
  将 `filter_groups.enable` 设置为 `True` 会过滤掉输出 `metric` 完全相同的组，例如对于 `acc` 指标，过滤掉输出准确率全部为 1 或 0 的组。
  训练器会使用 `gen_batch_size` 进行重复采样，直到生成足够数量的符合条件的组，或者达到 `max_num_gen_batches` 所指定的上限为止。

```text
data.gen_batch_size=${gen_prompt_bsz}
algorithm.filter_groups.enable=${enable_filter_groups} # 动态采样开关
algorithm.filter_groups.metric=${filter_groups_metric} # 使用准确率作为过滤标准
algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} # 最大生成批次数量,最多重复生成数据的次数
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
+reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} # 启用超长缓冲区惩罚,开启对超长输出的惩罚机制
+reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}  # 缓冲区长度,定义缓冲区的token数
+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor}   #惩罚因子,最大惩罚强度
```

相关参数涉及的代码可以参考：[Recipe: Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)](https://github.com/verl-project/verl-recipe/blob/main/dapo/README.md)

## 硬件要求


当前支持 Atlas A3训练系列产品。完成本次最佳实践需要 1 台 head + 1 台 worker 共 2 台 Atlas A3 训练系列产品（单机验证时相应设 NNODES=1）。关键软件版本可以参考：[昇腾快速上手说明](https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/get_start/quick_start.rst)


## 安装基础环境

下表记录原实验的依赖组合，不是任意容器的包清单，也不代表任意新版均兼容。复现实验需使用匹配的源码版本和整套依赖；运行当前 checkout 时，按[昇腾安装指南](../../get_start/install_guidance.rst)搭建并重新验证。torch 与 torch_npu 必须匹配，vLLM-Ascend 是单独的包，不能由 triton-ascend 替代。启动 Python/Ray 前需在实际训练容器中加载 CANN。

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

在本实践中，我们在 verl 的 main 分支上复现，如需固定版本请检出具体的 commit id。注意：main 分支可能会因迭代重构导致 patch 出问题，如需稳定版本可切换至 `release/v0.8.0`。

```bash
cd verl
git checkout main
# 指定相应的recipe版本
git submodule update --init --recursive recipe
# 保持子模块锁定的 recipe commit（与 verl main 配对）；若必须使用 recipe main，需按 recipe/dapo/REQUIRED_VERL.txt 检出匹配的 verl commit
```

## 模型训练

### 数据集准备

Geometry3k 数据集是由加利福尼亚大学洛杉矶分校与浙江大学联合研发的几何领域专用数据集，核心面向视觉问答（VQA）任务展开研究与模型训练。该数据集总计包含 3002 个样本，采用图像和文本两种模态数据形式构建，其中文本模态涵盖各类几何问题描述，图像则以可视化图表呈现问题中的几何图形信息，包括三角形、圆形、四边形等基础几何形状，以及不同图形间的位置、嵌套、相交等关联关系。可以从Hugging Face库下载对应的原始数据集：[Geometry3k ](https://huggingface.co/datasets/hiyouga/geometry3k)

```shell
# 下载原始数据并预处理
python ./examples/data_preprocess/geo3k.py --local_save_dir=./data/geo3k
```

### 权重下载

从Hugging Face库下载对应的模型权重：[Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/tree/main)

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

openEuler 包安装通常位于 `/usr/lib64`，使用 `--prefix=/usr/local` 的源码安装位于 `/usr/local/lib`。通过 `ldconfig -p` 查找实际库，或显式设置 `JEMALLOC_PATH`，不能直接使用 Ubuntu 架构路径。jemalloc 为可选配置，但 recipe 训练脚本会无条件 `export LD_PRELOAD=/usr/local/lib/libjemalloc.so.2`，选定有效库后再启用。

执行如下命令通过操作系统源安装jemalloc

```shell
yum install jemalloc
```

yum 安装的库通常位于 `/usr/lib64/libjemalloc.so.2`；而 recipe 中的 `run_dapo_qwen3_vl_30b_fsdp2_npu.sh` 会无条件 `export LD_PRELOAD=/usr/local/lib/libjemalloc.so.2`，使用 yum 路线时需把该库链接或复制到 `/usr/local/lib`，或修改脚本中的路径，否则 preload 会被忽略。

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

### 训练
```text
# Model Weights Paths
export MODEL_PATH=hf_weights/Qwen3-VL-30B-A3B-Instruct
export RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
export CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name:-DAPO}/${exp_name:-DAPO-Qwen3-vl-30B}"}

# File System Paths
export TRAIN_FILE=$RAY_DATA_HOME/data/geo3k/train.parquet
export TEST_FILE=$RAY_DATA_HOME/data/geo3k/test.parquet

# 保存频率，-1默认不保存，如需评测请修改此参数
# 将 trainer.save_freq=-1 作为训练脚本的 Hydra 覆盖项传入，不要放在 shell 变量块中
```

### 启动 DAPO 训练

先按[多机任务拉起指南](multi-machine_task_startup_practice.rst)在每个节点加载 CANN，并设置真实 `MASTER_ADDR`、本机 `SOCKET_IFNAME` 和 `NPUS_PER_NODE`。原实验使用 2 个节点、每节点 16 个逻辑 NPU；使用其他硬件时，需同步调整并行和 batch 配置。`trainer.n_gpus_per_node` 是 GPU/NPU 共用的设备数参数。

执行下方命令前，将该指南中的启动代码块保存为仓库根目录的 `ray_start.sh`。

```bash
export DEFAULT_SH=recipe/dapo/run_dapo_qwen3_vl_30b_fsdp2_npu.sh
export NNODES=2
: "${MASTER_ADDR:?Set the actual head node IPv4 address}"
: "${SOCKET_IFNAME:?Set the local communication interface}"
: "${NPUS_PER_NODE:?Set the visible logical NPU count}"
bash ray_start.sh
```

单机任务设置 `NNODES=1`，使用文档示例中的 head 启动和检查流程。先初始化 `recipe` 子模块，并修改 recipe 中模型、数据和并行参数。`export MODEL_PATH=hf_weights/Qwen3-VL-30B-A3B-Instruct` 是 **VL** 模型本地路径示例，不能指向 Qwen3-30B-A3B 文本模型。下载或复制正确模型，并将 `TRAIN_FILE`、`TEST_FILE` 指向上文预处理生成的 parquet 文件。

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


