# 28 / 32 机 Kimi K3.1：完整 BF16 权重参数方案

适用范围：每机 8 张 96 GiB Ascend950DT，93 层、896 专家、top16；加载完整 BF16 checkpoint，不裁层、不裁专家、不使用零初始化。沿用已有文本训练入口，`KIMI_TRAIN_TEXT_ONLY=1`；这不表示视觉塔所有参数都参与更新。

这两个完整 shell 脚本把参数、Host 检查和最终 `python3 -m verl.trainer.main_ppo` 命令放在同一个文件内，不调用 `cluster.py`、通用 launcher，也不生成中间 `launch.sh`。只 source 运行环境。无参数默认 `run`，仍需提供 Ray 地址和网卡；显式 `plan` / `dry-run` 不启动训练。

这两套是参数方案及启动入口，尚未完成 28/32 机实跑。它们连接已准备好的 Ray 集群，不负责选机器、创建容器、启动或停止 Ray。

## 1. 推荐起始拓扑

| 参数 | 28 机 | 32 机 |
| --- | ---: | ---: |
| 总 NPU / FSDP world | 224 | 256 |
| actor EP | 112 | 128 |
| 每 rank 本地专家数（E-FSDP materialize 前） | 8 | 7 |
| expert FSDP | 2 | 2 |
| actor TP / CP / PP | 1 / 1 / 1 | 1 / 1 / 1 |
| rollout TP | 8 | 8 |
| rollout DP（每个副本内部） | 14 | 16 |
| rollout EP（每个副本内部） | 112 | 128 |
| rollout 完整模型副本数 | 2 | 2 |
| rollout 每 rank 专家数 | 8 | 7 |
| train prompt batch | 56 | 64 |
| 每个 prompt 的 rollout n | 4 | 4 |
| 实际训练样本 / PPO mini-batch | 224 / 224 | 256 / 256 |

必须同时满足：`world % actor_EP == 0`、`896 % actor_EP == 0`、`world % (rollout_TP*rollout_DP) == 0`、`896 % (rollout_TP*rollout_DP) == 0`。E-FSDP 由 `world / actor_EP` 得到。

**32 机不能照搬 EP256**：896/256=3.5；EP128 可以。28 机 EP112 也合法。现默认训练 EP112/128、E-FSDP2，优先降低每 rank 在层执行时 materialize 的专家权重与计算负担，且 EP 数值与 rollout 相同；这不意味着训练和 rollout 直接共享通信组或省去权重布局转换。

此前 EP56/64、E-FSDP4 方案只是缩小 AllToAll 通信域的候选，并没有性能测量证明更优。保留 `--actor-ep 56` / `--actor-ep 64` 用于后续对照：

| 方案 | 28 机 EP / 本地专家 / E-FSDP | 32 机 EP / 本地专家 / E-FSDP |
| --- | --- | --- |
| 默认，降低每 rank 层内完整专家权重 | 112 / 8 / 2 | 128 / 7 / 2 |
| 候选，缩小 EP AllToAll 组 | 56 / 16 / 4 | 64 / 14 / 4 |

若 EP 组在每机连续 8 rank 上展开，默认 EP 组跨 14/16 个主机，候选跨 7/8 个主机；实际组成员须查看后端 rank mesh，不能仅凭 EP 数值认定主机集合。EP 增大使 AllToAll 通信域扩大，但 E-FSDP 从 4 降到 2，专家参数 AllGather 的组缩小。哪一套更快取决于 token 数、负载均衡和网络，需同批次实测。

**增大 EP 不会把 Host 状态再减半**：固定 world 时，专家参数分片约与 `896 / (EP × E-FSDP)` 成正比，两套的乘积都是 world。非专家参数的 FSDP world 也没有改变；因此常驻 CPU 权重、梯度及优化器状态的平均量基本相同。

rollout DP14/DP16 是**每个模型副本**的配置，不是全局 rollout 副本数。两个副本共同使用 224/256 张卡；不能把 DP28/DP32 直接填入原入口，其中 DP32 会得到不整除 896 的 EP256。

默认 actor/reference 使用 `custom_ep_forward_fused`（跨机 AllToAll 路径）。不加载 MC2/UDMA 实验扩展。FSDPTurbo 的历史默认目录名含 `mc2`，不代表启用 MC2 dispatcher；可通过 `FSDP_TURBO_ROOT` 指定兼容依赖目录。

## 2. 权重与显存

已核对完整权重索引：`total_size=5,560,242,971,648` 字节，约 5.56 TB / 5.06 TiB，1361 个 safetensors 分片。默认模型视图：

```text
/mnt/share/g00815994/kimi-k31/runtime-multinode/results/k31-128p-dapo-midnight-20261119/model-bf16
```

| 理想平均值（GiB） | 28 机 | 32 机 |
| --- | ---: | ---: |
| 一份全局 BF16 模型分到每 rank | 23.12 | 20.23 |
| rollout 权重 / rank（考虑两份完整副本） | 46.24 | 40.46 |
| actor + ref + rollout 权重若同时常驻 / rank | 92.47 | 80.91 |
| 当前 AdamWSwap 两份 BF16 动量 / 主机 | 369.88 | 323.65 |
| Host：actor + ref + 两份动量（4S） / 主机 | 739.77 | 647.30 |
| 再计一份 BF16 梯度（5S） / 主机 | 924.71 | 809.12 |
| 默认启动门槛：5S × 1.25 + 64 GiB 可用 RAM / 主机 | 1219.89 | 1075.40 |
| 假设将动量改为 FP32，其余仍 BF16（7S） / 主机 | 1294.59 | 1132.77 |

这里 `S=完整 BF16 权重字节数 / 节点数`。按真实源码核对：actor/ref 的 `model_dtype=bfloat16`；`AdamWSwap.opt_states_initialization` 使用 `zeros_like(param)` 创建 `exp_avg/exp_avg_sq`，当前随参数使用 BF16，没有发现独立 FP32 master weight。此前按 FP32 动量和可能的 master storage 列的 6S/10S 是另一种 dtype 假设，不能当作当前实现的实测占用；本次改为区分当前路径与假设路径。BF16 动量是已有实现的行为，不代表本次验证了训练数值稳定性，也没有为省内存更改优化器精度。

5S 是参数/状态的理想平均预算，不是峰值保证：少量其他 dtype、冻结参数、非均匀分片、分配器、数据队列、Ray/object store、Python 进程和通信暂存都会改变实际占用。默认额外预留 25% 和 64 GiB，并在 `run` 时对每个 Ray 节点检查 `MemAvailable` 及可见 cgroup v1/v2 的 `limit-usage`，取较小值；不把 swap 当 RAM，不用总 RAM 冒充当前可用 RAM。门槛不满足则停止启动并保存 `node-preflight.json`。容器看不到的祖先/宿主机限制仍需基础设施侧核对；探测到 v1 隐藏祖先更小限制时拒绝放行。

可通过 `--host-state-factor`（至少5）、`--host-memory-margin`（至少1）和 `--host-memory-reserve-gib` 调高预算。例如把优化器动量改为 FP32 后至少用 `--host-state-factor 7`；若同时改为 FP32 梯度、actor 或新增 master，必须重新算，不能继续沿用默认。门槛只是启动时容量检查，不能防止之后其他任务抢占 RAM。

2026-11-26 对 177.42.26.1 当前 Kimi 容器读取：宿主总 RAM 约 2261.49 GiB，当时 `MemAvailable` 约 1896 GiB，Docker Memory/MemorySwap 均为0（未配置 Docker 硬限额）。这仅是该机当时的读数，不能代表待选的28/32台。512 GiB 主机不足以承载当前状态预算；约1 TiB主机也不满足默认余量门槛。当前机容量看起来够用，不等于全群不会 OOM。

加载路径在 FSDP/meta 分片后按 safetensors slice 流式写入本地最终分片，不在每个 rank 构造5.56TB CPU全量 state dict；mmap/page cache 仍会造成阶段性压力。保持 `pin_memory=False`、activation swap=False，避免再叠加大量不可回收页或激活 offload。

同步保持 `VERL_ROLLOUT_EXPORT_CPU_STAGE=0`（避免把整个导出迭代器复制为 CPU 列表）、`VERL_VLLM_LAYERWISE_RELOAD_CPU=0`、sleep level2（避免 level1 的权重 CPU 备份）。512 MiB bucket 只约束传输桶，不能约束单个大 tensor 和生产端所有临时缓冲。

默认关闭 checkpoint 保存；开启时显式只保存分片的 `[model,optimizer,extra]`。禁止直接启用 `hf_model` 全量导出：当前 checkpoint manager 会 `get_fsdp_full_state_dict(...offload_to_cpu=True,rank0_only=True)`，仅完整 BF16 权重就约5.06TiB，rank0 Host会存在严重OOM风险。即使分片保存，也要额外考虑序列化和存储缓存峰值、数TB磁盘容量。

28 机在不 offload 的情况下，仅 actor/ref/rollout 权重平均值就接近单卡总 HBM。因此保留 actor/ref CPU offload、AdamWSwap、recompute、rollout sleep level2。EP112/128 减少的是层内专家 materialize 量，不能替代 Host offload 容量规划。

首次使用 eager rollout，`max_num_seqs=4`、prompt=1024、response=512、max_model_len=1536、`gpu_memory_utilization=0.65`。这些只是降低初次验证的 KV cache 和图捕获峰值，不降低模型层数或专家数。确认初始化、生成、权重同步和一个完整优化 step 后，再逐项增加并发、长度及开启图模式。

若改为单 rollout 副本，28 机 EP224 仍满足专家整除，但通信组会扩大；32 机不能用 EP256。若进一步增加副本数，rollout 每 rank 的权重负担会继续增加，应重新计算显存，而非只调小 max_num_seqs。

## 3. 使用方式

在已验证的 Kimi 容器中：

```bash
cd /mnt/share/g00815994/kimi-k31/verl/examples/ascend_extras/grpo_trainer/kimi_k31/multinode
bash run_28_nodes.sh plan
bash run_32_nodes.sh plan
```

`plan` 只输出 JSON，不需要具体机器列表，不连接 Ray，不创建任务目录，也不执行模型。可用 `--actor-ep`、`--rollout-tp`、`--rollout-dp` 对比拓扑，非法整除关系会直接报错。

只构造最终训练命令、不启动训练：

```bash
bash run_28_nodes.sh dry-run
bash run_32_nodes.sh dry-run
```

dry-run 会核对完整模型 config、权重索引、分片存在性及总文件字节数，然后由本文件直接构造最终命令，保存 `plan.json`、`command.txt`、`argv.bin`。它不初始化 Ray、HCCL 或 NPU 训练，不表示全规模已验证。

明确准备好集群后才执行：

```bash
bash run_28_nodes.sh run \
  --ray-address "${RAY_ADDRESS:?请设置已准备好的 Ray head 地址}" \
  --hccl-ifname "${HCCL_SOCKET_IFNAME:?请设置集群网络接口}" \
  --gloo-ifname "${GLOO_SOCKET_IFNAME:?请设置集群网络接口}"

bash run_32_nodes.sh run \
  --ray-address "${RAY_ADDRESS:?请设置已准备好的 Ray head 地址}" \
  --hccl-ifname "${HCCL_SOCKET_IFNAME:?请设置集群网络接口}" \
  --gloo-ifname "${GLOO_SOCKET_IFNAME:?请设置集群网络接口}"
```

两个命令是互斥的使用示例，不是连续启动两个作业。`run` 不接受 `RAY_ADDRESS=auto`；要求 Ray 实际存活节点正好为 28/32 个，每节点声明 `NPU:8`，全部 NPU 资源空闲。还会通过 CPU Ray task 检查每节点的有效可用RAM/cgroup限制、模型/扩展路径、指定 NIC 和 npu-smi 空闲/健康状态，避免抢占已有任务。它不负责停止其他任务。

网络接口必须是所有目标节点实际可用且能互通的接口名；Ray head 地址、HCCL/Gloo 控制面、NPU UB/RDMA 数据面和端口放行需分别核对。仅修改 `NNODES` 或只延长 HCCL timeout 无法修复不可达网络。若各节点接口名称不一致，需要先统一接口命名/准备相应环境方案，不应把本机接口名直接广播到全群。

可调整的入口参数还包括：`--model`、`--root`、`--output`、`--steps`、`--prompt-length`、`--response-length`、`--max-num-seqs`、`--rollout-memory`、`--save-freq`、`--checkpoint-dir`、`--resume-path`。初始默认真实 BF16 权重、3 步、关闭保存；长期训练必须主动配置 checkpoint 和恢复策略，并预留多 TB 保存空间。

默认使用旧完整模型任务中准备的纯文本 `dapo-train.parquet` / `dapo-val.parquet`（math_dapo 数据源），与 language_model_only/text-only 配置相配。可以通过 `TRAIN_FILE` / `TEST_FILE` 指向其他已准备的纯文本数据。不要直接换成带 images 的 CountBenchQA 并继续保留 language_model_only=True。

## 4. 其他多机重点

- 所有节点需要相同的实际 verl、FSDP-Turbo、vLLM、vLLM-Ascend 代码及兼容的 CANN/torch_npu；不是仅让 Python 包的版本字符串相同。
- `/mnt/share`、完整模型视图及 `/mnt/weight` 的 symlink 目标必须在每个容器可读。1361 个分片的共享存储元数据与带宽很可能成为初始化瓶颈；actor/ref 和两份 rollout 的读取不能只按 5.56 TB 一次估算。
- 权重同步每次传输完整模型量级的数据，多个 rollout 副本会增加数据搬运。保留直接设备传输与 512 MiB bucket，先验证生命周期和显存峰值。
- 不开启 R3、profiling、LoRA、图捕获或 CP/PP 新组合，减少首次全规模验证的变量。保持完整文本层/专家和 checkpoint 加载。
- 默认批次使 prompt batch × n 恰好等于 global PPO mini-batch/world；若修改 n 或批次，需要重新核对 mini-batch 对数据并行 world 的整除，不要照搬 16 机的 batch128/n4。
- 本方案没有证明 28/32 机全层全专家训练已经成功；历史 16 机也没有完成全权重训练 step，详情见环境说明。

完整 shell 命令不再写入旧 launcher 中无效的 `ep_plan.efsdp_shard_placements` 字段，使用当前后端实际的 native E-FSDP placement。28/32 默认 E-FSDP=2 也通过 actor/ref 的 FSDPTurboConfig 构造校验。

## 5. 本次验证记录

- 合并前11项测试已通过；合并后对内嵌的Host代码运行5项cgroup/预算回归测试，并核对两套最终配置与合并前等价。非法EP与缺少启动地址/网卡时拒绝启动。
- 当前 Kimi 容器中，两套完整权重索引与 1361 个分片检查、参数 dry-run、Hydra `--cfg job --resolve` 均通过。
- 对实际解析配置核对了 trainer world、EP/E-FSDP、rollout TP/DP/EP、CPU offload、eager、batch、LoRA=0、zero-init=0。
- 两个完整shell的bash -n、所有内嵌Python AST、直接argv的Hydra解析及actor/ref native schema检查通过；run分支没有连接或创建集群执行任务。

原运行目录中的同名路径现在是指向 verl 完整 shell 的软链接，打开就是完整正文，执行时不经过额外 wrapper：

```bash
bash /mnt/share/g00815994/kimi-k31/runtime-multinode/run-kimi-k31-28nodes.sh plan
bash /mnt/share/g00815994/kimi-k31/runtime-multinode/run-kimi-k31-32nodes.sh plan
```

日常修改直接改 `run_28_nodes.sh` / `run_32_nodes.sh` 文件顶部的 Job settings，模型路径、EP、rollout拓扑、批次、长度、steps、Host余量均集中在此；完整Hydra参数位于同文件的`CMD=(python3 -m verl.trainer.main_ppo ...)`。训练日志为任务目录下`train.log`。旧`cluster.py`、`host_memory.py`和对应旧测试已移除，Host检测实现已内嵌进shell。
