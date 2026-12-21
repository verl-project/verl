# Kimi K3.1：28机CPU offload GRPO训练

Last updated: 2026-12-19

本说明以实际完成15步的`kimi28-real-20261129/train-r17`为基准：28机、每机8张Ascend NPU，共224卡，加载93层、896专家、top-k=16的完整BF16权重，actor和reference均开启FSDPTurbo CPU offload。

统一入口：[examples/grpo_trainer/run_kimi_k31_28_nodes.sh](../../../grpo_trainer/run_kimi_k31_28_nodes.sh)。环境变量、最终训练参数，以及当时使用的通信、权重导出和优化器兼容代码均放在这个shell中。

**本版按当前要求关闭profiling和checkpoint保存。**其余训练参数对齐r17记录。

## 基准来源

当时实际启动的脚本是：

```text
/mnt/share/g00815994/kimi-k31/runtime-multinode/kimi28-real-20261129/run-kimi-k31-28nodes-real-offload-50steps.sh
```

核对依据是该作业保存的`train-r17/argv.bin`、`run-configuration-proof-r17.json`、`step-metrics-r17.json`和`final-run-report-r17.json`，而不是其他参数方案脚本的默认值。

原计划训练50步；实际完成15步后，于2026-11-30北京时间08:55按用户指定的截止时间停止。这次运行不代表完成了50步，也没有触发第50步的checkpoint保存。

仓库内的[r17_28_nodes_reference.json](r17_28_nodes_reference.json)记录原始参数、原脚本和argv的SHA-256、完成步数及本版明确调整的项目。输出路径和通信store命名已改为按新任务隔离；当前入口使用本checkout的verl代码，重构/rebase后的完整28机训练尚未重新验收。

## 训练与并行配置

| 项目 | r17基准及当前入口 |
| --- | --- |
| 节点 / 设备 | 28 × 8 = 224卡；历史运行环境为Ascend 950DT、每卡96 GiB HBM |
| 权重 | 完整BF16 checkpoint，93层、896专家、top-k=16；真实权重初始化 |
| actor / reference后端 | FSDPTurbo，模型dtype为`bfloat16` |
| FSDP / EP / expert FSDP | 224 / 112 / 2，Ulysses=1 |
| 训练EP rank的专家数 | 896 / 112 = 8个，专家参数再按expert FSDP=2分片 |
| actor / reference dispatcher | **`custom_ep_forward_eager`**，EP balance关闭，`fixed_router=False` |
| rollout | vLLM + vLLM-Ascend，TP=8、DP=28、EP=224，共1个完整模型副本 |
| rollout EP rank的专家数 | 896 / 224 = 4个；`enable_ep_weight_filter=True` |
| rollout权重加载 | `load_format=auto` |
| prompt batch / PPO mini-batch | 均为112，每个prompt采样4条，展开后为448条样本 |
| prompt / response上限 | 1024 / 2048，`max_model_len=3072` |
| rollout并发 / batched token预算 | `max_num_seqs=16`，`max_num_batched_tokens=2500` |
| rollout显存配置 | `gpu_memory_utilization=0.65`，显式KV cache预算2 GiB |
| 优化器 | 当时使用的`k31_fast_swap_optimizer.AdamWSwap`，兼容模块已内嵌到shell |
| 学习率 / 默认训练步数 | `1e-5` / 50步，可用`--steps`修改 |
| R3 / 初始化 | R3关闭，`VERL_KIMI_MOCK_ROLLOUT=0` |
| activation swap / pinned memory | 关闭；重计算输入不交换到CPU |
| 重计算 | FSDPTurbo重计算开启，`flatten_inputs=True`、`swap_inputs=False` |
| 输入与batch | packed输入、动态batch；`KIMI_TRAIN_TEXT_ONLY=1` |
| rollout图模式 | `enforce_eager=False`、`FULL_DECODE_ONLY`，capture sizes为`[4,8,16,28]` |
| rollout sleep / 权重同步 | level 2，1024 MiB bucket，直接导出和传输分片权重 |
| NPU allocator | `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False` |
| 本版profiling / checkpoint保存 | 关闭：`global_profiler.tool=null`、各role profiler关闭、`save_freq=-1` |

本次集成不包含Kimi专用R3回放。路由ID、专家混合权重回放及其数据传输扩展已拆出，留待独立评审；训练使用FSDPTurbo原生DSA/MoE前向。原有Megatron、VeOmni的路由回放支持保持上游行为。

本次模型适配仅支持`model_type=kimi_k31`及原生`KimiK31Processor`，不包含K3模型分支或旧processor类名兼容。适配类、图像logit对齐、停止条件和流式加载函数统一使用K31命名。

DP28是rollout完整副本内部的数据并行度，不是28份完整模型副本。训练与rollout的专家布局不同，仍需要权重布局转换。

### CPU offload以最终参数为准

r17保存的实际参数为：

```text
actor.fsdp_config.param_offload=True
actor.fsdp_config.offload_policy=False
actor.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True

ref.fsdp_config.param_offload=True
ref.fsdp_config.offload_policy=True
ref.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True
```

这里的`actor`和`ref`均省略了公共前缀`actor_rollout_ref.`。actor的通用`offload_policy=False`不表示Turbo CPU offload关闭；判断这一版应同时核对`param_offload`和Turbo `fsdp_plan.cpu_offload`。优化器使用AdamWSwap，与FSDP模型参数的CPU offload是不同机制。

## 运行环境

验证环境的镜像构建入口见[docker/ascend/kimi_k31/README.md](../../../../docker/ascend/kimi_k31/README.md)及[Dockerfile.kimi_k31](../../../../docker/ascend/Dockerfile.kimi_k31)。它基于官方 vLLM-Ascend 950DT 镜像从公开源码构建后端；新镜像的构建和训练验证仍在进行，不能沿用旧快照的验证结论。模型和数据不打入镜像。

入口连接已经准备好的28机Ray集群。每个节点需要声明`NPU:8`、设备空闲，并能访问相同的模型、数据、依赖和任务输出目录。脚本不创建容器、不选择节点，也不启动或停止Ray。

需要准备与历史运行兼容的CANN 9.2、PyTorch/torch-npu、vLLM 0.30、包含K3.1支持的vLLM-Ascend，以及FSDPTurbo main `1b62e3cd451fc6a8a4e5a99e9f41cb2c11572407`的原生`KimiK31ProForConditionalGeneration`、`custom_ep_forward_eager`和AdamWSwap接口。训练engine直接构造原生模型，不再维护独立的Kimi模型类或旧版命名兼容分支。训练依赖AscendC的DSA/SFA、KDA、causal convolution、attention residual和SiTU算子。最新Turbo的KDA接口需配套`flash-linear-attention-npu-a5==26.11.0`；历史26.9开发包不满足反向接口。当前main还需本次验证发现的DSA融合调用key dtype修复，该依赖补丁单独保留在FSDPTurbo工作区，不在verl中复制算子实现。

| 内容 | 默认路径或配置方式 |
| --- | --- |
| 资源根目录 | `KIMI_BACKEND_ROOT=/mnt/share/g00815994/kimi-k31` |
| verl代码 | 从入口位置自动定位仓库根目录；可用`VERL_REPO_ROOT`覆盖 |
| CANN环境脚本 | `/home/cann/920_b111/ascend-toolkit/set_env.sh`；可用`CANN_ENV_SCRIPT`覆盖 |
| FSDPTurbo | `$ROOT/FSDPTurbo`；可用`FSDP_TURBO_ROOT`覆盖 |
| vLLM / vLLM-Ascend | `$ROOT/runtime-verify3/vllm`、`$ROOT/runtime-verify3/vllm-ascend` |
| native-96训练算子根目录 | `/mnt/share/z00951140/ws/training-turbo-kimi/runtime` |
| 历史容器driver库视图 | `/tmp/kimi28-host-driver`；可用`KIMI_R17_DRIVER_ROOT`覆盖，需在所有节点准备 |
| 完整BF16 checkpoint | `$ROOT/runtime-multinode/results/k31-128p-dapo-midnight-20261119/model-bf16` |
| 训练 / 验证数据 | 同一目录下的`dapo-train.parquet`、`dapo-val.parquet` |

本入口选择eager dispatcher；不包含MC2/UDMA实验与扩展加载。

r17运行时还使用了NPU P2P token交换、packed专家权重导出、原生EP权重过滤检查，以及共享FileStore和进程组启动rendezvous。入口会在每个新输出目录下生成`r17-runtime/python-site`并将这些必要兼容模块传给worker；profiling与显存快照观察代码不启用。通信store放在当前输出目录下，不复用历史r17的store文件。

## 启动

在driver节点的已准备容器内设置入口路径：

```bash
REPO=/mnt/share/g00815994/kimi-k31/kimi31-verl-main-migration-20261105
LAUNCH="$REPO/examples/grpo_trainer/run_kimi_k31_28_nodes.sh"
```

### 1. 查看计划

```bash
bash "$LAUNCH" plan
```

`plan`不读取真实checkpoint、不连接Ray、不加载模型，也不创建训练输出目录。默认应得到28节点、224卡、actor EP112/eFSDP2、rollout TP8/DP28/EP224和50步的计划。

### 2. 核对最终命令

将下面的地址与网卡替换为当前集群的实际值。历史r17 driver使用Ray地址`172.27.9.101:31328`，HCCL/Gloo均使用`data0.172`；重新启动前需确认它们仍适用于本次集群。

```bash
RAY_HEAD=your_ray_head_ip:your_ray_port
HCCL_NIC=your_hccl_interface
GLOO_NIC=your_gloo_interface

bash "$LAUNCH" dry-run \
  --ray-address "$RAY_HEAD" \
  --hccl-ifname "$HCCL_NIC" \
  --gloo-ifname "$GLOO_NIC" \
  --output /mnt/share/g00815994/kimi-k31/runtime-multinode/results/k31-r17-dryrun
```

`dry-run`会读取完整模型配置和分片索引、验证权重文件、加载运行环境、检查native-96算子库路径，并生成`plan.json`、`command.txt`、`argv.bin`和任务私有的兼容模块。它不连接Ray、不执行逐节点预检查，也不启动训练。仅查看参数方案时使用`plan`。

### 3. 运行

使用尚不存在的新输出目录，不复用上一步的dry-run目录：

```bash
bash "$LAUNCH" run \
  --ray-address "$RAY_HEAD" \
  --hccl-ifname "$HCCL_NIC" \
  --gloo-ifname "$GLOO_NIC" \
  --steps 50 \
  --output /mnt/share/g00815994/kimi-k31/runtime-multinode/results/k31-r17-run
```

`run`会检查完整checkpoint、28个存活Ray节点、每节点8张空闲NPU、网络接口和Host/cgroup内存余量，检查训练算子后端，然后执行训练命令。本版不采集profiling、不保存checkpoint。

默认模型和数据路径在命令行参数解析前生成。更换资源根目录时，同时显式设置`--model`、`TRAIN_FILE`和`TEST_FILE`，并按部署调整CANN、vLLM、算子和driver库路径。batch、学习率等可在脚本顶部调整；步数、模型、拓扑和输出路径可用对应命令行参数修改。

## 内存门槛与输出

Host内存预算沿用r17的5S公式：`S=完整BF16权重字节数/28/2^30`，每机可用内存门槛为`S×5×1.25+64 GiB`，默认约1219.89 GiB。这是容量检查公式，不是实测峰值。`run`取`MemAvailable`与可见cgroup内存余量中的较小值；不能用总RAM或swap代替当前可用RAM。

任务目录中的`plan.json`记录配置计划，`command.txt`和`argv.bin`记录最终命令，`node-preflight.json`记录逐节点检查，`train.log`记录driver日志，`r17-runtime/`保存本次任务的通信store和兼容模块。

历史r17完成15步的事实与本次代码适配分开记录：当前checkout沿用其训练配置并按要求关闭profiling和保存，但尚未在重构/rebase后的代码上完整重跑28机。参数核对和静态检查不能替代这项运行验收。

模型内部展开图片后，动态分批、DP负载均衡、packed padding和prompt预算按实际decoder位置计数；PPO的response mask、标签及loss分母仍使用原始token。视觉SP路径仍保留显式限制。

开启checkpoint时使用verl标准FSDP checkpoint manager。训练engine保留packed专家分片格式；本入口AdamWSwap通过自身的`state_dict()`/`load_state_dict()`保存CPU上的有效moment，避免序列化已释放存储的设备占位tensor。该入口的optimizer checkpoint仅支持本地CPU swap状态，不支持远程optimizer backend。
