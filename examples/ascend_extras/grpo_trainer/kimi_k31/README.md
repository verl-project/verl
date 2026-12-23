# Kimi K3.1：28机CPU offload GRPO训练

入口：[run_kimi_k31_28_nodes.sh](../../../grpo_trainer/run_kimi_k31_28_nodes.sh)。在已启动的28机Ray集群的主节点容器中执行，每台8张Ascend NPU，共224卡。

默认参数依据历史完成15步的28机运行整理。当前入口使用最新verl和FSDPTurbo原生接口；历史临时通信替换、优化器子类、审计日志及其JSON记录已移除，因此不能将那次15步结果当作精简后入口的验证结果。

| 配置 | 默认值 |
| --- | --- |
| 权重 | 真实完整BF16 checkpoint，93层、896专家、top-k=16 |
| actor / reference | FSDPTurbo，模型dtype为BF16，均开启CPU offload |
| 训练FSDP / EP / expert FSDP | 224 / 112 / 2 |
| 训练专家通信 | `custom_ep_forward_eager`，关闭EP balance和fixed router |
| rollout | vLLM-Ascend，TP8、DP28、EP224，共一个完整模型副本 |
| prompt batch / PPO mini-batch / 每条采样数 | 112 / 112 / 4 |
| prompt / response / 最大序列长度 | 1024 / 2048 / 3072 |
| rollout并发 / batched tokens | 16 / 2500 |
| rollout显存预算 / KV cache | 0.65 / 2 GiB |
| rollout图模式 | `FULL_DECODE_ONLY`，capture sizes为`[4,8,16,28]` |
| 优化器 | FSDPTurbo原生`fsdp_turbo.memory.swap_optimizer.AdamWSwap` |
| 学习率 / 步数 | `1e-5` / 50 |
| 重计算 | 开启，`flatten_inputs=True`、`swap_inputs=False` |
| R3 / activation swap / profiling / checkpoint保存 | 关闭 |

DP28是同一rollout副本内部的数据并行度，不是28份完整模型。训练与推理的专家布局不同，需要转换权重布局。

CPU offload的关键参数已在脚本中直接配置：

```text
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True
actor_rollout_ref.ref.fsdp_config.param_offload=True
actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.cpu_offload=True
```

actor的通用`offload_policy=False`不表示Turbo CPU offload关闭；模型参数卸载与AdamWSwap的优化器状态交换是不同机制。

使用FP32主权重与BF16 rollout时，词嵌入和LM head在all-gather前按rollout dtype转换，减少大词表同步缓冲。CPU主权重、checkpoint导出及模型原有FP32状态的精度不变。

rollout同步只展开本地专家，并显式携带全局专家起始编号；HF checkpoint导出则汇集完整专家，不依赖rollout拓扑。脚本默认关闭checkpoint保存；显式启用时，默认保存到`$OUTPUT/checkpoints`，可用`trainer.default_local_dir`指定独立目录。

## 环境与启动

镜像构建见[Dockerfile.kimi_k31](../../../../docker/ascend/Dockerfile.kimi_k31)和[构建说明](../../../../docker/ascend/kimi_k31/README.md)。每个节点须使用相同环境、声明Ray资源`NPU:8`，并挂载相同的模型、数据和输出路径。脚本不创建容器或启动Ray。

CANN和FLA环境变量直接在启动脚本中初始化，不需要额外的Docker entrypoint。模型必须使用`model_type=kimi_k31`及K31 processor；FSDPTurbo提供原生`KimiK31ProForConditionalGeneration`，rollout使用上游注册的`KimiK31ForConditionalGeneration`。

```bash
export MODEL_PATH=/path/to/full-kimi-k31-bf16
export TRAIN_FILE=/path/to/train.parquet
export TEST_FILE=/path/to/val.parquet
export RAY_ADDRESS=HEAD_IP:PORT
export HCCL_SOCKET_IFNAME=YOUR_CLUSTER_NIC
export GLOO_SOCKET_IFNAME=$HCCL_SOCKET_IFNAME
export OUTPUT=/path/to/outputs/kimi-k31-28nodes

# 只打印最终命令，不启动训练。
bash examples/grpo_trainer/run_kimi_k31_28_nodes.sh --dry-run

# 正式训练；可在脚本顶部修改默认值，或通过环境变量调整。
STEPS=50 bash examples/grpo_trainer/run_kimi_k31_28_nodes.sh
```

所有节点的网卡名称和依赖路径须一致。使用其他CANN安装位置时设置`CANN_ENV_SCRIPT`。额外Hydra参数可以接在脚本后，例：`STEPS=3 bash examples/grpo_trainer/run_kimi_k31_28_nodes.sh actor_rollout_ref.actor.optim.lr=5e-6`。

当前公开源码镜像及精简入口的完整28机训练尚未验收。FP32 master权重单机测试与本脚本默认的历史BF16配置是独立验证项；indexer Q/K dtype修复在FSDPTurbo侧处理，verl不附带或应用SDK补丁。
