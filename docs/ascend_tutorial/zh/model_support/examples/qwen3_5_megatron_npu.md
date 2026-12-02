# Qwen3.5 Megatron NPU 使用指南

Last updated: 11/17/2026.

本文用于指导在 Ascend NPU 上使用 verl + Megatron + vLLM 跑通 Qwen3.5-35B-A3B 和 Qwen3.5-122B-A10B、Qwen3.5-397B-A17B GRPO 示例。

## 版本要求

使用 [vLLM NPU 安装脚本](../../../../../scripts/install_vllm_mcore_npu.sh) 中的依赖组合：

| 组件 | 版本 |
| --- | --- |
| Python | 3.12 |
| CANN | 9.2.1 |
| torch / torch_npu | 2.10.0 / 2.10.0.post7 |
| vLLM / vLLM-Ascend | 0.30.0 / 0.30.0 |
| triton-ascend | 3.6.0.post2 |
| transformers | 5.14.1 |
| xgrammar | `>=0.2.1,<1.0.0` |
| Megatron-LM | `core_v0.18.2` |
| MindSpeed / MegatronAdaptor | `26.2.0_core_r0.18.0` |
| Megatron-Bridge | `v0.5.0` |
| MindSpeed-Bridge | `26.2.0_v0.5.0` |

安装脚本同时安装 TransformerEngineNPU 和 MindSpeed-Ops。可以按照
[昇腾安装指南](../../get_start/install_guidance.rst) 安装，或使用与该组合一致的 A3 vLLM 镜像。

> **说明**：该 0.30.0 组合目前存在上游 FastAPI 约束冲突：vLLM 要求 `>=0.133.0,<0.137.0`，vLLM-Ascend 要求 `<0.124.0`，两套未修改的约束无法同时满足。需要可运行环境时，建议改用已发布的 verl v0.9.1 镜像及其 vLLM 0.23.0 配套依赖，或先选定兼容的上游 revision 并用 `pip check` 与推理冒烟测试验证后再构建。

表中为安装脚本使用的源码 ref，不一定等于 `pip show` 显示的发行包版本，例如 `26.2.0_core_r0.18.0` 源码可能产生版本号为 `0.1.0` 或 `0.18.0` 的包，需结合 Git revision 核对。请在与本文档匹配的 checkout 中执行，旧镜像可能缺少所列脚本。

NPU 运行前需在实际训练容器中挂载驱动/CANN 库并加载已安装 CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch, torch_npu; assert torch.npu.is_available(); print(torch.npu.device_count())"
```

## 模型和脚本

| model             | HF model | script |
|-------------------| --- | --- |
| Qwen3.5-35B-A3B   | `Qwen/Qwen3.5-35B-A3B` | `examples/grpo_trainer/run_qwen3_5_35b_megatron.sh` |
| Qwen3.5-122B-A10B | `Qwen/Qwen3.5-122B-A10B` | `examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh` |
| Qwen3.5-397B-A17B | `Qwen/Qwen3.5-397B-A17B` | `examples/grpo_trainer/run_qwen3_5_397b_megatron.sh` |

## 硬件和并行配置

示例脚本默认使用如下 NPU 配置，可以通过同名环境变量覆盖：

| model | nnodes | devices per node | TP | PP | CP | EP | ETP | GEN_DP | GEN_TP | GEN_EP |
| --- |--------| --- | --- | --- | --- |----| --- |---|----|----|
| Qwen3.5-35B-A3B | 1 | 16 | 2 | 2 | 1 | 8  | 1 | 1 | 8 | 1 |
| Qwen3.5-122B-A10B | 4 | 16 | 2 | 4 | 1 | 16 | 1 | 16 | 2 | 32 |
| Qwen3.5-397B-A17B | 16 | 16 | 2 | 4 | 1 | 64 | 1 | 16 | 16 | 256 |

以上为参考配置，不表示每台服务器均有 16 个设备。`NDEVICES_PER_NODE` 与 Ray 的 `NPUS_PER_NODE` 均需设置为实际可见逻辑 NPU 数，并重新核对 TP/PP/CP/EP、world size 与 batch 的整除和内存条件。不能只减少设备数而忽略模型内存需求，大模型仍需多节点。

## 数据和模型准备

脚本默认使用 Geo3K 数据集，并会下载到 `$HOME/data/geo3k`：

```bash
hf download tyzhu/geo3k --repo-type dataset --local-dir $HOME/data/geo3k
```

模型权重可以使用 Hugging Face 模型名，也可以提前下载到本地路径：

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir /path/to/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-122B-A10B --local-dir /path/to/Qwen3.5-122B-A10B
hf download Qwen/Qwen3.5-397B-A17B --local-dir /path/to/Qwen3.5-397B-A17B
```

`$HOME/data/geo3k` 为示例下载位置，已有数据可用下文的训练/测试变量覆盖。所有 `/path/to/...` 都必须替换为包含对应 `config.json`、tokenizer 和权重的实际模型目录，只需下载计划运行的模型。脚本的 NPU 分支直接使用当前 Python 环境，GPU 分支才使用 `uv run`。

## 启动训练

训练前需要先启动 Ray 集群。通用多节点说明可参考 [Multinode Training](../../../../start/multinode.rst)，Ascend 多节点脚本示例可参考 [昇腾 SGLang 最佳实践](ascend_sglang_best_practices.rst)。

最小启动方式如下，单机任务只需要执行 head 节点命令；多机任务需要在其他节点执行 worker 节点命令。`MASTER_ADDR` 在所有节点上保持一致，`CURRENT_IP` 设置为当前节点 IP。

```bash
: "${MASTER_ADDR:?Export the head node IPv4 address}"
: "${CURRENT_IP:?Export this node IPv4 address}"
: "${NPUS_PER_NODE:?Export the visible logical NPU count}"

# head node
ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'

# worker nodes, only needed for multi-node jobs
ray start --address="$MASTER_ADDR:6766" --node-ip-address=$CURRENT_IP --resources='{"NPU": '$NPUS_PER_NODE'}'

ray status
```

通过 `ray status` 确认 NPU 资源数量符合预期后，在主节点执行训练脚本。Qwen3.5-35B-A3B 默认需要 16 个 NPU 资源，Qwen3.5-122B-A10B 默认需要 64 个 NPU 资源。

### Qwen3.5-35B-A3B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-35B-A3B

bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh
```

如果需要覆盖数据路径：

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-35B-A3B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh
```

### Qwen3.5-122B-A10B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-122B-A10B

bash examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh
```

如果需要覆盖数据、保存路径或并行配置：

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-122B-A10B \
train_files=/path/to/train.parquet \
test_files=/path/to/test.parquet \
save_path=/path/to/checkpoints \
NDEVICES_PER_NODE=16 \
nnodes=4 \
bash examples/grpo_trainer/run_qwen3_5_122b_a10b_megatron.sh
```

### Qwen3.5-397B-A17B

```bash
export DEVICE=npu
export HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B

bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

如果需要覆盖数据、保存路径或并行配置：

```bash
DEVICE=npu \
HF_MODEL_PATH=/path/to/Qwen3.5-397B-A17B \
train_path=/path/to/train.parquet \
test_path=/path/to/test.parquet \
save_path=/path/to/checkpoints \
NDEVICES_PER_NODE=16 \
nnodes=16 \
bash examples/grpo_trainer/run_qwen3_5_397b_megatron.sh
```

## 注意事项

- 脚本会通过 `torch_npu` 自动识别 NPU 环境；如需手动指定，设置 `DEVICE=npu`。
- 35B 脚本的 NPU 分支会额外设置 `use_remove_padding=True`、`use_dynamic_bsz=True` 以开启 packed sequence（配合 MindSpeed-Bridge 与 `use_ascend_gdn=True`），而 122B/397B 脚本未追加该覆盖，仍保持 `use_remove_padding=False` 和 `use_dynamic_bsz=False`；CUDA 路径三个示例均不使用 packed sequence。
- NPU 分支会设置 `use_flash_attn=True`、`moe_token_dispatcher_type=alltoall` 等 Ascend 适配参数。
