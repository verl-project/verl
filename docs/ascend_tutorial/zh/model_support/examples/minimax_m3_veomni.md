# MiniMax M3 VL 在昇腾 950（144G）32 卡上的 GRPO 训练指南

## 安装环境

按[昇腾 950 安装指南](../../get_start/install_guidance_950.rst)准备各节点的运行环境。

| 组件 | 参考环境 |
| --- | --- |
| 硬件和运行环境 | Linux aarch64，4 × 8 昇腾 950DT（单卡 144G HBM，单机约 2.2 TiB 主机内存），CANN 9.2.0，Python 3.12 |
| PyTorch / torchvision / torch-npu | 2.10.0+cpu / 0.25.0+cpu / 2.10.0.post7 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| Ray / TensorDict / torchdata | 2.59.0 / 0.10.0 / 0.11.0 |
| NumPy / datasets / tokenizers | 2.2.6 / 2.21.0 / 0.23.3 |
| Transformers | 5.24.1 |
| vLLM | 0.33.0+empty |
| vLLM Ascend | `releases/v0.33.0rc` (commit [`5a750bef37c1`](https://github.com/vllm-project/vllm-ascend/commit/5a750bef37c1d07885e76380ffe603dfb92a80d0)) |
| VeOmni | 包含 MiniMax M3 路由回放（`VeOmni#1611`）和原始权重格式导出（`VeOmni#1612`）的官方主线版本 |
| verl | 包含 MiniMax M3 VL 训练脚本和 Processor 适配的官方主线版本 |

仅在已装好 verl、VeOmni 和 Geo3K 运行依赖的昇腾环境中执行以下命令。`--no-deps` 只更新两个源码包，保留环境中的 Transformers 5.24.1。后续命令在 verl 根目录执行。

```bash
git clone https://github.com/verl-project/verl.git
git clone https://github.com/ByteDance-Seed/VeOmni.git
python -m pip install --no-deps -e ./verl -e ./VeOmni
cd verl
python - <<'PY'
from verl.trainer import main_ppo
from verl.workers.engine.veomni import transformer_impl
import transformers, vllm, vllm_ascend, mathruler
print(transformers.__version__, vllm.__version__)
PY
```

## 硬件与并行配置

示例脚本在 **4 机 × 8 卡昇腾 950DT（144G HBM）** 上运行 128 专家全参 MiniMax M3.1-Flash BF16（约 795.5 GiB）的 GRPO 训练，启用 VeOmni 原生优化器状态卸载（`SwapAdamW`）和 R3 路由回放。

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| 集群规模 | `4 机 × 8 卡昇腾 950（144G）`（`32 NPUs`） | 需单卡 144G HBM 及单机约 2.2 TiB 主机内存以支撑全参 CPU 卸载 |
| Actor / Ref 并行 | `FSDP=32, EP=32, SP=1` | 128 专家模型下每卡承载 4 个路由专家 |
| 优化器与卸载 | `optim.state_offload=cpu`、`pin_memory=True`、`frac=0.5` | VeOmni 原生 SwapAdamW（`param_offload=True`、`optimizer_offload=False`） |
| 权重加载 | `broadcast_model_weights_from_rank0=True`、`ep_sharded_stream_load=False` | 仅 Rank 0 读取一次权重并经 HCCL 广播，避免共享存储并发拥塞 |
| Rollout 并行 | `1 副本 × 32 卡`（`TP=8, DP=4, EP=32, PP=1`） | `FULL_DECODE_ONLY`、`gpu_memory_utilization=0.86`、`enable_prefix_caching=True`、开启 R3 |
| Batch 与长度 | `train_batch_size=32`、`ppo_mini_batch_size=16`、`rollout.n=8` | 每步 256 条响应、2 次 PPO 更新；长度上限 `1024 / 2048 / 3072` |

## 准备模型和数据

使用各节点可访问的共享路径。训练采用 EP32，模型的路由专家数必须能被 32 整除（例如 MiniMax M3.1-Flash 的 128 个专家）。

```bash
export MODEL_PATH=/path/to/minimax-m3
export DATA_DIR=/path/to/geo3k
```

已有 `train.parquet` 和 `val.parquet` 时跳过以下步骤。

```bash
mkdir -p "$DATA_DIR"
python examples/data_preprocess/geo3k.py --local_save_dir "$DATA_DIR"
export VAL_FILE="$DATA_DIR/test.parquet"
```

## 启动训练

MiniMax M3 目前仅支持全量权重同步，请保留脚本默认的 `actor_rollout_ref.rollout.checkpoint_engine.backend=naive`。暂不支持 Delta 增量同步和分片导出。使用主机共享内存传输时，单个分桶必须能容纳最大的导出张量。

按[多机启动指南](multi-machine_task_startup_practice.rst)搭建 4 节点、每节点 8 卡的 Ray 集群（建议将 Ray、Gloo 和 HCCL 绑定到高速数据面网卡）。脚本默认通过 `examples/grpo_trainer/minimax_m3_thp.py` 作为 Ray Worker 启动钩子（`M3_DISABLE_THP=1`）禁用透明大页（THP）。

在头节点先运行两步验证：

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=2 trainer.test_freq=-1
```

验证通过后启动正式训练（可按需开启周期性检查点保存）：

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=100 trainer.save_freq=-1
```

## 参考验证结果

使用 `examples/grpo_trainer/run_minimax_m3_veomni.sh` 在 **4 × 8 昇腾 950DT（144G HBM）** 上基于全参 **MiniMax M3.1-Flash BF16（128 专家，795.5 GiB）** 与 Geo3K（2,101 条训练样本）连续完成 **79 步 GRPO 训练**，全程零报错、无 OOM：

### 训练-推理对齐与收敛表现（Step 1–79）

| 指标 | 实测结果（Step 1–79） | 说明 |
| --- | --- | --- |
| `critic/rewards/mean` | `0.5372`（前 5 步均值）→ `0.7017`（后 5 步均值） | 单步峰值 `0.8191`（Step 74） |
| `training/rollout_probs_diff_mean` | 均值 `0.00444`（`0.00395–0.00490`） | 开启 R3（`actor.veomni.router_replay.mode=R3`） |
| `training/rollout_actor_probs_pearson_corr` | 均值 `0.99931`（最低 `0.99834`） | 全程 79 步训练与推理概率高度一致 |
| `rollout_corr/kl` | `0.00031–0.00069`（`ppl_ratio ≈ 1.0006`） | 跨 Epoch 1 与 Epoch 2 保持稳定 |
| `response_length/mean` | `~1,263`（Step 1–10）→ `~730–780`（稳态） | 随 Reward 上升输出更精炼 |
| `actor/entropy` | `~0.385` → `~0.32–0.36` | 平滑收敛，无熵坍塌 |

每 10 步阶段性收敛趋势：

| 步数区间 | `critic/rewards/mean` 均值 | `response_length/mean` 均值 | `rollout_probs_diff_mean` 均值 |
| --- | --- | --- | --- |
| Step 1–10 | `0.5615` | `1,263` | `0.00464` |
| Step 11–20 | `0.6585` | `1,013` | `0.00451` |
| Step 21–30 | `0.6922` | `869` | `0.00447` |
| Step 31–40 | `0.6982` | `829` | `0.00448` |
| Step 41–50 | `0.7221` | `737` | `0.00431` |
| Step 51–60 | `0.7253` | `729` | `0.00443` |
| Step 61–79 | `0.7079` | `755` | `0.00432` |

### 显存占用与稳态性能（Step 20–79）

- **NPU HBM 峰值**：已分配 `117.42 GiB` / 已预留 `135.66 GiB`（上限 `144 GiB`，79 步全程平稳无增长）。
- **主机内存占用**：单机约 `1.9 TiB`（2.2 TiB 总内存中稳定剩余约 `310–360 GiB`）。
- **单步稳态耗时**：约 `243.8 s / step`（`gen 78.1 s`、`old_log_prob 53.0 s`、`update_actor 69.0 s`、`update_weights 43.3 s`，其中 worker 权重同步约 `32.9 s`）。
- **Rollout 吞吐**：纯输出 `2,564 tok/s`（`80.1 tok/s/卡`，全 79 步均值 `2,777 tok/s` / `86.8 tok/s/卡`）；Prompt + Response 总计 `3,828 tok/s`（`119.6 tok/s/卡`）。

## 可选配置与检查

脚本默认使用内置奖励。要启用 M3 的 Geo3K 格式评分，请在启动命令末尾追加以下参数，并确保奖励进程能访问该文件。

```bash
reward.custom_reward_function.path="$(pwd)/examples/rewards/custome_reward_fn/m3_geo3k_reward.py" \
reward.custom_reward_function.name=compute_score
```

本示例仅支持图像输入。需要检查训练和推理的图像 Token 是否对齐时，在有足够显存的空闲节点运行以下测试。

```bash
VERL_M3_MODEL_PATH="$MODEL_PATH" VERL_M3_TP_SIZE=8 \
    python -m pytest -q tests/workers/rollout/rollout_vllm/test_m3_prompt_alignment.py
```
