# MiniMax M3 VL 在昇腾 128 卡上的 GRPO 训练指南

## 安装环境

按[昇腾 950 安装指南](../../get_start/install_guidance_950.rst)准备各节点的运行环境。

| 组件 | 参考环境 |
| --- | --- |
| 硬件和运行环境 | Linux aarch64，昇腾 950DT，CANN 9.2.0，Python 3.12 |
| PyTorch / torchvision / torch-npu | 2.10.0+cpu / 0.25.0+cpu / 2.10.0.post7 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| Ray / TensorDict / torchdata | 2.59.0 / 0.10.0 / 0.11.0 |
| NumPy / datasets / tokenizers | 2.2.6 / 2.21.0 / 0.23.3 |
| Transformers | 5.24.1 |
| vLLM | 0.33.0+empty |
| vLLM Ascend | `releases/v0.33.0rc` (commit [`5a750bef37c1`](https://github.com/vllm-project/vllm-ascend/commit/5a750bef37c1d07885e76380ffe603dfb92a80d0)) |
| VeOmni | 包含 MiniMax M3 路由回放和原始权重格式导出功能的官方主线版本 |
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

## 准备模型和数据

使用各节点可访问的共享路径。训练采用 EP64，模型的路由专家数必须能被 64 整除。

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

按[多机启动指南](multi-machine_task_startup_practice.rst)搭建 16 节点、每节点 8 卡的 Ray 集群。在头节点运行两步验证。

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=2 trainer.test_freq=-1
```

验证通过后启动正式训练，每 15 步保存一次检查点。

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.save_freq=15 trainer.default_local_dir=/path/to/checkpoints
```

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
