# MiniMax M3 VL on 128 Ascend NPUs

## Installation

Prepare each node using the [Ascend 950 installation guide](../../get_start/install_guidance_950.rst).

| Component | Reference environment |
| --- | --- |
| Host | Linux aarch64, Ascend 950DT, CANN 9.2.0, Python 3.12 |
| PyTorch / torchvision / torch-npu | 2.10.0+cpu / 0.25.0+cpu / 2.10.0.post7 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| Ray / TensorDict / torchdata | 2.59.0 / 0.10.0 / 0.11.0 |
| NumPy / datasets / tokenizers | 2.2.6 / 2.21.0 / 0.23.3 |
| Transformers | 5.24.1 |
| vLLM | 0.33.0+empty |
| vLLM Ascend | `releases/v0.33.0rc` (commit [`5a750bef37c1`](https://github.com/vllm-project/vllm-ascend/commit/5a750bef37c1d07885e76380ffe603dfb92a80d0)) |
| VeOmni | Official main with MiniMax M3 router replay and public weight export |
| verl | Official main with the MiniMax M3 VL launcher and processor support |

Use an Ascend environment with the verl, VeOmni and Geo3K runtime dependencies already installed. `--no-deps` installs only the two source packages and keeps Transformers 5.24.1 in place. Run subsequent commands from the verl repository root.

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

## Model and data

Use shared paths accessible from every node. Training uses EP64 and requires a routed expert count divisible by 64.

```bash
export MODEL_PATH=/path/to/minimax-m3
export DATA_DIR=/path/to/geo3k
```

Skip preprocessing if you already have `train.parquet` and `val.parquet`.

```bash
mkdir -p "$DATA_DIR"
python examples/data_preprocess/geo3k.py --local_save_dir "$DATA_DIR"
export VAL_FILE="$DATA_DIR/test.parquet"
```

## Launch training

MiniMax M3 currently supports only full weight synchronization. Keep the script default `actor_rollout_ref.rollout.checkpoint_engine.backend=naive`. Delta synchronization and sharded weight export are unsupported. For host shared-memory transfers, each bucket must fit the largest exported tensor.

Follow the [multi-node guide](multi-machine_task_startup_practice.rst) to start Ray on 16 nodes with eight NPUs each. Run two steps on the head node.

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=2 trainer.test_freq=-1
```

After both steps succeed, start training with checkpointing every 15 steps.

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.save_freq=15 trainer.default_local_dir=/path/to/checkpoints
```

## Optional settings and checks

The launcher uses the built-in reward by default. To enable M3 format scoring for Geo3K, append these arguments and make the file accessible to reward workers.

```bash
reward.custom_reward_function.path="$(pwd)/examples/rewards/custome_reward_fn/m3_geo3k_reward.py" \
reward.custom_reward_function.name=compute_score
```

This recipe supports images only. To compare training and rollout image token IDs, run this test on an idle node with sufficient accelerator memory.

```bash
VERL_M3_MODEL_PATH="$MODEL_PATH" VERL_M3_TP_SIZE=8 \
    python -m pytest -q tests/workers/rollout/rollout_vllm/test_m3_prompt_alignment.py
```
