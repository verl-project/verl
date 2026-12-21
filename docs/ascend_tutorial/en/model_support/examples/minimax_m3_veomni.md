# MiniMax M3 VL on 32 Ascend 950 (144G) NPUs

## Installation

Prepare each node using the [Ascend 950 installation guide](../../get_start/install_guidance_950.rst).

| Component | Reference environment |
| --- | --- |
| Host | Linux aarch64, 4 × 8 Ascend 950DT (144G HBM / NPU, ~2.2 TiB host RAM / node), CANN 9.2.0, Python 3.12 |
| PyTorch / torchvision / torch-npu | 2.10.0+cpu / 0.25.0+cpu / 2.10.0.post7 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| Ray / TensorDict / torchdata | 2.59.0 / 0.10.0 / 0.11.0 |
| NumPy / datasets / tokenizers | 2.2.6 / 2.21.0 / 0.23.3 |
| Transformers | 5.24.1 |
| vLLM | 0.33.0+empty |
| vLLM Ascend | `releases/v0.33.0rc` (commit [`5a750bef37c1`](https://github.com/vllm-project/vllm-ascend/commit/5a750bef37c1d07885e76380ffe603dfb92a80d0)) |
| VeOmni | Official main with MiniMax M3 router replay (`VeOmni#1611`) and public weight export (`VeOmni#1612`) |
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

## Hardware and parallel configuration

The reference script runs full-parameter GRPO on the 128-expert MiniMax M3.1-Flash BF16 checkpoint (~795.5 GiB) across 4 nodes × 8 Ascend 950DT (144G HBM) NPUs using native VeOmni optimizer state offload (`SwapAdamW`) and R3 router replay.

| Setting | Default value | Notes |
| --- | --- | --- |
| Cluster topology | `4 nodes × 8 Ascend 950 (144G)` (`32 NPUs`) | Requires 144G HBM / NPU and ~2.2 TiB host RAM / node for full-parameter CPU offload |
| Actor / Ref parallelism | `FSDP=32, EP=32, SP=1` | 4 routed experts / NPU for 128-expert checkpoint |
| Optimizer & offload | `optim.state_offload=cpu`, `pin_memory=True`, `frac=0.5` | Native VeOmni SwapAdamW (`param_offload=True`, `optimizer_offload=False`) |
| Weight loading | `broadcast_model_weights_from_rank0=True`, `ep_sharded_stream_load=False` | Rank 0 reads checkpoint once and broadcasts over HCCL to avoid shared-storage contention |
| Rollout parallelism | `1 replica × 32 NPUs` (`TP=8, DP=4, EP=32, PP=1`) | `FULL_DECODE_ONLY`, `gpu_memory_utilization=0.86`, `enable_prefix_caching=True`, R3 enabled |
| Batch & lengths | `train_batch_size=32`, `ppo_mini_batch_size=16`, `rollout.n=8` | 256 responses / step, 2 PPO updates / step; `1024 / 2048 / 3072` token limits |

## Model and data

Use shared paths accessible from every node. Training uses EP32 and requires a routed expert count divisible by 32 (for example, 128 experts in MiniMax M3.1-Flash).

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

Follow the [multi-node guide](multi-machine_task_startup_practice.rst) to start Ray on 4 nodes with 8 NPUs each (binding Ray, Gloo and HCCL to your high-speed data-plane interface). By default, the launcher ships `examples/grpo_trainer/minimax_m3_thp.py` as a Ray worker setup hook (`M3_DISABLE_THP=1`) to disable transparent huge pages per worker.

Run a 2-step smoke check on the head node:

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=2 trainer.test_freq=-1
```

After both steps succeed, start training (optionally enabling periodic checkpointing):

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=100 trainer.save_freq=-1
```

## Reference validation results

Validated with `examples/grpo_trainer/run_minimax_m3_veomni.sh` on **4 × 8 Ascend 950DT (144G HBM)** running full-parameter **MiniMax M3.1-Flash BF16 (128 experts, 795.5 GiB)** on Geo3K (2,101 training prompts) for **79 consecutive GRPO steps** with zero errors or OOMs:

### Training–rollout alignment and convergence (Steps 1–79)

| Metric | Value (Steps 1–79) | Notes |
| --- | --- | --- |
| `critic/rewards/mean` | `0.5372` (first 5 avg) → `0.7017` (last 5 avg) | Single-step peak `0.8191` at Step 74 |
| `training/rollout_probs_diff_mean` | avg `0.00444` (`0.00395–0.00490`) | R3 enabled (`actor.veomni.router_replay.mode=R3`) |
| `training/rollout_actor_probs_pearson_corr` | avg `0.99931` (min `0.99834`) | Tight train–rollout probability correlation across all 79 steps |
| `rollout_corr/kl` | `0.00031–0.00069` (`ppl_ratio ≈ 1.0006`) | Stable across Epoch 1 and Epoch 2 |
| `response_length/mean` | `~1,263` (Steps 1–10) → `~730–780` (steady) | Shorter, cleaner generations as reward climbs |
| `actor/entropy` | `~0.385` → `~0.32–0.36` | Smooth convergence without entropy collapse |

10-step reward progression:

| Step range | Mean `critic/rewards/mean` | Mean `response_length/mean` | Mean `rollout_probs_diff_mean` |
| --- | --- | --- | --- |
| Steps 1–10 | `0.5615` | `1,263` | `0.00464` |
| Steps 11–20 | `0.6585` | `1,013` | `0.00451` |
| Steps 21–30 | `0.6922` | `869` | `0.00447` |
| Steps 31–40 | `0.6982` | `829` | `0.00448` |
| Steps 41–50 | `0.7221` | `737` | `0.00431` |
| Steps 51–60 | `0.7253` | `729` | `0.00443` |
| Steps 61–79 | `0.7079` | `755` | `0.00432` |

### Memory and steady-state performance (Steps 20–79)

- **Peak NPU HBM**: `117.42 GiB` allocated / `135.66 GiB` reserved out of `144 GiB` (flat across all 79 steps).
- **Host RAM**: `~1.9 TiB` used per node (`~310–360 GiB` available out of `2.2 TiB`).
- **Step timing**: `~243.8 s / step` steady state (`gen 78.1 s`, `old_log_prob 53.0 s`, `update_actor 69.0 s`, `update_weights 43.3 s` with `~32.9 s` worker weight sync).
- **Rollout throughput**: `2,564 tok/s` output (`80.1 tok/s/NPU`, 79-step avg `2,777 tok/s` / `86.8 tok/s/NPU`); `3,828 tok/s` total prompt + response (`119.6 tok/s/NPU`).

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
