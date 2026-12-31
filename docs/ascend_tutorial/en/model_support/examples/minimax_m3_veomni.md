# GRPO Training Guide for MiniMax M3 VL on 32 Ascend 950 (144G) Devices

Last updated: 12/25/2026.

## Installing the Environment

Follow the [Ascend 950 Installation Guide](../../get_start/install_guidance_950.rst) to prepare the runtime environment for each node.

| Component | Reference Environment |
| --- | --- |
| Hardware and runtime environment | Linux aarch64, 4 × 8 Ascend 950DT (144G HBM per device, approximately 2.2 TiB host memory per machine), CANN 9.2.0, Python 3.12 |
| PyTorch / torchvision / torch-npu | 2.10.0+cpu / 0.25.0+cpu / 2.10.0.post7 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 |
| Ray / TensorDict / torchdata | 2.59.0 / 0.10.0 / 0.11.0 |
| NumPy / datasets / tokenizers | 2.2.6 / 2.21.0 / 0.23.3 |
| Transformers | 5.24.1 |
| vLLM | 0.33.0+empty |
| vLLM Ascend | `releases/v0.33.0rc` (commit [`5a750bef37c1`](https://github.com/vllm-project/vllm-ascend/commit/5a750bef37c1d07885e76380ffe603dfb92a80d0)) |
| VeOmni | The official main branch version that includes MiniMax M3 routing replay (`VeOmni#1611`) and original weight format export (`VeOmni#1612`) |
| verl | The official main branch version that includes MiniMax M3 VL training scripts and Processor adaptation |

Run the following commands only in an Ascend environment where the runtime dependencies for verl, VeOmni, and Geo3K are already installed. `--no-deps` only updates the two source packages, preserving Transformers 5.24.1 in the environment. Run the subsequent commands in the verl root directory.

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

## Hardware and Parallel Configuration

The example script runs GRPO training of the 128-expert full-parameter MiniMax M3.1-Flash BF16 model (approximately 795.5 GiB) on **4 machines × 8 devices Ascend 950DT (144G HBM)**, enabling VeOmni native optimizer state offloading (`SwapAdamW`) and R3 routing replay.

| Configuration option | Default value | Description |
| --- | --- | --- |
| Cluster scale | `4 machines × 8 devices Ascend 950 (144G)` (`32 NPUs`) | Requires 144G HBM per device and approximately 2.2 TiB host memory per machine to support full-parameter CPU offloading |
| Actor / Ref parallelism | `FSDP=32, EP=32, SP=1` | With 128 experts, each device hosts 4 routing experts |
| Optimizer and offloading | `optim.state_offload=cpu`, `pin_memory=True`, `frac=0.5` | VeOmni native SwapAdamW (`param_offload=True`, `optimizer_offload=False`) |
| Weight loading | `broadcast_model_weights_from_rank0=True`, `ep_sharded_stream_load=False` | Only Rank 0 reads the weights once and broadcasts them through HCCL, avoiding shared storage concurrency congestion |
| Rollout parallelism | `1 replica × 32 devices` (`TP=8, DP=4, EP=32, PP=1`) | `FULL_DECODE_ONLY`, `gpu_memory_utilization=0.86`, `enable_prefix_caching=True`, R3 enabled |
| Batch and length | `train_batch_size=32`, `ppo_mini_batch_size=16`, `rollout.n=8` | 256 responses per step, 2 PPO updates; length upper limit `1024 / 2048 / 3072` |

## Prepare the model and data

This sample only supports image input. Use a shared path accessible by all nodes. Training uses EP32, and the number of routed experts in the model must be divisible by 32 (for example, the 128 experts of MiniMax M3.1-Flash).

```bash
export MODEL_PATH=/path/to/minimax-m3
export DATA_DIR=/path/to/geo3k
```

If `train.parquet` and `test.parquet` already exist, you can skip preprocessing. To use a different validation file, set `VAL_FILE`.

```bash
mkdir -p "$DATA_DIR"
python examples/data_preprocess/geo3k.py --local_save_dir "$DATA_DIR"
```

The preprocessing script sets `data_source` to `hiyouga/geometry3k`, and verl automatically calls the [built-in Geo3K reward function](https://github.com/verl-project/verl/blob/main/verl/experimental/reward_loop/reward_score/geo3k.py). When M3 uses the `<mm:think>` tag, a correct `\boxed{}` answer still receives 0.9 points. The additional 0.1-point format reward requires using the `

## Start training

MiniMax M3 currently supports only full weight synchronization. Keep the default `actor_rollout_ref.rollout.checkpoint_engine.backend=naive` in the script. It currently does not support Delta incremental synchronization or shard export. When you use host shared memory transfer, a single bucket must accommodate the largest exported tensor.

Follow the [multi-machine startup guide](multi-machine_task_startup_practice.rst) to set up a Ray cluster with 4 nodes and 8 devices per node. We recommend binding Ray, Gloo, and HCCL to the high-speed data plane network interface card.

First, run the two-step verification on the head node:

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=2 trainer.test_freq=-1
```

After the verification is successful, start the formal training (you can enable periodic checkpoint saving as needed):

```bash
bash examples/grpo_trainer/run_minimax_m3_veomni.sh trainer.total_training_steps=100 trainer.save_freq=-1
```

## Reference Verification Results

Using `examples/grpo_trainer/run_minimax_m3_veomni.sh`, you can continuously complete **79 steps of GRPO training** on **4 × 8 Ascend 950DT (144G HBM)** with full-parameter **MiniMax M3.1-Flash BF16 (128 experts, 795.5 GiB)** and Geo3K (2,101 training samples), with zero errors and no OOM throughout:

### Training-Inference Alignment and Convergence Performance (Step 1–79)

| Metric | Measured Result (Step 1–79) | Description |
| --- | --- | --- |
| `critic/rewards/mean` | `0.5372` (mean of the first 5 steps) → `0.7017` (mean of the last 5 steps) | Single-step peak `0.8191` (Step 74) |
| `training/rollout_probs_diff_mean` | Mean `0.00444` (`0.00395–0.00490`) | R3 enabled (`actor.veomni.router_replay.mode=R3`) |
| `training/rollout_actor_probs_pearson_corr` | Mean `0.99931` (minimum `0.99834`) | Training and inference probabilities remain highly consistent across all 79 steps |
| `rollout_corr/kl` | `0.00031–0.00069` (`ppl_ratio ≈ 1.0006`) | Stable across Epoch 1 and Epoch 2 |
| `response_length/mean` | `~1,263` (Step 1–10) → `~730–780` (steady state) | Output becomes more concise as the reward increases |
| `actor/entropy` | `~0.385` → `~0.32–0.36` | Smooth convergence, no entropy collapse |

Periodic convergence trend every 10 steps:

| Step range | `critic/rewards/mean` average | `response_length/mean` average | `rollout_probs_diff_mean` average |
| --- | --- | --- | --- |
| Step 1–10 | `0.5615` | `1,263` | `0.00464` |
| Step 11–20 | `0.6585` | `1,013` | `0.00451` |
| Step 21–30 | `0.6922` | `869` | `0.00447` |
| Step 31–40 | `0.6982` | `829` | `0.00448` |
| Step 41–50 | `0.7221` | `737` | `0.00431` |
| Step 51–60 | `0.7253` | `729` | `0.00443` |
| Step 61–79 | `0.7079` | `755` | `0.00432` |

### Device Memory Usage and Steady-State Performance (Step 20–79)

- **NPU HBM peak**: Allocated `117.42 GiB` / Reserved `135.66 GiB` (upper limit `144 GiB`, stable across all 79 steps with no growth).
- **Host memory usage**: Approximately `1.9 TiB` per machine (approximately `310–360 GiB` consistently remaining out of 2.2 TiB total memory).
- **Steady-state time per step**: Approximately `243.8 s / step` (`gen 78.1 s`, `old_log_prob 53.0 s`, `update_actor 69.0 s`, `update_weights 43.3 s`, of which worker weight synchronization takes approximately `32.9 s`).
- **Rollout throughput**: Pure output `2,564 tok/s` (`80.1 tok/s/device`, average across all 79 steps `2,777 tok/s` / `86.8 tok/s/device`); Prompt + Response total `3,828 tok/s` (`119.6 tok/s/device`).
