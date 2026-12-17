# Qwen4-35B-A3B GRPO with FSDP-Turbo gate replay on Ascend

Use [the launcher](run_qwen4_fsdp_turbo.sh) to replay vLLM's expert choices during
old-policy scoring and actor updates. The actor recomputes the routing weights
from its own logits. Both the actor and rollout use FP32 logits.

The single-node profiles use packed inputs, CP=SP=1, prefix caching and no KL loss.
Each step samples five responses for each of 16 prompts. The prompt and response
limits are 1,024 and 2,048 tokens respectively.

| Profile | Devices | FSDP / EP / VP | Rollout TP | Default data | Default evaluation |
| --- | ---: | --- | ---: | --- | --- |
| `a5` | 8 | 8 / 8 / 8 | 4 | Geo3K | Before training and every 10 steps |
| `a3` | 16 | 16 / 16 / 16 | 8 | DAPO Math / AIME 2025 | Off |

The A5 text run used the DAPO Math and AIME 2025 overrides below. The A3 profile
has been checked with `--dry-run` only. Multimodal training has not been validated.

## Tested A5 runtime

The ten-step DAPO Math run used eight Ascend 950DT devices on Linux ARM64.
It used FSDPTurbo main at the commit below, with [#555](https://gitcode.com/Ascend/FSDPTurbo/pull/555)
merged and no local Turbo patches.

| Component | Tested version or commit |
| --- | --- |
| Python / CANN | 3.12.13 / 9.3.0.P253 |
| PyTorch / torch-npu | 2.13.0+cpu / 2.13.0.post1 |
| Transformers / Ray | 5.26.0 / 2.48.0 |
| FSDPTurbo | [`fa2310c4`](https://gitcode.com/Ascend/FSDPTurbo/commit/fa2310c48077e425399a7be3e2b2d019c2305596) (main) |
| vLLM | [`ebf0f0c0`](https://github.com/vllm-project/vllm/commit/ebf0f0c00ceaff5d77d097b8aedd73dfe8d06c71) |
| vLLM-Ascend | [`0ec97ef2`](https://github.com/vllm-project/vllm-ascend/commit/0ec97ef2e43158ee11ea6c9a0308ef8962e7d41b) |
| Triton-Ascend / flash-linear-attention-npu-a5 | 3.6.0.post2 / 26.11.0.dev20261126+7b0b1b7 |
| MindSpeed-OPS | [`ad91dee6`](https://gitcode.com/Ascend/MindSpeed-OPS/commit/ad91dee6f8cb639a0a2bb13a0844bf7d81f4bca9), Python sources only |

Use the [vLLM revision verified by vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/blob/0ec97ef2e43158ee11ea6c9a0308ef8962e7d41b/.github/vllm-main-verified.commit#L1)
and build the plugin against the same PyTorch installation. The rollout needs
Qwen4 weight reload and routed expert capture. The [source-build check](../../../../verl/workers/rollout/qwen4_r3.py)
looks for the routed-expert and AuxOutput arguments in development builds.

The A5 profile selects AscendC GDN and causal convolution. At the pinned Turbo
revision, GDN imports its kernels from `fla_npu` and Python decorators from
`mindspeed_ops`. A missing import can leave the AscendC backend unregistered.
The run used the MindSpeed-OPS source directory on `PYTHONPATH` without building
its C++ extension.

## Run the A5 text example

Start in the verl repository root with CANN, ATB and the Python environment
activated. Use a trusted checkpoint because the launcher enables remote model
code. Set these paths to match your installation. Both data files must exist,
even for a run with evaluation disabled.

```bash
script=examples/ascend_extras/grpo_trainer/qwen4/run_qwen4_fsdp_turbo.sh
export MODEL_PATH=/mnt/weight/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.jsonl
export TEST_FILE=/inputs/AIME2025/test.parquet
export LOG_DIR="$PWD/logs/qwen4"
export PYTHONPATH="/opt/qwen4/MindSpeed-OPS${PYTHONPATH:+:$PYTHONPATH}"

fla=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer
custom=/opt/qwen4/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$fla:$custom${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$custom/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_BATCH_INVARIANT=0
export TORCH_NPU_DEVICE_CAPABILITY=8.0
ray_cap='+ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NPU_DEVICE_CAPABILITY="8.0"'
unset PROFILE_STEP
```

Set the FLA operator path first, before initializing the NPU. The tested
torch-npu build needed the device-capability override in both the launcher
and Ray workers during distributed initialization.

Inspect the Hydra arguments, then run ten steps without evaluation.

```bash
bash "$script" a5 --dry-run trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 "$ray_cap"
TOTAL_TRAINING_STEPS=10 bash "$script" a5 \
  trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 "$ray_cap"
```

To run 200 steps with the data paths above, use the A5 defaults to evaluate
AIME 2025 before training and every ten steps. The earlier 200-step run used
[FSDPTurbo `d911e5bd`](https://gitcode.com/Ascend/FSDPTurbo/commit/d911e5bda7041ec36d2640ce162577a50f515e07).
Both commands start from the original checkpoint with saving and resume disabled.

```bash
TOTAL_TRAINING_STEPS=200 bash "$script" a5 "$ray_cap"
```

## Verify replay

Check the exit status and the `[Q4_HOOK]` messages for `old_log_prob` and
`update_actor`. Both should report `gates=40` and `logits=torch.float32`.
Pass the timestamped log printed by the launcher to [the checker](check_log.py).

```bash
LOG_FILE=/path/to/the/10-step.log
python3 examples/ascend_extras/grpo_trainer/qwen4/check_log.py "$LOG_FILE" --min-steps 10
```

Use `--min-steps 200` for the long run. The checker requires consecutive steps
starting at 1 and valid response tokens at every step. It checks two comparisons.

- **Rollout vs. old policy.** The mean absolute log-probability difference over
  valid response tokens must be below 0.01 at each step.
- **Actor update vs. old policy.** The count of unequal response-token log
  probabilities before the optimizer update must be zero.

On the ten-step run, the largest step mean was 0.008806 and the total actor
mismatch count was zero. Review AIME scores separately.

## Read actor MFU

`perf/mfu/actor` is a fraction. Multiply by 100 for a percentage. The ten-step
mean was 1.30% on the tested A5 setup. The estimate uses the actor training
timer, excluding rollout and old-policy scoring, and a BF16 peak of 432 TFLOP/s
per device. The [Qwen4 FLOPs counter](../../../../verl/utils/profiler/flops_counter.py)
counts active experts, GDN, indexed attention, gated residuals and PLE projections.
It follows the Qwen3.5 convention for the input embedding and output head and
excludes PLE table lookups.

## Constraints and A3 profile

- Keep native Turbo `router_replay_plan` disabled. The Qwen4 hook requires
  `router_replay.mode=R3`, packed inputs and CP=SP=1. It binds each gate to
  its decoder index and keeps the routes through backward recomputation.
- The launcher enables `qwen4_ple_sharded_load` for the non-LoRA actor. It
  streams PLE rows into vocabulary-parallel shards. With CPU offload, these
  FSDP-excluded shards return to their mesh device before optimizer creation.
  Budget about 9.54 GiB per device for the FP32 table shard alone at VP=8,
  plus gradients and optimizer state.
- For A3, use a separate shell with the A3 runtime and data paths. The model
  backend selects the kernels. Set `PROFILE_STEP=5` only when collecting a
  rollout profile. Leave it unset for timing comparisons.

```bash
MODEL_PATH=/inputs/model TRAIN_FILE=/inputs/train.parquet TEST_FILE=/inputs/test.parquet \
  bash examples/ascend_extras/grpo_trainer/qwen4/run_qwen4_fsdp_turbo.sh a3 --dry-run
```

The integration draws on the [A5 gate replay branch](https://github.com/xssty123/verl/commit/06d0c286c089f1ae27911ad61dd63bf6b381ceb0)
and the [A3 sharded loader and launcher](https://github.com/wcj99/verl-ascend-recipe/tree/d5e1f1c8ae927ad2b8871e33e4c9e536caa5f4dc).
