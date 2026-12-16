# Qwen4-35B-A3B GRPO with FSDP-Turbo gate replay on Ascend

The single-node launcher uses packed inputs, CP=SP=1, no KL loss, a batch of 16 prompts,
5 samples per prompt, and limits of 1,024 prompt and 2,048 response tokens.
Both projections use FP32 logits with BF16 model parameters. Start with 10 steps.
This configuration assumes a trusted local model directory and enables remote model code.

| Profile | Devices | FSDP / EP / VP | Rollout TP | Default data | Validation |
| --- | ---: | --- | ---: | --- | --- |
| a5 | 8 | 8 / 8 / 8 | 4 | Geo3K | Before training and every 10 steps |
| a3 | 16 | 16 / 16 / 16 | 8 | DAPO Math / AIME 2025 | Off by default |

## Runtime

Use an existing Ascend environment with compatible PyTorch, torch-npu, Transformers
with Qwen4VLProcessor, FSDPTurbo, vLLM and vLLM-Ascend. The script uses the current
verl checkout and prints the imported component paths. Keep the working device,
checkpoint and dataset mounts for each profile.

The model baseline is [FSDPTurbo 0e680f4b](https://gitcode.com/Ascend/FSDPTurbo/merge_requests/555).
It needs the Qwen4 packed forward, EP and row-sharded PLE support. The A5 profile
selects AscendC GDN and causal convolution. The original A5 environment used a
Turbo build importing the image's q4_chunk_gdn implementation. Provide those kernels
in the runtime or use a compatible Turbo build. The A3 profile leaves kernel selection
to the model backend. This launcher does not patch installed packages.

The source-build baseline is vLLM 65ada0c40e. Enable prefix caching and use a matching
vLLM-Ascend build with Qwen4 weight reload and routed expert capture. For Qwen4 MoE,
development builds below the regular version floor must expose routed expert and
AuxOutput engine arguments. This capability check does not certify an arbitrary build.

## Launch

Run from the verl root. The dry run prints one Hydra argument per line without loading
a model or reserving devices. Override MODEL_PATH, TRAIN_FILE and TEST_FILE as needed.

```bash
script=examples/ascend_extras/grpo_trainer/qwen4/run_qwen4_fsdp_turbo.sh
bash "$script" a5 --dry-run
bash "$script" a3 --dry-run
```

For a first A5 smoke run with Geo3K mounted under /inputs/geo3k, run

```bash
TOTAL_TRAINING_STEPS=1 bash examples/ascend_extras/grpo_trainer/qwen4/run_qwen4_fsdp_turbo.sh a5
```

For an A3 run with DAPO data and optional rollout profiling, run

```bash
MODEL_PATH=/inputs/model TRAIN_FILE=/inputs/train.parquet TEST_FILE=/inputs/test.parquet \
  PROFILE_STEP=5 TOTAL_TRAINING_STEPS=10 bash examples/ascend_extras/grpo_trainer/qwen4/run_qwen4_fsdp_turbo.sh a3
```

Omit PROFILE_STEP for timing measurements. Additional Hydra overrides follow the
profile name. Logs go to LOG_DIR (default logs) with a timestamp in the filename.

## Replay and verification

The actor's fsdp_config.router_replay.mode=R3 selects the Qwen4 hook on this branch.
Keep native Turbo router replay disabled. The hook uses absolute decoder slots, reads
the packed routed_experts for each micro-batch, and keeps those routes through
backward recomputation. Both old-policy inference and actor training must report
all 40 gates with FP32 logits. Reference inference has no replay hooks.
Check the Q4_HOOK messages and read the complete console log with

```bash
python3 examples/ascend_extras/grpo_trainer/qwen4/check_log.py "$LOG_FILE" --min-steps 10
```

The checker requires consecutive steps beginning at 1, valid response tokens,
training/rollout_logprobs_diff_mean strictly below 0.01 at every step, and zero
actor/old_logprobs_mismatch_count. Check the process exit status and validation
results separately. A short run does not establish long-run stability.

The integration draws on the [A5 gate replay branch](https://github.com/xssty123/verl/commit/06d0c286c089f1ae27911ad61dd63bf6b381ceb0)
and the [A3 sharded loader and launcher](https://github.com/wcj99/verl-ascend-recipe/tree/d5e1f1c8ae927ad2b8871e33e4c9e536caa5f4dc).
