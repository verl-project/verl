# Qwen4 training and rollout alignment in verl

The trainer forwards rollout log probabilities, aligns valid response tokens after padding and compares each token at two boundaries. The first compares rollout with the recomputed old policy. The second compares the old policy with the actor before its update. The launcher enables failure on a nonzero difference.

This component is part of the four-repository align6645 recipe for
Qwen4-35B-A3B. Its source changes target [f0d06d2d11](https://github.com/verl-project/verl/commit/f0d06d2d118699c15337fbc416df33d10877fe06).
The launcher assembles a separate runtime from the revisions in the four
`revision` files. It applies each `runtime.patch` in that directory and adds
the Python helpers. Do not apply these patches directly to main.

## Run the recipe

Place the four PR checkouts side by side under the names `vllm`,
`vllm-ascend`, `verl` and `FSDPTurbo`. Use the parent directory as the
working directory. Each checkout needs the pinned commit locally or an
origin that can fetch it. To check the patches and helper references
without compiling extensions, use Python 3.12 and Git.

```bash
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$PWD/aligned-runtime" --check-only
```

For training, activate an environment with the matching compiled vLLM and
vLLM Ascend packages, the training dependencies, torch_npu, fla_npu,
cann_ops_transformer and the C++ build toolchain. The preparation step
reuses local binaries and builds the TextGatedResidual extension. Select a
new output directory and supply absolute paths to the checkpoint and two
Parquet datasets with a compatible reward function.

```bash
export ALIGN_RUNTIME="$PWD/aligned-runtime"
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME"
export MODEL_PATH=/path/to/Qwen4-35B-A3B
export TRAIN_FILE=/path/to/train.parquet
export TEST_FILE=/path/to/validation.parquet
bash verl/tools/qwen4_alignment/run_qwen4.sh
```

The defaults use 16 prompts per step, five responses per prompt, up to
1,024 prompt tokens and 2,048 response tokens. Rollout uses four-way
tensor parallelism. Pass any extra trainer overrides to the launcher.
Keep the generated `qwen4-evidence.*` directory private. Audit files can
contain token IDs and per-token log probabilities.
