# Qwen4 training and rollout alignment

These sources reproduce the layout of the align6645 runtime across four
repositories. Check out the feat/qwen4-align6645 branches as siblings named
vllm, vllm-ascend, verl and FSDPTurbo. From their parent directory, use
Python 3.12 to check the source layout and local helper references.

```bash
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$PWD/aligned-runtime" --check-only
```

Use matching installed builds of vLLM and vLLM Ascend, the training
dependencies, torch_npu, fla_npu, cann_ops_transformer and a C++ toolchain.
The preparation step reuses installed native libraries and builds the
TextGatedResidual extension. It requires a new output directory.

```bash
export ALIGN_RUNTIME="$PWD/aligned-runtime"
python3 verl/tools/qwen4_alignment/prepare.py "$PWD" "$ALIGN_RUNTIME"
export PYTHONPATH="$ALIGN_RUNTIME${PYTHONPATH:+:$PYTHONPATH}"
export Q4_EXACT_EVIDENCE="$(mktemp -d "$PWD/qwen4-evidence.XXXXXXXX")"
touch "$Q4_EXACT_EVIDENCE/FAIL_ON_NONZERO"
export MODEL_PATH=/path/to/Qwen4-35B-A3B
export TRAIN_FILE=/path/to/train.parquet
export TEST_FILE=/path/to/validation.parquet
export VLLM_BATCH_INVARIANT=0 HF_DEACTIVATE_ASYNC_LOAD=1
MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048 TOTAL_TRAINING_STEPS=50 \
  bash verl/run_qwen4.sh actor_rollout_ref.rollout.calculate_log_probs=True
```

The original launcher has its own defaults. Supply the data, reward and
trainer overrides for your experiment. Ensure workers inherit the runtime
path and evidence directory. Evidence may contain private token IDs.
The path component USER in the launcher and generated operator sources is
a placeholder. Use your own paths when rebuilding those operators.
The historical files.json came with the runtime and does not describe
the final file hashes. Use the Git trees for source comparisons.
