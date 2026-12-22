# Qwen4-35B-A3B GRPO with VeOmni on Ascend A3

Last updated: 12/22/2026.

Run ten text GRPO steps on one A3 node with **16 visible logical NPUs**. verl drives training, VeOmni updates the actor and vLLM-Ascend generates responses. The example uses the VeOmni engine already in verl main. It requires the Qwen4 MoE support in [VeOmni #1616](https://github.com/ByteDance-Seed/VeOmni/pull/1616). No FSDP-Turbo installation or verl patch is required.

## Prepare the environment

Start in the verl repository root inside an [Ascend training environment](../../get_start/install_guidance.rst) with CANN loaded. Use a fresh Ray session with the same environment on all workers. These are the revisions used for the ten-step run.

| Component | Tested revision |
| --- | --- |
| Python / CANN | 3.12.13 / 9.3.0.P253 (Linux aarch64) |
| PyTorch / torch-npu | `2.13.0+cpu` / `2.13.0.post1` |
| Transformers / xgrammar | `5.26.0` / `0.2.9` |
| Ray / triton-ascend | `2.48.0` / `3.6.0.post2` |
| verl | [eb5e6920](https://github.com/verl-project/verl/commit/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d) |
| VeOmni | [7780f636](https://github.com/ByteDance-Seed/VeOmni/pull/1616/commits/7780f63605e7d2a9caf47abef73ca730b2bb6b3c) |
| vLLM | [99330f37](https://github.com/vllm-project/vllm/commit/99330f377dc502ffdfeec5a9912aa884f61cf871) |
| vLLM-Ascend | [60eefc2a](https://github.com/vllm-project/vllm-ascend/commit/60eefc2ac81d8a907aa4bee3c2fc4047f2082037) |
| MindSpeed-OPS | [ad91dee6](https://gitcode.com/Ascend/MindSpeed-OPS/commit/ad91dee6f8cb639a0a2bb13a0844bf7d81f4bca9) |

Use a Qwen4-capable build of the pinned vLLM pair, including vLLM-Ascend's native extension for A3. The vLLM build must expose its real version and support returning routed experts and preserving named weights during sleep. Make `fla_npu`, the MindSpeed-OPS Python package and the required custom operators available in the runtime.

The following commands select the tested VeOmni revision in a separate checkout. If using the pinned verl snapshot, copy this example script into the indicated location first. Check the printed import paths before training.

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git ../VeOmni-qwen4
git -C ../VeOmni-qwen4 fetch origin refs/pull/1616/head
git -C ../VeOmni-qwen4 switch --detach 7780f63605e7d2a9caf47abef73ca730b2bb6b3c
export PYTHONPATH="$PWD/../VeOmni-qwen4:$PWD:${PYTHONPATH:-}"
python3 - <<'PY'
import fla_npu, mindspeed_ops, veomni, verl, vllm, vllm_ascend
print(verl.__file__, veomni.__file__, vllm.__version__, vllm_ascend.__file__)
PY
```

## Prepare the inputs

If the files are already local, set `MODEL_PATH`, `TRAIN_FILE` and `TEST_FILE` to their absolute paths and skip the downloads. Otherwise run these commands with network access. Use the complete [Qwen4 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B), including its tokenizer and indexed safetensors, [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) and [AIME in verl format](../../../../data/aime_variants.md).

```bash
export RAY_DATA_HOME="$HOME/verl-data"
export MODEL_PATH="$RAY_DATA_HOME/models/Qwen4-35B-A3B"
export TRAIN_FILE="$RAY_DATA_HOME/datasets/dapo-math-17k/data/dapo-math-17k.parquet"
export TEST_FILE="$RAY_DATA_HOME/datasets/aime/aime2025.parquet"

hf download Qwen/Qwen4-35B-A3B --local-dir "$MODEL_PATH"
hf download BytedTsinghua-SIA/DAPO-Math-17k data/dapo-math-17k.parquet \
    --repo-type dataset --local-dir "$RAY_DATA_HOME/datasets/dapo-math-17k"
python3 examples/data_preprocess/aime.py --output-dir "$RAY_DATA_HOME/datasets/aime"
```

The trainer reads both datasets. `TRAIN_FILE` uses the `math_dapo` reward route. `TEST_FILE` is required for the validation loader, although this short run skips evaluation. A raw AIME question/answer table needs preprocessing.

## Start the run

The launcher defaults to `TRUST_REMOTE_CODE=False`. The tested run enabled custom checkpoint code. Review the checkpoint's Python files before enabling it. First print the composed configuration. This command creates a per-run config without starting training.

```bash
export TRUST_REMOTE_CODE=True
script=examples/ascend_extras/grpo_trainer/run_qwen4_35b_veomni.sh
RUN_DIR="$(mktemp -d /tmp/q4-cfg.XXXXXXXX)" bash "$script" --cfg job
```

Check `model_engine: veomni`, actor replay mode `R3` and rollout `load_format: safetensors`. Use a fresh, short, writable run directory outside the checkpoint for every invocation. Run the next block in the same shell. If NUMA interleaving is unavailable, omit `numactl --interleave=all`.

```bash
set -o pipefail
export RUN_DIR="$(mktemp -d /tmp/q4-run.XXXXXXXX)"
echo "$RUN_DIR/train.log"
TOTAL_TRAINING_STEPS=10 numactl --interleave=all bash "$script" 2>&1 | tee "$RUN_DIR/train.log"
```

Follow the printed log path with `tail -n 20 -F /path/to/train.log` in a second terminal. The default run skips checkpoint saving and resume. Keep the log before removing the run directory.

| Setting | Value |
| --- | --- |
| Actor | FSDP 16, EP 16, PLE 16, Ulysses 1 |
| Rollout | Four replicas, each with TP 4, PP 1, DP 1 and EP 1 |
| Batch | 16 prompts × 5 completions, PPO mini-batch 16, micro-batch 1 per device |
| Tokens | Up to 1024 input and 2048 output tokens, EOS enabled, model limit 3072 |
| Sampling from the dataset | First 10,000 rows, no shuffle, overlong prompts filtered |

## Check the result

After a successful trainer exit, check every step in the ten-step log. The check compares rollout and old-policy log probabilities over valid response tokens. The mismatch count separately compares the actor update with the old-policy forward.

```bash
python3 - "$RUN_DIR/train.log" <<'PY'
import re
import sys
from pathlib import Path

steps = []
for line in Path(sys.argv[1]).read_text(errors="replace").splitlines():
    if "training/global_step:" not in line:
        continue
    fields = dict(re.findall(r"([\w/]+):([^\s]+)", re.sub(r"\x1b\[[\d;]*m", "", line)))
    step = int(fields["training/global_step"])
    diff = float(fields["training/rollout_logprobs_diff_mean"])
    valid = float(fields["training/rollout_probs_diff_valid"])
    mismatch = float(fields["actor/old_logprobs_mismatch_count"])
    reward = float(fields["critic/rewards/mean"])
    print(f"step={step} reward={reward:.3f} diff={diff:.7f} valid={valid:g} mismatches={mismatch:g}")
    if valid != 1 or not 0 <= diff < 0.01 or mismatch != 0:
        raise SystemExit(f"Check failed at step {step}")
    steps.append(step)
if steps != list(range(1, 11)):
    raise SystemExit(f"Expected steps 1 through 10, got {steps}")
PY
```

The reference run passed all ten steps. The mean of the step means was `0.008342` and the largest was `0.009531`. The actor mismatch count was zero throughout. Reward varies with sampled responses. This check does not measure AIME accuracy or convergence.

## If LogP Diff is high

1. **Check replay on both sides.** Set `actor_rollout_ref.actor.veomni.router_replay.mode=R3` and `actor_rollout_ref.rollout.enable_rollout_routing_replay=True`. Check that the rollout engine receives `enable_return_routed_experts=True` and that `calculate_log_probs=True`.
2. **Check the frozen tables.** The actor freezes the BF16 PLE lookup tables. Rollout initializes from the original safetensors and preserves `*.ple.ple_embedding.ngram_embedding.*` across sleep and wake. Check for `Frozen PLE: 128 tables` with this checkpoint. Keep the source weights read-only.
3. **Check the output projection.** VeOmni reloads `hf_config_path`. The script sets `head_dtype=float32` in a copy of `config.json` under `$RUN_DIR/actor-config`, in the model override and in vLLM's HF overrides. The projection setting leaves the stored parameter dtype unchanged.
