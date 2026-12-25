# Zero-mismatch RL on DeepSeek-V4 & DeepSeek-V4.1 with RL-Kernel

Last updated: 12/24/2026.

[RL-Kernel](https://github.com/RL-Align/RL-Kernel) runs both sides of a GRPO run on matched
batch-invariant kernels: the actor as a verl engine backend and the rollout's model code as a
vLLM worker plugin. Every sampled token's rollout log-prob is then bit-identical in raw FP32 to
the actor's recompute, at every step, while weights train. verl and vLLM need no change:
RL-Kernel plugs in through `model.external_lib` (an `EngineRegistry` backend) and vLLM's
`worker_cls` / `worker_extension_cls`.

## Supported configurations

| Platform | Models | Trainable scope | Hardware | Example script |
| --- | --- | --- | --- | --- |
| [CUDA (Hopper, SM90)](#cuda-hopper-lora) | DeepSeek-V4-Flash (43L) & DeepSeek-V4.1-Flash (40L) | LoRA adapters | 1 × 8 H200 | `examples/tuning/lora/run_deepseek_v4_rlkernel.sh` |
| [ROCm (AMD MI308X, gfx942)](#rocm-amd-mi308x) | DeepSeek-V4-Flash (43L) | 834 synced BF16/FP32 tensors (frozen FP4/FP8 bases) | 2 × 8 MI308X (M2F-1 / M2F-2 / M2F-3) | `examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh` |

## CUDA (Hopper, LoRA)

Supported: DeepSeek-V4-Flash and DeepSeek-V4.1-Flash, LoRA, Hopper (SM90). The example script is
`examples/tuning/lora/run_deepseek_v4_rlkernel.sh`.

### Pinned versions (CUDA)

The example is tested with this set; run it with these commits. verl's main does not yet
load DeepSeek-V4.1 (transformers does not know `deepseek_v41`, and its tokenizer ships no chat
template); verl-project/verl#7483 adds both, so verl is pinned to a commit of that PR.

| Component | Commit |
| --- | --- |
| verl | `8c047f4d24f333c9106feefa527f711679878ddc` (verl-project/verl#7483) |
| RL-Kernel | `81e7314698afb15fbc0a579fbab7db6df2e10796` (RL-Align/RL-Kernel main) |
| vLLM, DeepSeek-V4 | `ISEEKYAN/vllm@1a6542cdebbaabbf9972c358de8d6baa54e46b0c`, torch 2.13, CUDA 13.0 |
| vLLM, DeepSeek-V4.1 | `vllm-project/vllm@3f86db3b2df84dc2e4d10b81da43afad132d66c6`, torch 2.14, CUDA 13.0 |
| DeepGEMM | `e21c821f39a2056d68067a466c64ddc942200106` |
| FlashMLA | `a8f794d1251cbfd88a5011445dd5582289c727e4` |

```bash
git clone https://github.com/verl-project/verl.git verl-pinned
git -C verl-pinned fetch origin 8c047f4d24f333c9106feefa527f711679878ddc
git -C verl-pinned checkout 8c047f4d24f333c9106feefa527f711679878ddc
export VERL_ROOT=$PWD/verl-pinned
```

Environment:

- DeepSeek-V4: RL-Kernel's `scripts/verl_e2e_lora/setup.sh rlkernel` builds it (torch 2.13,
  the vLLM fork, DeepGEMM, FlashMLA, RL-Kernel with its CUDA extension) from a lock file. vLLM's
  `ds4_bi_topk` library (`DS4_BI_TOPK_LIB`) is built by the same script.
- DeepSeek-V4.1: the same environment with torch 2.14.0, vLLM `3f86db3` built from source,
  DeepGEMM and FlashMLA rebuilt against torch 2.14, flash-attn removed (built for torch 2.13),
  and RL-Kernel's extension rebuilt.
- RL-Kernel installed with `pip install -e .`: its `vllm.general_plugins` entry point loads
  the rollout plugin in every vLLM process.
- Hopper (SM90) GPUs.

### Turning it on (CUDA)

```bash
MODEL_PATH=/models/DeepSeek-V4-Flash DATA=/data/dapo \
  bash examples/tuning/lora/run_deepseek_v4_rlkernel.sh
```

The script picks the family from the checkpoint's `architectures`. The RL-Kernel part is
these overrides (`<family>` is `dsv4` or `dsv41`):

```bash
"hydra.searchpath=[pkg://rl_engine.integrations.dsv4.verl_config]" \
model_engine=rlkernel \
actor_rollout_ref.model.external_lib=rl_engine.integrations.dsv4.verl_engine \
actor_rollout_ref.actor.rlkernel.lora_rank=16 \
actor_rollout_ref.actor.rlkernel.lora_alpha=32 \
actor_rollout_ref.rollout.load_format=auto \
actor_rollout_ref.rollout.calculate_log_probs=True \
+actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls=rl_engine.integrations.<family>.vllm_worker.RlkWorker \
+actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls=rl_engine.integrations.<family>.vllm_worker.RlkWorkerExtension
```

| Setting | Why |
| --- | --- |
| `hydra.searchpath`, `model_engine=rlkernel` | The `rlkernel` engine's config group (`actor.rlkernel.*`). |
| `model.external_lib` | Every worker imports it, which registers the `rlkernel` backend. |
| `actor.rlkernel.lora_rank` / `lora_alpha` | The adapters live in RL-Kernel. Keep `model.lora_rank` at 0: a nonzero value turns on vLLM's own LoRA in the rollout. |
| `rollout.load_format=auto` | The rollout loads the frozen base weights from the checkpoint; only the BF16 adapters are synced. The plugin refuses `dummy`. |
| `rollout.calculate_log_probs=True` | The rollout returns its log-probs for the comparison. |
| `worker_cls` / `worker_extension_cls` | The vLLM worker that runs RL-Kernel's model and receives the adapters. It sleeps at level 1, so the base weights survive the training phase. |

Environment variables, set by the script:

- DeepSeek-V4: `RL_KERNEL_DSV4_ROLLOUT=1`; `RL_KERNEL_DSV4_LORA=rank,alpha` (adapters
  reserved at load, for the rollout's CUDA graphs); `VLLM_BATCH_INVARIANT=1` and
  `VLLM_DS4_DECODE_KERNEL=sparse`.
- DeepSeek-V4.1: `RL_KERNEL_DSV41_ROLLOUT=1`, plus `rollout.enable_prefix_caching=False` and
  `actor.rlkernel.max_model_len` equal to `rollout.max_model_len`.
- The full model at expert parallel 8: `RL_KERNEL_DSV4_PERSIST_W8=0`.

DeepSeek's tokenizers ship no chat template. The script renders prompts with verl's DeepSeek
encoder (`data.continuous_token`), which does not depend on RL-Kernel.

### Checking it (CUDA)

`training/rollout_logprobs_mismatch_count` counts the response tokens whose rollout and
recomputed FP32 log-probs differ. With this setup it is 0 at every step. A nonzero count at
step 1 points to a kernel or configuration difference; one that starts later points to the
adapter sync.

### Results (CUDA)

8 x H200, 100 steps each, DAPO-Math-17k with the DAPO reward:

| Run | Mismatched tokens per step |
| --- | --- |
| RL-Kernel, DeepSeek-V4-Flash (43 layers) | 0 at every step |
| RL-Kernel, DeepSeek-V4.1-Flash (40 layers) | 0 at every step |

## ROCm (AMD MI308X)

Supported: DeepSeek-V4-Flash (original 43 layers, checkpoint revision `60d8d707`), two nodes with
eight AMD Instinct MI308X GPUs (gfx942, 192 GiB HBM) each, across the M2F-1, M2F-2, and M2F-3
layouts below. The original FP4/FP8 projection and expert bases stay frozen; the 834 tensors
synchronized to the rollout after each update (embedding, output layer, final norm, mHC parameters,
layer norms, router weight and bias, attention sink, and compressor and indexer small tensors; BF16
except the mHC parameters, attention sink, compressor and indexer `ape`, and router bias in FP32)
are trained and verified on rollout readback. The example script is
`examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh`. For the full operator write-up,
architecture diagrams, and training curves, see the
[RL-Kernel x verl x AMD blog post](https://rl-align.github.io/RL-Kernel/blog/2026-12-18-rl-kernel-verl-amd-dsv4-zero-mismatch/).

### Pinned versions (ROCm)

The example is tested with this set. RL-Kernel checks the verl, vLLM, Megatron-Core, and
RL-Kernel source commits on every worker and refuses to start on a mismatch.

| Component | Version |
| --- | --- |
| verl | `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e` |
| RL-Kernel | `15b25b946232466fbd94e1c5dc0b0fb035ceae8c` (`dsv4-rocm`, [RL-Align/RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248)) |
| vLLM | `c07d58dc82d75f7d1a947b3264b460384ec3e18d` |
| Megatron-Core | `97b50bdd936022ef58031c35db6d10581c181be0` |
| PyTorch | `2.13.0+rocm10.0.0` |
| AITER / Transformers | `amd-aiter==0.1.29` / `5.13.1` |
| Model / Dataset | `DeepSeek-V4-Flash` (`60d8d707`) / `DAPO-Math-17k` (`65877096`) |

```bash
git clone https://github.com/verl-project/verl.git verl-pinned
git -C verl-pinned checkout cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e
# Extract the launcher from verl main outside verl-pinned so the pinned checkout stays untouched.
git -C verl-pinned show origin/main:examples/grpo_trainer/run_deepseek_v4_flash_rlkernel.sh \
  > "$PWD/run_deepseek_v4_flash_rlkernel.sh"
git clone https://github.com/RL-Align/RL-Kernel.git
git -C RL-Kernel checkout 15b25b946232466fbd94e1c5dc0b0fb035ceae8c
python -m pip install --no-deps -e RL-Kernel
```

Install verl, vLLM, and Megatron-Core from the commits above as VCS installs so their commits can
be verified at startup. Use the same image on both nodes. See the
[RL-Kernel ROCm Plugin Recipe](https://github.com/RL-Align/recipes/blob/main/models/deepseek-v4/rocm/full-43l-no-dp/PLUGIN.md)
for container build instructions, launch details, and acceptance criteria.

### Parallel layouts (ROCm)

All layouts use the original 43 layers partitioned 22 / 21 across actor PP2 (one stage per node),
with TP1 and CP1. The actor and rollout reuse the same 16 GPUs in sequential phases, and each
rollout engine is node-local.

| Profile | Actor TP / PP / EP | Actor dense DP / expert DP | Rollout TP / PP / EP | Rollout engines | GPUs |
| --- | --- | --- | --- | ---: | ---: |
| M2F-1 | 1 / 2 / 8 | 8 / 1 | 8 / 1 / 1 | 2 | 16 |
| M2F-2 | 1 / 2 / 8 | 8 / 1 | 4 / 1 / 1 | 4 | 16 |
| M2F-3 | 1 / 2 / 4 | 8 / 2 | 8 / 1 / 1 | 2 | 16 |

Cross-node rollout TP and cross-node actor EP (M2F-4 / M2F-5) are not supported; the launcher
fails closed and rejects them.

### Turning it on (ROCm)

Start a Ray cluster with exactly the two GPU nodes (eight GPUs each). Export `RL_KERNEL_COMMIT` and
`VERL_FILE_LOGGER_PATH` before `ray start`, because the Ray workers inherit that environment. Then,
on the head node, run from a writable directory outside any verl checkout and invoke the extracted
launcher by its absolute path (the pinned `cc35929b` checkout does not include it):

```bash
export LAUNCHER=/path/to/run_deepseek_v4_flash_rlkernel.sh
export MODEL_PATH=/models/DeepSeek-V4-Flash
export TRAIN_DATA=/data/dapo-math-17k/train.parquet
export VALIDATION_DATA=/data/dapo-math-17k/test.parquet
export NODE_IPS=10.0.0.1,10.0.0.2        # sorted; the first node holds PP stage 0
export RAY_ADDRESS=10.0.0.1:6379
export OUTPUT=/shared/runs/dsv4-m2f1    # shared path, must not exist
export RL_KERNEL_COMMIT=15b25b946232466fbd94e1c5dc0b0fb035ceae8c

PROFILE=M2F-1 LR=1e-6 WEIGHT_DECAY=0.0 STEPS=3 \
  bash "$LAUNCHER" \
  --lr-decay-style constant --fixed-data-order
```

The script delegates to RL-Kernel's launcher, which checks the 43-layer checkpoint, Ray nodes, and
source commits, then runs `python -m verl.trainer.main_ppo` with the packaged `dsv4_rocm_m2f1`
Hydra configuration. Its RL-Kernel extension points are:

| Setting | Value |
| --- | --- |
| `actor_rollout_ref.model.external_lib` | `rl_engine.integrations.orchestrators.verl.plugin` |
| `actor_rollout_ref.actor.megatron.strategy` | `rlk_dsv4_rocm` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorker` |
| `actor_rollout_ref.rollout.engine_kwargs.vllm.worker_extension_cls` | `rl_engine.integrations.engines.rollout.vllm.plugin_worker.DSV4ROCmWorkerExtension` |

Training settings: 8 prompts × 16 responses per step, 1,024 / 7,168 prompt / response token caps,
one PPO epoch, no KL loss, Adam (betas 0.9, 0.999), constant learning rate `1e-6`, weight decay
`0.0`, gradient clip `1.0`, optimizer state offloaded between phases (parameters not offloaded),
and vLLM eager mode with prefix caching disabled.

Launcher options (extra arguments forwarded by the script):

| Option | Effect |
| --- | --- |
| `--lr-decay-style constant\|linear` | Keeps LR constant or decays linearly to 0 over `STEPS`. |
| `--fixed-data-order` | Reads training data in file order (`data.shuffle=False`). |
| `--no-per-request-seed` | Leaves sampling parameters as official verl builds them. |
| `--no-deterministic-batch-order` | Leaves batch order as official verl builds it. |
| `--record-raw-data` | Writes raw per-sample data, micro-batch tensors, gradient hashes, and timers (debugging; omit for performance runs). |
| `--dry-run` | Prints the resolved command only. |

Per-request seeds and deterministic batch order are only required to compare different layouts
against each other; within-run train–rollout agreement does not depend on them.

### Checking it (ROCm)

In every actor update, RL-Kernel compares each valid response token's recomputed raw FP32 log-prob
bit for bit against the rollout's raw FP32 log-prob and stops on any mismatch. During policy
synchronization, it reuses verl's bucketed transport with version and ownership checks and verifies
actual parameter readback on every rollout TP worker. When training finishes, the launcher writes
`$OUTPUT/qualification.json` (`status: RECEIPTS_VERIFIED`, `mismatch_count: 0`).

For the 28-step performance run, use `--profile M2F-1`, `STEPS=28`, the full DAPO-Math-17k training
file, a fresh shared `OUTPUT`, and omit `--record-raw-data`. Summarize steps 9–28 with:

```bash
python -m rl_engine.integrations.orchestrators.verl.m2f1_report "$OUTPUT" \
  --warmup 8 --measured 20 > "$OUTPUT/performance.json"
```

### Results (ROCm)

2 × 8 AMD Instinct MI308X GPUs (gfx942), DAPO-Math-17k (rows 128–151, 24 prompts, 8 per step),
three effective GRPO updates per layout with `LR=1e-6`, `--lr-decay-style constant`, and
`--fixed-data-order`:

| Profile | Response tokens compared (updates 1 / 2 / 3) | Total tokens | Mismatched tokens | Mean abs. log-prob diff | Receipt verification |
| --- | --- | ---: | ---: | ---: | --- |
| M2F-1 | 149,761 / 201,456 / 184,674 | 535,891 | 0 | 0.0 | RECEIPTS_VERIFIED |
| M2F-2 | 149,761 / 201,456 / 184,674 | 535,891 | 0 | 0.0 | RECEIPTS_VERIFIED |
| M2F-3 | 149,761 / 201,456 / 184,674 | 535,891 | 0 | 0.0 | RECEIPTS_VERIFIED |

Across M2F-1, M2F-2, and M2F-3, all three updates logged identical aggregate metrics (mean reward
`0.453125 / 0.218750 / 0.578125`, gradient norm `0.099889 / 0.104484 / 0.143834`, actor loss
`-0.021319 / 0.091690 / 0.143520`, mean response length `1,170.01 / 1,573.88 / 1,442.77`), as well
as identical response token IDs and rollout log-probs for all 128 samples, all 834 synchronized
weight tensors (SHA-256), all 7,704 per-parameter gradient hashes, and micro-batch order on all 16
ranks.

28-step M2F-1 run on the full DAPO-Math-17k training file (8 warmup, steps 9–28 measured; 35.72
hours total):

- **Consistency**: 6,146,619 response tokens compared, **0** raw FP32 mismatches, **0.0** mean
  absolute log-prob difference, and `RECEIPTS_VERIFIED` across all 28 updates.
- **Timing & throughput (steps 9–28)**: 4,564.9 s mean end-to-end step time (generation 53.7%,
  actor log-prob recomputation 4.8%, actor updates 40.2%, weight updates 1.2%), 86.8 response
  tokens/s rollout throughput, 2,055.2 s mean actor log-prob and training time, and 56.5 s mean
  weight update time.
- **Memory**: 117.16 GiB peak PyTorch allocation for a single process; 139.66 GiB (node 0) and
  136.70 GiB (node 1) highest device-wide AMD SMI HBM sample across all 16 GPUs.

The reported runs used `80efd9dd`, the pre-merge head of
[RL-Align/RL-Kernel#1248](https://github.com/RL-Align/RL-Kernel/pull/1248); its runtime code is
identical to the pinned commit `15b25b94`. These results cover the three reported two-node gfx942
layouts only. For full operator details, architecture diagrams, and curves, see the
[RL-Kernel x verl x AMD blog post](https://rl-align.github.io/RL-Kernel/blog/2026-12-18-rl-kernel-verl-amd-dsv4-zero-mismatch/).
