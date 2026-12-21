# [RFC] Two-Stage Async Checkpoint Lifecycle & Atomic Epoch Commit for `verl`

- **Status**: Proposed (Ready for Maintainer Review; Split into PR 1A & PR 1B)
- **Target Base Commit**: `volcengine/verl@main` (`1e6d688`)
- **Stacked PR Plan**:
  - **PR 1A** (`pr-1a-checkpoint-lifecycle`): Shared two-stage lifecycle protocol (`verl/workers/engine/checkpoint_lifecycle.py`), thin `PPOTrainer` v1 coordinator hook (`verl/trainer/ppo/v1/trainer_base.py`, `+27` lines), `find_latest_ckpt_path()` frontier discovery (`verl/utils/misc/fs.py`), Megatron coordinated async hooks, and 8-scenario real-process `SIGKILL` fault-injection suite.
  - **PR 1B** (`pr-1b-fsdp-async-save`): Opt-in two-stage `async_save` in `FSDPCheckpointManager` (`verl/workers/engine/fsdp/utils/checkpoint_manager.py`) preserving existing per-rank `.pt` & `verl.model_merger` compatibility, plus 2-GPU live-mutation byte-exact fidelity & `model_merger` tests.

---

## 1. Motivation & Observed Gaps on `main` (`1e6d688`)

Auditing `verl/trainer/ppo/v1/trainer_base.py`, `verl/utils/misc/fs.py`, and `verl/workers/engine/{fsdp,megatron}/utils/checkpoint_manager.py` on `main` (`1e6d688`) reveals three concrete checkpoint reliability and extensibility gaps:

1. **Non-atomic tracker writes & crash/regression on stale or corrupted pointers**:
   - `PPOTrainer._save_checkpoint()` (`verl/trainer/ppo/v1/trainer_base.py:1115-1119`) overwrites `latest_checkpointed_iteration.txt` via plain `open(..., "w")` without temp-write + `fsync` + atomic rename.
   - `find_latest_ckpt_path()` (`verl/utils/misc/fs.py:326-328`) raises `ValueError: invalid literal for int() with base 10: ''` if `latest_checkpointed_iteration.txt` is truncated/empty or corrupted on crash, and blindly trusts a stale pointer (e.g., `latest=9`) even if a complete higher epoch (`global_step_10`) already exists.
   - When `async_save=True` (`trainer_base.py:1106-1114`), the Driver skips writing `latest_checkpointed_iteration.txt` altogether and relies on worker-side finalize hooks that are unaware of sibling roles (`critic`, `streaming_dataloader`).
2. **Per-role independent retention GC risking zero complete recoverable epochs under `max_ckpt_to_keep=1`**:
   - In `trainer_base.py:1078-1102`, `actor_rollout_wg.save_checkpoint(..., max_ckpt_to_keep=max_actor_ckpt_to_keep)` triggers `register_checkpoint()` (`fsdp/utils/checkpoint_manager.py:516`) *before* `critic_wg.save_checkpoint(...)` and `streaming_dataloader.save_checkpoint` execute. Under `max_ckpt_to_keep=1`, Actor can retire `global_step_{N-1}/actor` before `global_step_N/critic` and dataloader state are persisted; a mid-epoch `SIGKILL` then leaves zero complete recoverable epochs.
3. **No opt-in two-stage async persistence for FSDP/FSDP2**:
   - `FSDPCheckpointManager` on `main` has no opt-in `async_save` lifecycle (`SOURCE_FROZEN -> PERSISTED -> COMMITTED`), leaving FSDP2 users with full synchronous blocking during serialization and disk I/O, and no unified error-propagation or shutdown-drain contract across backends.

---

## 2. Design Goals & Explicit Non-Goals

### Goals (PR 1A + PR 1B)
- **Unified 4-stage lifecycle (`SOURCE_FROZEN`, `PERSISTED`, `COMMITTED`, `FAILED`)**: Managed by a single Driver-side `CheckpointCoordinator` and thin `TrainerCheckpointCoordinator` adapter (`+27` lines in `verl/trainer/ppo/v1/trainer_base.py`) exchanging immutable `SavePlan` and `WorkerSaveReceipt` objects.
- **POSIX atomic epoch publication**: All participants write strictly into `.staging/<attempt_id>/`. Only after every expected participant reaches `PERSISTED` does the sole Driver publisher write and `fsync` `COMMIT.json`, `fsync` the staging tree, and atomically `os.rename(".staging/<attempt_id>", "global_step_<N>")` + `fsync(root)`.
- **`COMMIT.json`-as-truth discovery & legacy compatibility**: `discover_latest_checkpoint()` scans `global_step_<N>` numerically (`10 > 9`), prioritizes valid `COMMIT.json` manifests over `latest_checkpointed_iteration.txt`, repairs stale/corrupted trackers best-effort, and cleanly falls back to historical legacy `global_step_*` directories without misidentifying `.staging/` crash remnants.
- **Single-writer lock, symmetric retention & atomic `.trash/` GC**: Exclusive POSIX `fcntl.flock` lock per root, symmetric Actor/Critic retention validation in coordinated mode, and two-step atomic `.trash/` retirement after commit (honoring in-flight local and pinned remote-upload epochs).
- **Opt-in FSDP2 async persistence preserving `.pt` & `verl.model_merger` compatibility (PR 1B)**: Dedicated CUDA `copy_stream` + `copy_event.synchronize()` foreground freeze (preserving `DTensor` metadata, explicit `.detach().clone()` for CPU-resident tensors, `max_in_flight_epochs` backpressure before allocation) + pure-CPU background `torch.save` + `fsync` + SHA-256 + `gc.collect()` / guarded `libc.malloc_trim(0)`. Unmodified `FSDPCheckpointManager.load_checkpoint()` and `verl.model_merger` read new checkpoints identically.
- **100% Opt-In & Zero Default Behavior Change**: When `async_save=False` and `coordinated_commit=False` (defaults), the legacy save/load/GC path runs untouched.

### Explicit Non-Goals (Deferred to Follow-Up PR #2 / RFCs)
- Fixed-byte-budget chunked CPU staging / FSDP offload-borrowing leases and out-of-process (`spawn`) writer isolation for 8B–70B+ memory & GIL isolation (**PR #2**).
- Custom binary/compressed formats, `.pt -> DCP` migration, or C++/CUDA extensions.
- Modifications to `verl/checkpoint_engine/*` (Actor-to-Rollout weight synchronization).
- Multi-node unshared local NVMe recovery without a verified atomic remote recovery domain.

---

## 3. Architecture & Storage Support Matrix

| Storage Topology | PR 1 Contract | Startup Enforcement |
|---|---|---|
| **Single-node local POSIX** | **Supported** (atomic dir rename + `flock` + `fsync`) | `probe_local_posix_root()` validates `flock`, sibling rename, and `fsync` |
| **Multi-node shared POSIX** (Lustre / GPFS / verified NFS) | **Supported** | `verify_bidirectional_storage_visibility()` verifies Driver -> Worker and Worker -> Driver probe tokens |
| **Multi-node unshared local NVMe** | **Fail-Fast Rejected** | Raises `StorageVisibilityError` before saving |
| **Remote HDFS (`default_hdfs_dir`)** | **Fail-Fast Rejected in PR 1** | Rejected when coordinated mode is enabled until an atomic remote commit & verified restore adapter lands; `pin_for_remote_upload` / `complete_remote_upload` hooks are provided and unit-tested |

---

## 4. Verification & Reproducible Benchmarks

### 4.1 Upstream `main` (`1e6d688`) Verification Suite
All tests executed directly on `verl-upstream` (`pr-1b-fsdp-async-save` stacked on `pr-1a-checkpoint-lifecycle`, `ruff check` **0 errors**):
- **PR 1A CPU, Coordinator, 8-Scenario Real-Process `SIGKILL` Fault Injection & Legacy Regression**:
  - `tests/utils/ckpt/test_checkpoint_lifecycle_on_cpu.py` (8/8 PASS)
  - `tests/utils/ckpt/test_trainer_coordination_on_cpu.py` (5/5 PASS)
  - `tests/utils/ckpt/test_async_fault_injection.py` (8/8 PASS — real `os.kill(pid, SIGKILL)`, valid stale `latest=9` + published `step_10` under `keep=1`, corrupted/empty tracker, same-step dual-attempt refusal, Driver restart + out-of-order monotonic frontier, half-epoch `SIGKILL` under `keep=1`, GC vs remote upload pin race, `.staging/` remnant with legacy `global_step_5`, unshared storage fail-fast + real Linux `tmpfs` `ENOSPC` + unprivileged `nobody` `EACCES`)
  - Legacy `test_checkpoint_cleanup_on_cpu.py` & `test_esi_save_ckpt_on_cpu.py` (13/13 PASS)
  - **Total CPU + Fault Injection**: **34/34 PASS**
- **PR 1A Megatron-Core 2-GPU Live Test** (`tests/utils/ckpt/test_megatron_async_coordinated.py`, `megatron-core==0.15.3`, 2-GPU TP=2): Coordinated sync + native `async_save=True` + post-`SOURCE_FROZEN` live GPU weight mutation + atomic `COMMIT.json` & `.trash/` GC + clean 2-GPU restore bit-exact SHA-256 + real non-zero grad step.
- **PR 1B FSDP2 2-GPU Live-Mutation Fidelity & `model_merger` Test** (`tests/utils/ckpt/test_fsdp2_async_fidelity.py`): Real 2-GPU FSDP2 (`fully_shard`, `DTensor`) live mutation after `SOURCE_FROZEN` -> clean 2-GPU restore via unmodified `FSDPCheckpointManager.load_checkpoint()` -> 100% bit-exact (`uint8`) match + real non-zero grad step + `python -m verl.model_merger merge --backend fsdp` + `AutoModelForCausalLM.from_pretrained` bit-exact match; CPU-offloaded `.clone()` anti-aliasing + `max_in_flight_epochs=1` backpressure.

### 4.2 Real 2-GPU End-to-End Benchmarks (2× RTX PRO 6000 Blackwell, FSDP2 GRPO, incl. final `drain()`)

All numbers measured on real hardware (`SIMULATE_SHARD_SIZE_MB=0`, `save_contents=[model,optimizer,extra]`, three-way fair comparison isolating durability cost via `sync_same_durability`):

| Workload | Metric | `sync_legacy_default` | `sync_same_durability` | `async_pr1` | Delta vs `sync_same_durability` |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-0.5B** (10 steps, `freq=2`, 5 saves) | FG `save_checkpoint` mean (s) | 3.639 | 11.197 | **1.862** | **-83.37%** |
| **Qwen2.5-0.5B** (10 steps, `freq=2`, 5 saves) | Total wall incl. drain (s) | 292.77 | 318.33 | **281.37** | **-36.97s (-11.61%)** |
| **Qwen2.5-0.5B** (10 steps, `freq=5`, 2 saves) | FG `save_checkpoint` mean (s) | 3.503 | 10.549 | **1.913** | **-81.87%** |
| **Qwen2.5-0.5B** (10 steps, `freq=5`, 2 saves) | Total wall incl. drain (s) | 308.69 | 316.54 | **289.90** | **-26.64s (-8.42%)** |
| **Qwen3-8B** (6 steps, `freq=2`, 3×48 GB saves) | FG `save_checkpoint` mean (s) | 26.010 | 80.997 | **16.219** | **-79.98%** |
| **Qwen3-8B** (6 steps, `freq=2`, 3×48 GB saves) | `step_time` P95 (s) | 140.69 | 175.59 | **127.47** | **-27.40%** |
| **Qwen3-8B** (12 steps, `freq=5`, 3×48 GB saves) | FG `save_checkpoint` mean (s) | 35.243 | 85.393 | **14.097** | **-83.49%** |
| **Qwen3-8B** (12 steps, `freq=5`, 3×48 GB saves) | `step_time` P95 (s) | 144.39 | 181.82 | **107.80** | **-40.71%** |
| **Qwen3-8B** (12 steps, `freq=5`, 3×48 GB saves) | Total wall incl. drain (s) | 1586.99 | 1508.93 | **1349.98** | **-158.95s (-10.53%)** |

- **5-Step Post-Restore Deterministic Consistency**: `max_loss_abs_diff = 0.0` and `sha_exact_match = true` on both `Qwen2.5-0.5B` and `Qwen3-8B`.
- **Steady-State RSS Stability (excluding save #1)**: `+0.033%` over 22 consecutive saves on `Qwen2.5-0.5B`; `+0.047%` over 5 consecutive ~48 GB saves on `Qwen3-8B` (threshold `<= 5.0%`).
- **Disclosed PR 1 Limitations (motivating PR #2)**: Under `max_in_flight_epochs=1`, holding one full frozen CPU snapshot on `Qwen3-8B` adds up to `+53.8 GB` transient host RAM peak (reclaimed via `malloc_trim(0)` after persistence), and in-process background serialization/fsync showed `-6.77%` single-run Rollout tok/s variance on the 12-step 8B run. Both are directly addressed by PR #2 (offload-aware bounded staging + isolated `spawn` writer subprocess).

---

## 5. Rollout & Backward Compatibility

- **Opt-In Flags**: `actor_rollout_ref.actor.checkpoint.async_save=True` (enables coordinated async commit) or `coordinated_commit=True` (synchronous durability baseline). Additional controls: `async_error_policy` (`"fail_fast"` | `"log_and_keep_last"`), `max_in_flight_epochs` (default `1`), `drain_timeout_s` (default `300.0`).
- **Zero Regression**: `async_save=False` and `coordinated_commit=False` keep existing behavior 100% unchanged; legacy checkpoints without `COMMIT.json` remain seamlessly resumable.
