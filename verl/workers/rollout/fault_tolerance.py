# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rollout-side fault tolerance: engine-agnostic lifecycle core.

Importable without vllm/sglang/torch, so its semantics stay CPU-testable. Nothing here runs
unless ``rollout.fault_tolerance.enabled`` is true.

Design invariant — fault tolerance must never stall the flows it watches. The manager
actor's event loop also serves the embedded load balancer (a high-frequency, latency-sensitive
path that predates this module), and the trainer's weight sync and sampling run through hooks
installed here. Rules for any change to this module:
- Keep the event loop free of blocking calls: send blocking Ray calls (``ray.get`` /
  ``ray.kill`` / worker-group or actor construction) through ``asyncio.to_thread``; keep
  detection work on its own task.
- Bound every remote wait this module adds, so a wedged peer fails the affected replica
  instead of freezing the loop, the trainer or the sampler.
"""

import asyncio
import functools
import inspect
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import psutil

logger = logging.getLogger(__name__)


# ── Internal tunables (exposed knobs live in RolloutFaultToleranceConfig) ──────────

# check_health probe timeout (detection probes, VERIFYING gate).
PROBE_TIMEOUT_S = 10.0

# A probe failure that proves nothing (a timeout, an engine that stopped generating) convicts
# only after this many consecutive polling rounds; a healthy round clears the count. Proven
# deaths (the classes below) convict on the spot: the request-path replay waits one polling
# round for exactly that removal.
_CONVICTION_ROUNDS = 2
_AUTHORITATIVE_DEATH_CLASSES = frozenset({"ActorGCSDead", "EngineDeadError"})

# Bound for the generation-readiness probe (probe_generation): below PROBE_TIMEOUT_S, so its
# classified error reaches the supervisor before the manager-side wait reports a generic timeout.
_GENERATE_PROBE_TIMEOUT_S = 8.0

# Bound for the update_weights-entry detection round (see
# ReplicaFaultSupervisor.probe_membership): a round that overruns falls
# back to the last snapshot — the commit watchdog remains the backstop.
_ENTRY_ROUND_TIMEOUT_S = 30.0

# Upper bound for the checkpoint cold-start locate (a hung shared FS must not stall the cold start).
_LOCATE_TIMEOUT_S = 30.0

# A restart that has not finished within this bound counts as unavailable to the
# starved-trainer check (see ReplicaRuntimeState / MembershipSnapshot.hang_reason):
# a hung relaunch never finishes by itself and must not hold the job forever.
_RESTART_STALL_S = 1800.0

# Upper bound on the membership pull behind the starved-sample check
# (make_starved_check): the check runs on the sampling actor's coordinator, and an
# unanswered manager must not turn the check itself into a hang.
_MEMBERSHIP_PULL_TIMEOUT_S = 5.0

# Request-path bounded replay (replay is inherent to fault_tolerance.enabled=true —
# there is deliberately no disable switch). The replay count is the user knob
# ``max_request_replays``; the recovery window is internal.
ENGINE_RECOVERY_TIMEOUT_S = 300.0


# ── Error taxonomy ────────────────────────────────────────────────────────────


class ReplicaRestartError(RuntimeError):
    """Restart primitive failed (cleanup/fence/probe). Fail-closed: keep ISOLATED."""


# Exception classes that mean "the engine/actor died" (as opposed to a bad
# request): matched by class name anywhere on the cause chain.
ENGINE_FAILURE_CLASSES = {"EngineDeadError", "ActorDiedError", "RayActorError", "WorkerCrashedError"}


def _iter_exception_causes(exc: BaseException):
    """Yield ``exc`` and each successive ``__cause__``/``cause`` node, stopping at
    the first node without an inner cause (cycle-safe)."""
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        inner = getattr(current, "__cause__", None)
        if inner is None:
            inner = getattr(current, "cause", None)
        if inner is None:
            return
        current = inner


def _unwrap_ray_exception(exc: BaseException) -> BaseException:
    """Ray wraps task exceptions; classify on the innermost cause."""
    last = exc
    for node in _iter_exception_causes(exc):
        last = node
    if getattr(last, "__cause__", None) is not None or getattr(last, "cause", None) is not None:
        # A cycle means no natural end: classify on the outermost exception.
        return exc
    return last


def is_engine_failure(exc: BaseException) -> bool:
    """Engine/actor death classes only; request-parameter errors propagate untouched."""
    for node in _iter_exception_causes(exc):
        if type(node).__name__ in ENGINE_FAILURE_CLASSES:
            return True
    return False


# ── Replica runtime state and evidence ────────────────────────────────────────


class ReplicaRuntimeState(str, Enum):
    SERVING = "serving"
    ISOLATED = "isolated"
    RESTARTING = "restarting"
    COLD_START = "cold_start"
    VERIFYING = "verifying"
    DEAD = "dead"


@dataclass(frozen=True)
class FaultEvidence:
    """One observation of a (suspected) fault; frozen so it is safe across retries."""

    source: str
    """Where the evidence came from: "detect_faults" | "actor_state"."""

    error_class: str
    """Normalized failure class, e.g. "EngineDeadError" | "ActorDiedError" | "check_health_failed"."""


@dataclass(frozen=True)
class MembershipSnapshot:
    """Authoritative membership snapshot pulled by the driver-side reconcile at
    every ``update_weights`` entry: the manager is the single source of truth
    and the checkpoint manager's bookkeeping is a derived copy.
    """

    replicas: list
    """Syncable replicas (SERVING / COLD_START) — the weight-sync group members;
    everything else is fenced out of the group."""

    group_generation: int
    """Fencing generation: bumped at every conviction; the next sync builds
    under the derived name."""

    fatal_error: Optional[str]
    """Not None when every replica is DEAD — the sync pipeline fails closed."""

    hang_reason: Optional[str] = None
    """Why a trainer waiting for samples must stop waiting, or None; see
    ``ReplicaFaultSupervisor._hang_reason`` for the availability rule."""


# ── Recovery budgets ──────────────────────────────────────────────────────────


class RestartBudget:
    """Per-replica anti-flapping budget: sliding-window count plus a forced
    cooldown so a crash-looping engine cannot burn it in one burst."""

    def __init__(self, max_restarts: int = 3, window_s: float = 3600.0, cooldown_s: float = 30.0):
        self.max_restarts = max_restarts
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self._events: list[float] = []

    def try_acquire_state(self) -> str:
        """Return "acquired", "cooldown" or "exhausted".

        A cooldown rejection is pacing, not exhaustion: the caller keeps the
        replica ISOLATED and retries on the next polling round.
        """
        now = time.monotonic()
        self._events = [ts for ts in self._events if now - ts <= self.window_s]
        if self._events and now - self._events[-1] < self.cooldown_s:
            return "cooldown"
        if len(self._events) >= self.max_restarts:
            return "exhausted"
        self._events.append(now)
        return "acquired"


@dataclass
class EngineRecovery:
    """Bounded-replay budget for one ``generate()`` call. The deadline starts
    lazily at the first engine failure — the window exists to cover the rebuild."""

    timeout: float
    max_retries: int
    poll_interval_s: float
    retries: int = 0
    deadline: float | None = None

    def failed(self) -> None:
        """Count one engine failure; raises RuntimeError past the retry limit (stop-loss)."""
        if self.deadline is None:
            self.deadline = time.monotonic() + self.timeout
        self.retries += 1
        if self.retries > self.max_retries:
            raise RuntimeError(f"engine recovery gave up after {self.retries - 1} failed replays")

    def replay_backoff_s(self) -> float:
        """Wait before the next replay: one poll interval after the first failure, doubling per
        failed replay. The manager's poll is the load balancer's only writer, so a replay sent
        sooner would be routed back to the failed server (sticky session) and spend budget for
        nothing."""
        return self.poll_interval_s * 2 ** (self.retries - 1)

    def remaining(self) -> float:
        """Time left in the recovery window; TimeoutError once exhausted."""
        if self.deadline is None:
            return self.timeout
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("engine recovery window exhausted")
        return remaining


def make_engine_recovery(fault_tolerance_cfg: Any) -> EngineRecovery:
    """Request-path replay budget: replay count and poll interval from the
    fault-tolerance config, recovery window from the module's internal tunable."""
    return EngineRecovery(
        timeout=ENGINE_RECOVERY_TIMEOUT_S,
        max_retries=int(getattr(fault_tolerance_cfg, "max_request_replays", 3)),
        poll_interval_s=float(getattr(fault_tolerance_cfg, "probe_interval_s", 5.0)),
    )


# ── Engine-process identity and cleanup ───────────────────────────────────────


def verify_process_dead(pid: int, create_time: float) -> bool:
    """Whether the process identified by ``(pid, create_time)`` is dead.

    ``create_time`` pins the identity so a recycled PID cannot impersonate the
    original; a zombie counts as dead.
    """
    try:
        proc = psutil.Process(int(pid))
    except (psutil.NoSuchProcess, ValueError):
        return True
    try:
        if abs(proc.create_time() - float(create_time)) > 1e-6:
            return True  # PID was recycled; the original process is gone.
        return proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


class EngineProcessAccounting:
    """Track — and verified-cleanup — the engine-owned child processes of one server actor (direct
    children minus the construction-time baseline, so pre-existing children are never touched).
    :meth:`shutdown_owned` is the verified cleanup ladder: bounded wait -> SIGTERM -> SIGKILL; any
    survivor raises, since it would fight its replacement for the same devices."""

    def __init__(self):
        self._pid = os.getpid()
        self._baseline = {child.pid for child in self._snapshot_children()}
        self._owned: list[psutil.Process] = []

    def _snapshot_children(self) -> list[psutil.Process]:
        try:
            return psutil.Process(self._pid).children(recursive=False)
        except psutil.Error:
            return []

    def record(self) -> list[psutil.Process]:
        """Refresh the owned set: current direct children minus the baseline."""
        current = {child.pid: child for child in self._snapshot_children()}
        self._owned = [child for pid, child in current.items() if pid not in self._baseline]
        return list(self._owned)

    @staticmethod
    def _is_running_alive(proc: psutil.Process) -> bool:
        try:
            return proc.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def shutdown_owned(self, wait_s: float = 5.0, term_s: float = 2.0, kill_s: float = 2.0) -> None:
        """Bounded wait -> SIGTERM -> SIGKILL over the owned children; any
        survivor raises (the engine's own graceful shutdown is the caller's
        business and may fail without blocking this ladder)."""
        owned = [proc for proc in self._owned if self._is_running_alive(proc)]
        if not owned:
            return

        _, alive = psutil.wait_procs(owned, timeout=wait_s)
        if alive:
            for proc in alive:
                try:
                    proc.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(alive, timeout=term_s)
        if alive:
            for proc in alive:
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(alive, timeout=kill_s)

        survivors = [proc for proc in alive if self._is_running_alive(proc)]
        if survivors:
            raise ReplicaRestartError(
                f"{len(survivors)} owned engine process(es) survived the cleanup ladder "
                f"(pids={[p.pid for p in survivors]}); refusing to restart — a surviving "
                "engine would contend with its replacement for the same devices"
            )


# ── Checkpoint cold start ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class WeightSourceOverride:
    """Checkpoint cold start: the replacement engine cold-loads this checkpoint HF export at
    startup and its version stamp is set to ``global_steps``. Rides the restart chain explicitly
    (``replica.restart(weight_source=...)`` -> ``launch_servers(weight_source=...)`` -> server
    constructor)."""

    model_path: str
    global_steps: Optional[int] = None


class CheckpointUnavailable(FileNotFoundError):
    """No checkpoint usable for a cold start under the given root."""


def _hf_export_ready(hf_dir: str) -> bool:
    """An engine-cold-startable HF export: config + tokenizer + safetensors shards."""
    if not os.path.isdir(hf_dir):
        return False
    names = set(os.listdir(hf_dir))
    if "config.json" not in names:
        return False
    if not any(name.endswith(".safetensors") for name in names):
        return False
    return any(name.startswith("tokenizer") for name in names)


def _locate_cold_start_checkpoint(root: str) -> tuple[str, int]:
    """Locate the tracker-pointed checkpoint's HF export directory.

    ``latest_checkpointed_iteration.txt`` is the trainer's commit pointer (written last, after the
    save completes), so the tracked step is the cold-start candidate; the only other gate is an HF
    export an engine can boot from (Megatron (v2) nests it under ``model/huggingface``, FSDP writes
    ``huggingface`` directly). A torn tracker or half-written step raises — no scan, no fallback;
    the caller defers the replica to the next weight sync.

    Returns:
        ``(model_path, global_step)``: the HF export directory and its step number.

    Raises:
        CheckpointUnavailable: no usable cold-start source under ``root``.
    """
    if not root or not os.path.isdir(root):
        raise CheckpointUnavailable(f"checkpoint root does not exist or is not a directory: {root!r}")

    tracker = os.path.join(root, "latest_checkpointed_iteration.txt")
    tracked_step = None
    if os.path.isfile(tracker):
        try:
            with open(tracker) as f:
                tracked_step = int(f.read().strip())
        except (OSError, ValueError):
            logger.warning("unreadable tracker file %s; no checkpoint to cold start from", tracker)
    if tracked_step is None:
        raise CheckpointUnavailable(f"no readable tracker under {root!r}")

    step_dir = os.path.join(root, f"global_step_{tracked_step}", "actor")
    for hf_dir in (os.path.join(step_dir, "model", "huggingface"), os.path.join(step_dir, "huggingface")):
        if _hf_export_ready(hf_dir):
            return hf_dir, tracked_step
    raise CheckpointUnavailable(f"step {tracked_step} carries no engine-cold-startable HF export")


# ── Supervisor ────────────────────────────────────────────────────────────────


def _get_actor_state_dict(handle) -> Optional[dict]:
    """Actor state via the Ray GCS state API (the ``_is_worker_alive`` pattern)."""
    try:
        from ray.experimental.state.api import get_actor

        return get_actor(handle._actor_id.hex())
    except Exception:
        return None


class ReplicaFaultSupervisor:
    """Detection + orchestration state machine owned by the actorized ``LLMServerManager``.

    The poll is the single detection path (no client-to-manager report channel) and the supervisor
    is the load balancer's only writer: the request path never removes a server, it spaces its
    replays by ``probe_interval_s`` instead. ``start()`` spawns the periodic polling task; recovery
    runs as on-demand asyncio tasks, so a restart never blocks the manager's other RPCs.
    """

    def __init__(
        self,
        manager: Any,
        config: Any,
    ):
        self._ensure_logger_handler()
        self._manager = manager
        self._config = config
        self._states: dict[str, ReplicaRuntimeState] = {}
        self._budgets: dict[str, RestartBudget] = {}
        self._restarting_since: dict[str, float] = {}
        self._convicted_from: dict[str, ReplicaRuntimeState] = {}
        self._failed_rounds: dict[str, int] = {}
        self._recovering: set[str] = set()
        self._recovery_tasks: set[asyncio.Task] = set()  # strong refs so rebuilds are not GC-ed
        self._poll_task: asyncio.Task | None = None
        self._last_issued_syncable_keys: set[str] | None = None

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _replica_key(replica) -> str:
        return f"{replica.replica_rank}{getattr(replica, 'name_suffix', '') or ''}"

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Validate applicability, then start the periodic polling task on the
        manager actor's event loop (must be called from a coroutine context)."""
        self._validate_applicability()
        self._ensure_live_logging()
        self._poll_task = asyncio.create_task(self._poll_loop())

    @staticmethod
    def _ensure_logger_handler() -> None:
        """Emit detection/recovery markers regardless of root-logger state:
        a dedicated stdout handler with propagation disabled, immune to
        later root-handler swaps."""
        if logger.handlers:
            return
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s:%(lineno)d] => %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

    @staticmethod
    def _ensure_live_logging() -> None:
        """Re-bind the root logger to the *current* stdout: a handler bound
        to a stale std stream (captured before Ray redirected the actor's
        std streams) silently swallows early records. Idempotent — a later
        full reconfigure simply replaces it."""
        root = logging.getLogger()
        live = sys.stdout if sys.stdout is not None else sys.stderr
        for handler in root.handlers:
            try:
                if getattr(handler, "stream", None) is live:
                    return
            except Exception:
                continue
        handler = logging.StreamHandler(live)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(name)s:%(message)s"))
        root.addHandler(handler)

    async def _poll_loop(self):
        interval = float(getattr(self._config, "probe_interval_s", 5.0))
        while True:
            await asyncio.sleep(interval)
            try:
                await self.detect_faults()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Same discipline as every detection round: a broken round must
                # never take the supervisor (or the manager actor) down.
                logger.warning("fault detection round failed (non-fatal)", exc_info=True)

    # ── detection ─────────────────────────────────────────────────────────────

    async def detect_faults(self) -> None:
        """One polling round: probe every registered replica concurrently and
        reconcile runtime states. Never raises: a broken detection channel
        must not break the sync or the actor."""
        replicas = list(getattr(self._manager, "rollout_replicas", []) or [])
        await asyncio.gather(*(self._probe_and_classify(replica, self._replica_key(replica)) for replica in replicas))

    async def _probe_replica(self, replica) -> Optional[FaultEvidence]:
        """One health pass: GCS actor states (authoritative) + engine probe."""
        actors = list(getattr(replica, "servers", []) or []) + list(getattr(replica, "workers", []) or [])
        for actor in actors:
            # Blocking GCS query — keep it off the manager actor's event loop.
            state_dict = await asyncio.to_thread(_get_actor_state_dict, actor)
            if state_dict is not None and state_dict.get("state") != "ALIVE":
                return FaultEvidence(source="actor_state", error_class="ActorGCSDead")
        try:
            await asyncio.wait_for(replica.check_health(), timeout=PROBE_TIMEOUT_S)
        except asyncio.TimeoutError:
            return FaultEvidence(source="detect_faults", error_class="probe_timeout")
        except Exception as exc:
            inner = _unwrap_ray_exception(exc)
            return FaultEvidence(source="detect_faults", error_class=type(inner).__name__)
        return None

    async def _probe_and_classify(self, replica, key: str) -> None:
        state = self._states.get(key, ReplicaRuntimeState.SERVING)
        if state in (ReplicaRuntimeState.RESTARTING, ReplicaRuntimeState.VERIFYING, ReplicaRuntimeState.DEAD):
            # RESTARTING / VERIFYING are driven by their own recovery task; DEAD is terminal.
            return
        if state == ReplicaRuntimeState.ISOLATED:
            # A failed or deferred restart left "retry on next evidence" — a
            # polling round is that evidence.
            evidence = await self._probe_replica(replica)
            if evidence is not None:
                self._on_confirmed(replica, key, evidence)
                return
            if key in self._recovering:
                # A restart is being orchestrated; its outcome decides.
                return
            # Healthy while isolated, with no restart in flight: only a false
            # conviction reaches here (a failed restart leaves no server to
            # answer the probe).
            await self._revert_false_conviction(replica, key)
        # SERVING, or COLD_START awaiting promotion — if it died meanwhile,
        # the poll is the backstop that convicts it.
        evidence = await self._probe_replica(replica)
        if evidence is None:
            self._failed_rounds.pop(key, None)
            return
        if evidence.error_class not in _AUTHORITATIVE_DEATH_CLASSES:
            # Not a proven death: convict only if the next polling round fails too.
            rounds = self._failed_rounds.get(key, 0) + 1
            self._failed_rounds[key] = rounds
            if rounds < _CONVICTION_ROUNDS:
                logger.info(
                    "replica %s: probe failure %s (round %d of %d) — waiting for the next polling round",
                    key,
                    evidence.error_class,
                    rounds,
                    _CONVICTION_ROUNDS,
                )
                return
        self._failed_rounds.pop(key, None)
        self._on_confirmed(replica, key, evidence)

    # ── orchestration ─────────────────────────────────────────────────────────

    def _on_confirmed(self, replica, key: str, evidence: FaultEvidence) -> None:
        logger.warning(
            "replica %s confirmed dead (source=%s, error=%s) — scheduling recovery",
            key,
            evidence.source,
            evidence.error_class,
        )
        previous = self._states.get(key, ReplicaRuntimeState.SERVING)
        if previous is not ReplicaRuntimeState.ISOLATED:
            self._convicted_from[key] = previous
        self._states[key] = ReplicaRuntimeState.ISOLATED
        self._schedule_recovery(replica, key, evidence)

    async def _revert_false_conviction(self, replica, key: str) -> None:
        """Put a falsely convicted replica back to the state it was convicted from, instead of
        leaving it fenced forever. Convicted while SERVING: the isolation closed the server's
        admission gate, so reopen it (resume) before the replica takes traffic again. Convicted
        while COLD_START: the engine never held the trainer's weights — it stays out of the load
        balancer and the next weight sync finishes its recovery (that path reopens the gate)."""
        logger.warning("replica %s: ISOLATED but probe now healthy — the conviction was a false alarm", key)
        if self._convicted_from.get(key) == ReplicaRuntimeState.COLD_START:
            self._states[key] = ReplicaRuntimeState.COLD_START
            return
        try:
            # Resume first: a registered server must admit requests.
            await asyncio.wait_for(replica.resume_generation(), timeout=PROBE_TIMEOUT_S)
            await self._register(replica, key)
        except Exception:
            logger.exception("returning replica %s to service failed; staying ISOLATED", key)

    def _schedule_recovery(self, replica, key: str, evidence: FaultEvidence) -> None:
        if key in self._recovering:
            logger.info("recovery already in flight for replica %s", key)
            return
        self._recovering.add(key)
        task = asyncio.create_task(self._recover_replica(replica, key, evidence))
        self._recovery_tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            self._recovering.discard(key)
            self._recovery_tasks.discard(finished)

        task.add_done_callback(_done)

    async def _recover_replica(self, replica, key: str, evidence: FaultEvidence) -> None:
        try:
            await self._handle_confirmed_fault(replica, key, evidence)
        except Exception:
            logger.exception("recovery pipeline failed for replica %s; staying ISOLATED", key)
            self._states[key] = ReplicaRuntimeState.ISOLATED

    async def _handle_confirmed_fault(self, replica, key: str, evidence: FaultEvidence) -> None:
        """ISOLATED -> (budget) -> restart -> weight-source pick -> VERIFYING -> SERVING/DEAD.

        With a checkpoint weight source the rebuilt replica cold-loads it, stamps the version,
        verifies and re-registers at once, trailing the trainer by at most the save interval.
        Without one it lands on COLD_START: the next weight sync installs its weights and the
        sync-succeeded notification finishes recovery."""
        # Fences before any budget decision: the dead replica leaves the LB and
        # the next sync rebuilds under a new group name (also holds on DEAD).
        await self._isolate(replica, key)
        self._manager.invalidate_group()

        budget = self._budgets.get(key)
        if budget is None:
            budget = RestartBudget(max_restarts=int(getattr(self._config, "max_restarts", 3)))
            self._budgets[key] = budget
        verdict = budget.try_acquire_state()
        if verdict == "exhausted":
            logger.error("restart budget exhausted for replica %s — going DEAD", key)
            self._states[key] = ReplicaRuntimeState.DEAD
            self._check_all_dead()
            return
        if verdict == "cooldown":
            # Pin the state: a direct caller may reach this branch without a
            # prior ISOLATED conviction.
            self._states[key] = ReplicaRuntimeState.ISOLATED
            logger.info(
                "restart for replica %s deferred by the anti-flap cooldown; staying ISOLATED (retry on next poll)",
                key,
            )
            return

        self._states[key] = ReplicaRuntimeState.RESTARTING
        self._restarting_since[key] = time.monotonic()
        override = await self._plan_weight_source()
        try:
            await replica.restart(weight_source=override)
        except Exception:
            logger.exception("restart failed for replica %s; staying ISOLATED (retry on next polling round)", key)
            self._states[key] = ReplicaRuntimeState.ISOLATED
            return

        self._states[key] = ReplicaRuntimeState.COLD_START

        if override is None:
            # Deferred weight sync: wait for the next weight sync; its
            # completion notification (weight_sync_succeeded) finishes recovery.
            logger.warning(
                "replica %s relaunched without a checkpoint weight source (deferred to the next weight sync)", key
            )
            return

        # A failure here falls back to the deferred-weight-sync semantics: the
        # rebuild is up, so stranding it ISOLATED would fence a healthy
        # replica forever; as COLD_START the next sync finishes recovery.
        try:
            new_server = replica.servers[0]
            await new_server.set_global_steps.remote(override.global_steps)
            self._states[key] = ReplicaRuntimeState.VERIFYING
            await self._verify(replica, expected_version=override.global_steps)
            await self._register(replica, key)
        except Exception:
            logger.exception("post-restart verification failed for replica %s; deferring to the next weight sync", key)
            self._states[key] = ReplicaRuntimeState.COLD_START
            return
        logger.info("replica %s recovered via checkpoint cold start at version %s", key, override.global_steps)

    async def weight_sync_succeeded(self, global_steps: Optional[int] = None) -> None:
        """A weight sync installing ``global_steps`` completed: promote every COLD_START replica that
        now reports exactly that version (verified, then re-registered).

        The exact-version check keeps out replicas the sync did not cover — one that landed on
        COLD_START while a sync was already in flight, or one a failed checkpoint cold start left
        stamped with an older version. Without a version nothing is promoted; a failed promotion
        returns the replica to COLD_START."""
        if global_steps is None:
            logger.info(
                "weight sync without a version stamp completed; COLD_START replicas wait for the next versioned sync"
            )
            return
        for replica in getattr(self._manager, "rollout_replicas", []) or []:
            key = self._replica_key(replica)
            if self._states.get(key) != ReplicaRuntimeState.COLD_START:
                continue
            self._states[key] = ReplicaRuntimeState.VERIFYING
            try:
                await self._verify(replica, expected_version=global_steps)
                await self._register(replica, key)
            except Exception as exc:
                logger.warning(
                    "replica %s not promoted after the weight sync (%s: %s); retrying on the next sync",
                    key,
                    type(exc).__name__,
                    exc,
                )
                self._states[key] = ReplicaRuntimeState.COLD_START
                continue
            logger.info(
                "replica %s recovered via weight sync (installed version %s, verified, registered)", key, global_steps
            )

    async def _isolate(self, replica, key: str) -> None:
        """LB CAS fence + best-effort abort of the dead replica.

        The balancer is embedded in the manager actor (the supervisor's host),
        so these are in-process calls — no cross-actor RPC."""
        lb = self._manager.global_load_balancer
        address = getattr(replica, "_server_address", None)
        handle = getattr(replica, "_server_handle", None)
        if address is not None:
            try:
                lb.remove_server_if_current(address, handle)
            except Exception:
                logger.warning("CAS removal unavailable; falling back to remove_servers", exc_info=True)
                try:
                    lb.remove_servers([address])
                except Exception:
                    logger.warning("remove_servers fallback failed (non-fatal)", exc_info=True)
        try:
            await asyncio.wait_for(replica.abort_all_requests(reject_request=True), timeout=PROBE_TIMEOUT_S)
        except Exception:
            # Expected when the actor is already gone — best-effort by design.
            logger.debug("best-effort abort on dead replica %s failed (expected)", key, exc_info=True)

    async def _plan_weight_source(self) -> Optional[WeightSourceOverride]:
        """Locate a checkpoint for a cold start; on any miss defer the
        replica to the next weight sync. The result rides the restart chain
        explicitly (``replica.restart(weight_source=...)``)."""
        if str(getattr(self._config, "weight_source", "checkpoint")) != "checkpoint":
            return None
        trainer_cfg = getattr(getattr(self._manager, "config", None), "trainer", None)
        checkpoint_dir = getattr(trainer_cfg, "default_local_dir", None)
        if not checkpoint_dir:
            logger.warning(
                "no checkpoint root for the cold start (trainer.default_local_dir unset) "
                "— deferring to the next weight sync"
            )
            return None
        checkpoint_dir = str(checkpoint_dir)

        try:
            model_path, global_steps = await asyncio.wait_for(
                asyncio.to_thread(_locate_cold_start_checkpoint, checkpoint_dir),
                timeout=_LOCATE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "checkpoint locate timed out after %ss — deferring to the next weight sync", _LOCATE_TIMEOUT_S
            )
            return None
        except Exception as exc:
            logger.warning(
                "checkpoint cold start unavailable (%s: %s) — deferring to the next weight sync",
                type(exc).__name__,
                exc,
            )
            return None
        logger.info("checkpoint cold start from %s (version %s)", model_path, global_steps)
        return WeightSourceOverride(model_path=model_path, global_steps=global_steps)

    async def _verify(self, replica, expected_version: Optional[int]) -> None:
        """VERIFYING: health probe + version stamp check."""
        await asyncio.wait_for(replica.check_health(), timeout=PROBE_TIMEOUT_S)
        if expected_version is not None:
            server = replica.servers[0]
            actual = await server.get_global_steps.remote()
            if actual != expected_version:
                raise ReplicaRestartError(
                    f"version stamp mismatch after restart: expected {expected_version}, got {actual}"
                )

    async def _register(self, replica, key: str) -> None:
        """Re-register with the LB — strictly the last step of recovery.
        In-process calls into the embedded balancer (same actor)."""
        lb = self._manager.global_load_balancer
        lb.add_servers({replica.server_address: replica.server_handle})
        lb.clear_sticky_cache()
        self._states[key] = ReplicaRuntimeState.SERVING

    def _check_all_dead(self) -> None:
        replica_keys = {self._replica_key(r) for r in getattr(self._manager, "rollout_replicas", []) or []}
        dead_keys = {k for k, s in self._states.items() if s == ReplicaRuntimeState.DEAD}
        if replica_keys and dead_keys >= replica_keys:
            message = "all rollout replicas are DEAD"
            logger.critical(message)
            # Fatal lives on the manager (the membership authority); the
            # pulled snapshot propagates it and the next update_weights
            # fails closed.
            self._manager.mark_fatal(message)

    # ── membership authority ──────────────────────────────────────────────────

    def get_membership(self) -> MembershipSnapshot:
        """Authoritative membership snapshot for the pull reconcile: syncable replicas (SERVING /
        COLD_START), the group generation, the fatal flag and the trainer's ``hang_reason``.

        Membership growth re-fences the group: a rebuilt replica re-entering the syncable set
        changes the next sync's world_size/ranks, and the survivors' cached fenced group (same
        fence value, stale layout) would trip the engines' idempotent-reuse asserts and stall the
        fresh worker's rendezvous. Convictions already fence shrinks; growth is fenced here.
        """
        replicas = []
        syncable_keys = set()
        states: list[ReplicaRuntimeState] = []
        stalled_restarts = 0
        syncable = (ReplicaRuntimeState.SERVING, ReplicaRuntimeState.COLD_START)
        for replica in getattr(self._manager, "rollout_replicas", []) or []:
            key = self._replica_key(replica)
            state = self._states.get(key, ReplicaRuntimeState.SERVING)
            states.append(state)
            if state is ReplicaRuntimeState.RESTARTING and self._is_restart_stalled(key):
                stalled_restarts += 1
            if state in syncable:
                replicas.append(replica)
                syncable_keys.add(key)
        if self._last_issued_syncable_keys is not None and syncable_keys - self._last_issued_syncable_keys:
            generation = self._manager.invalidate_group()
            logger.info("membership growth re-fenced: weight-sync group generation -> %s", generation)
        self._last_issued_syncable_keys = syncable_keys
        return MembershipSnapshot(
            replicas=replicas,
            group_generation=getattr(self._manager, "_group_generation", 0),
            fatal_error=getattr(self._manager, "_fatal_error", None),
            hang_reason=self._hang_reason(states, stalled_restarts),
        )

    def _is_restart_stalled(self, key: str) -> bool:
        """Whether the replica's restart overstayed ``_RESTART_STALL_S``."""
        started = self._restarting_since.get(key)
        return started is not None and time.monotonic() - started > _RESTART_STALL_S

    def _hang_reason(self, states: list[ReplicaRuntimeState], stalled_restarts: int = 0) -> Optional[str]:
        """Why a trainer waiting for samples must stop waiting, or None.

        Only a starved trainer consults it: one that still has samples reaches its next weight sync,
        which promotes the COLD_START replicas by itself. Available means serving, or recovering
        without the trainer's help (ISOLATED / RESTARTING / VERIFYING; a RESTARTING replica only
        until its restart overstays ``_RESTART_STALL_S``) — COLD_START and DEAD are not.
        """
        unavailable = {ReplicaRuntimeState.COLD_START, ReplicaRuntimeState.DEAD}
        min_ratio = float(getattr(self._config, "min_alive_ratio", 0.5))
        available = sum(state not in unavailable for state in states) - stalled_restarts
        if not states or (available and available / len(states) >= min_ratio):
            return None
        breakdown = Counter(state.value for state in states if state in unavailable)
        if stalled_restarts:
            breakdown["restarting_stalled"] = stalled_restarts
        detail = ", ".join(f"{name}={count}" for name, count in sorted(breakdown.items()))
        return (
            f"only {available} of {len(states)} rollout replicas are available while the trainer waits "
            f"for samples (min_alive_ratio={min_ratio}; {detail})"
        )

    async def probe_membership(self) -> MembershipSnapshot:
        """Fresh membership for the ``update_weights`` entry: run one detection round now (bounded),
        then build the snapshot.

        The periodic poll's view can be up to ``probe_interval_s`` stale: a replica that died inside
        that window would otherwise enter the sync group as SERVING and stall the transfer until the
        commit watchdog fails the attempt. One fresh round convicts it here, so the survivors sync
        without waiting for the rebuild (which rejoins at the following sync). A round that
        overruns or raises falls back to the last snapshot (the commit watchdog is the backstop).
        """
        try:
            await asyncio.wait_for(self.detect_faults(), timeout=_ENTRY_ROUND_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                "update_weights-entry detection round did not finish within %.0fs; using the last membership snapshot",
                _ENTRY_ROUND_TIMEOUT_S,
            )
        except Exception:
            logger.warning("update_weights-entry detection round failed (non-fatal)", exc_info=True)
        return self.get_membership()

    # ── applicability gate ────────────────────────────────────────────────────

    def _validate_applicability(self) -> None:
        """Fail-loud applicability gate."""
        self.validate_applicability(
            self._manager.rollout_config,
            getattr(self._manager, "model_config", None),
            hybrid=getattr(self._manager, "worker_group", None) is not None,
        )

    @staticmethod
    def validate_applicability(rollout_cfg: Any, model_cfg: Any = None, *, hybrid: bool = False) -> None:
        """Fail-loud applicability gate for ``rollout.fault_tolerance``: a pure config check with no
        supervisor state, so ``LLMServerManager.__init__`` runs it before any engine launches and
        :meth:`ReplicaFaultSupervisor.start` re-runs it unchanged.

        Args:
            rollout_cfg: ``actor_rollout_ref.rollout``.
            model_cfg: ``actor_rollout_ref.model``.
            hybrid: the manager colocates rollout with the trainer workers; replica restart is only
                implemented for standalone replicas.
        """
        if hybrid:
            raise NotImplementedError(
                "rollout.fault_tolerance requires standalone rollout replicas: colocated/hybrid rollout "
                "(trainer.v1.trainer_mode=sync|colocate_async, or separate_async with "
                "hybrid_rollout.enable_switch=True) is not supported; use trainer.v1.trainer_mode=separate_async "
                "with hybrid_rollout.enable_switch=False"
            )
        disaggregation = getattr(rollout_cfg, "disaggregation", None)
        if disaggregation is not None and getattr(disaggregation, "enabled", False):
            raise NotImplementedError("rollout.fault_tolerance is not supported with PD disaggregation")
        rollout_name = str(getattr(rollout_cfg, "name", ""))
        if rollout_name != "vllm":
            # restart needs the server-side FT contract (check_health /
            # shutdown / receipt-aware generate) — only vllm ships it.
            raise NotImplementedError(f"rollout.fault_tolerance does not support rollout.name={rollout_name!r} yet")
        if int(getattr(rollout_cfg, "nnodes", 1)) != 1:
            raise NotImplementedError("rollout.fault_tolerance requires a single-node replica (nnodes == 1)")
        lora_rank = int(getattr(model_cfg, "lora_rank", 0) or 0)
        lora_merged = bool(getattr(getattr(model_cfg, "lora", None), "get", lambda *_: False)("merge", False))
        if lora_rank > 0 and not lora_merged:
            raise NotImplementedError(
                "rollout.fault_tolerance requires merged full weights (unmerged LoRA is not supported)"
            )
        engine_cfg = getattr(rollout_cfg, "checkpoint_engine", None)
        backend = str(getattr(engine_cfg, "backend", "") or "")
        if backend == "delta_sharded":
            # delta_sharded breaks the cold-start premise.
            raise NotImplementedError(
                "rollout.fault_tolerance is not supported with checkpoint_engine.backend=delta_sharded"
            )
        if backend and backend != "naive":
            from verl.checkpoint_engine.base import CheckpointEngineRegistry

            engine_cls = CheckpointEngineRegistry.get(backend)
            if getattr(engine_cls, "is_vllm_native", False):
                # The vLLM-native transfer path bypasses the fenced weight sync
                # (no completion notification, so a rebuilt replica is never
                # promoted back into service).
                raise NotImplementedError(
                    f"rollout.fault_tolerance does not support the vLLM-native weight-transfer backends yet "
                    f"(checkpoint_engine.backend={backend})"
                )
            engine_params = inspect.signature(engine_cls.init_process_group).parameters
            if "group_generation" not in engine_params and not any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in engine_params.values()
            ):
                # Every sync after a conviction passes the fencing generation;
                # an engine without the parameter would fail only then (e.g.
                # sharded_nixl, which keeps its own membership bookkeeping).
                raise NotImplementedError(
                    "rollout.fault_tolerance requires a checkpoint engine whose init_process_group accepts "
                    f"group_generation (checkpoint_engine.backend={backend} does not)"
                )
        vllm_engine_kwargs = getattr(getattr(rollout_cfg, "engine_kwargs", None), "get", lambda *_: None)("vllm") or {}
        executor_backend = vllm_engine_kwargs.get("distributed_executor_backend")
        transfer_backend = (vllm_engine_kwargs.get("weight_transfer_config") or {}).get("backend")
        # The verified shutdown only accounts for the 'mp' engine process tree;
        # sharded_rdt forces the 'ray' executor.
        if executor_backend not in (None, "mp") or transfer_backend == "sharded_rdt":
            raise NotImplementedError(
                "rollout.fault_tolerance requires the vLLM 'mp' executor: leave engine_kwargs.vllm."
                "distributed_executor_backend unset or 'mp' (sharded_rdt forces 'ray')"
            )
        quantization = getattr(rollout_cfg, "quantization", None)
        if quantization is not None and getattr(quantization, "enabled", False):
            raise NotImplementedError(
                "rollout.fault_tolerance does not support quantized rollout (refit × HF cold start unverified)"
            )
        fault_tolerance_cfg = getattr(rollout_cfg, "fault_tolerance", None)
        if fault_tolerance_cfg is not None and getattr(fault_tolerance_cfg, "enabled", False):
            min_alive_ratio = float(getattr(fault_tolerance_cfg, "min_alive_ratio", 0.5))
            if not 0.0 <= min_alive_ratio <= 1.0:
                raise ValueError(
                    f"rollout.fault_tolerance.min_alive_ratio must be within [0, 1], got {min_alive_ratio}"
                )
            if float(getattr(fault_tolerance_cfg, "probe_interval_s", 5.0)) <= 0.0:
                raise ValueError("rollout.fault_tolerance.probe_interval_s must be > 0")
            weight_source = str(getattr(fault_tolerance_cfg, "weight_source", "checkpoint"))
            if weight_source not in ("checkpoint", "next_weight_sync"):
                raise ValueError(
                    f"rollout.fault_tolerance.weight_source must be 'checkpoint' or 'next_weight_sync', "
                    f"got {weight_source!r}"
                )

    # ── observability ─────────────────────────────────────────────────────────

    def get_state(self, replica_key: str) -> ReplicaRuntimeState:
        return self._states.get(replica_key, ReplicaRuntimeState.SERVING)


# ── Driver-side hooks (wired by the trainer) ──────────────────────────────────


def make_pre_sync_reconcile(checkpoint_manager, manager_handle):
    """The checkpoint manager's pre-sync hook: run one detection round on
    the manager, then pull the resulting authoritative membership snapshot
    into the checkpoint manager (``sync_membership``) at the only boundary
    that reads it — the entry view must be fresh, or a replica that died
    inside the detection window would enter the sync group as SERVING."""

    async def _reconcile() -> None:
        snapshot = await manager_handle.probe_and_get_membership.remote()
        checkpoint_manager.sync_membership(snapshot)

    return _reconcile


def make_sync_succeeded_callback(manager_handle):
    """The checkpoint manager's sync-succeeded callback: fire-and-forget RPC
    into the manager actor with the installed version, so the rebuilt replicas
    that now hold exactly that version walk verification -> re-registration. A
    lost notification is retried by the next sync."""

    def _succeeded(global_steps: Optional[int]) -> None:
        manager_handle.weight_sync_succeeded.remote(global_steps)

    return _succeeded


def make_starved_check(manager_handle):
    """The sampling actor's starved-sample check: pull the membership snapshot while a sample request
    waits for data, and raise once the rollout can no longer produce samples (fatal state, or fewer
    available replicas than ``min_alive_ratio`` requires), so the waiting trainer fails instead of
    hanging. An unanswered pull skips the round."""

    def _check() -> None:
        import ray

        try:
            snapshot = ray.get(manager_handle.get_membership.remote(), timeout=_MEMBERSHIP_PULL_TIMEOUT_S)
        except ray.exceptions.GetTimeoutError:
            return
        if snapshot.fatal_error is not None:
            raise RuntimeError(f"rollout fault tolerance is in a fatal state: {snapshot.fatal_error}")
        if snapshot.hang_reason is not None:
            raise RuntimeError(f"rollout cannot produce samples: {snapshot.hang_reason}")

    return _check


async def probe_generation(engine: Any, *, paused: bool) -> None:
    """Generation-readiness probe behind the server's ``check_health``: asks the engine whether it
    can still run the model (vLLM >= 0.35: ``check_health_generate``, which includes the liveness
    check), so an engine that is alive but wedged is reported instead of passing the liveness-only
    check forever.

    Engines without the call (older vLLM) are silently liveness-only, and so is a server whose
    generation is paused: a weight sync pauses the engine on purpose. A probe that could not run
    the model at all (``probe_failed``) is logged, not raised: it also covers platforms without
    the forward probe, where a restart can never help, while a hang surfaces as ``probe_timeout``.
    """
    generate_probe = getattr(engine, "check_health_generate", None)
    if generate_probe is None or paused:
        return
    try:
        await generate_probe(_GENERATE_PROBE_TIMEOUT_S)
    except Exception as exc:
        if getattr(exc, "reason", None) != "probe_failed":
            raise
        _warn_inconclusive_probe(str(exc))


@functools.lru_cache(maxsize=4)
def _warn_inconclusive_probe(detail: str) -> None:
    logger.warning("generation-readiness probe could not run the model (%s); treated as inconclusive", detail)
