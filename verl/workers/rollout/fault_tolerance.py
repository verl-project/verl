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

This module itself imports neither vllm, sglang nor torch, so its semantics stay
CPU-testable. (Importing it as ``verl.workers.rollout.fault_tolerance`` still runs the
package init, which imports torch; see :data:`_NODE_TASK_STARTUP_ALLOWANCE_S`.)
Nothing here runs unless ``rollout.fault_tolerance.enabled`` is true.

Design invariant — fault tolerance must never stall the flows it watches. The manager
actor's event loop also serves the embedded load balancer (a high-frequency, latency-sensitive
path that predates this module). Rules for any change to this module:
- The supervisor never blocks the load balancer. Its waits run on its own tasks (the polling
  loop and one task per recovery), and a call into the balancer is a constant-time,
  in-process one; nothing on the request path waits on the supervisor.
- Keep the event loop free of blocking calls, awaiting whatever can be awaited (a Ray
  object ref) directly. A thread is for the calls that have no form to await (``ray.kill``,
  actor-state queries, worker-group or actor construction), and a bounded wait never runs
  on one: a thread cannot be cancelled, so it would outlive the wait.
- Bound every remote wait this module adds, so a wedged peer fails the affected replica
  instead of freezing the loop.
- Stay inside the rollout side. The module neither calls into the trainer nor hooks its
  loops; what a weight update needs from it (the syncable replicas, the fencing
  generation, the fatal flag) travels with the pool's weight-transfer targets, and what
  a trainer waiting for samples needs (``LLMServerManager.sample_wait_verdict``: the
  fatal flag, or the unavailable window) is read back through the manager, as is whether
  a replica a weight sync was issued to has been convicted since
  (``LLMServerManager.issued_member_convicted``). Reading a
  documented trainer config key is fine: the cold start takes its checkpoint directory
  from ``trainer.default_local_dir``.
"""

import asyncio
import functools
import glob
import inspect
import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

import psutil
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.model_merger.output_validation import validate_hf_model_output

logger = logging.getLogger(__name__)


# ── Internal tunables (exposed knobs live in RolloutFaultToleranceConfig) ──────────

# Bound for the replica calls that do not reach the engine: the best-effort abort of an
# isolated replica and the resume of a falsely convicted one.
PROBE_TIMEOUT_S = 10.0

# Bound for the step of one process-death probe sent to a replica's node (see
# confirm_process_dead); the wait for it can run longer by the node-task startup allowance.
_NODE_PROBE_TIMEOUT_S = 5.0

# Startup allowance on top of every node-task bound (see run_on_node). A fresh task worker on the
# node imports this module by reference, and the package init of ``verl.workers.rollout`` imports
# torch: about 4 s on an idle machine, 14 s measured on a loaded one. The bounds callers pass are
# for the step itself, so the startup must not eat them: a first probe that times out on a slow
# import fails the restart closed and spends restart budget on a healthy node. A starting worker
# cannot be told apart from a hung step, so a hung step gets the allowance as well.
_NODE_TASK_STARTUP_ALLOWANCE_S = 30.0

# Window within which the process-death probe has to confirm the death: it absorbs the
# lag between Ray reporting an actor dead and its process leaving the node. A probe still
# running when the window ends is awaited for its own bound before the restart fails closed.
_PROCESS_DEATH_CONFIRM_WINDOW_S = 30.0

# A probe failure that proves nothing (a timeout, an engine that stopped generating) convicts
# only after this many consecutive polling rounds; a healthy round clears the count. Proven
# deaths (the classes below) convict on the spot: the request-path replay waits one polling
# round for exactly that removal.
_CONVICTION_ROUNDS = 2
_AUTHORITATIVE_DEATH_CLASSES = frozenset({"ActorGCSDead", "EngineDeadError"})

# Bound for the generation-readiness probe (probe_generation): vLLM's default for its
# ``/health_generate``. The engine core answers between two of its scheduler steps, so a
# healthy engine is reported only once a single step overruns this bound.
_GENERATE_PROBE_TIMEOUT_S = 20.0

# Bound for ``check_health`` (the detection poll and the VERIFYING gate): above the
# generation-readiness probe, so the probe's classified error reaches the supervisor
# instead of the manager-side wait reporting a generic timeout, and below
# ``_ENTRY_ROUND_TIMEOUT_S`` so the update-entry round still records it.
_HEALTH_PROBE_TIMEOUT_S = _GENERATE_PROBE_TIMEOUT_S + 5.0

# Bound for the update_weights-entry detection round (see
# ReplicaFaultSupervisor.probe_syncable_replicas): a round that overruns falls
# back to the last replica states — the commit watchdog remains the backstop.
_ENTRY_ROUND_TIMEOUT_S = 30.0

# Bound for re-pointing the metrics targets after a recovery (``_refresh_metrics``). The
# refresh is not part of the recovery: a stalled write or reload must not keep the replica's
# key in ``_recovering``, or a later failure of the replica could never schedule its recovery.
_METRICS_REFRESH_TIMEOUT_S = 30.0

# Upper bound for the step of the checkpoint cold-start locate (a hung shared FS must not stall
# the cold start); like every node task it may run longer by the startup allowance.
_LOCATE_TIMEOUT_S = 30.0

# Grace window in which a trainer waiting for samples keeps waiting while every replica is
# COLD_START / DEAD (none SERVING, none self-recovering) with no weight sync in flight.
# A COLD_START replica whose promotion failed is retried by the polling rounds meanwhile; one
# that holds no synced version yet recovers only through the trainer's next weight sync, which
# a trainer blocked on samples never reaches. Once the window has elapsed,
# ``unavailable_grace_expired`` reports it and that trainer fails its job. It is not a
# fatal state: a trainer that is mid-step reaches its sync by itself, and that sync is
# what recovers those replicas.
_UNAVAILABLE_GRACE_S = 300.0

# A restart is not started for a replica that belongs to a weight sync still in flight (see
# ReplicaFaultSupervisor._in_flight_sync_member). The trainer takes the sync targets before
# every attempt and reports each success; a sync that ends any other way is covered by this
# bound, counted from the last time the targets were taken. Sized to exceed the sum of
# preparation, transfer (_BOUNDED_ABORT_S=1800s), finalize, and resume timeouts so the hold
# cannot expire while a transfer watchdog is still active.
_WEIGHT_SYNC_IN_FLIGHT_CAP_S = 3000.0

# Request-path bounded replay (replay is inherent to fault_tolerance.enabled=true —
# there is deliberately no disable switch). The replay count is the user knob
# ``max_request_replays``; the recovery window is internal.
ENGINE_RECOVERY_TIMEOUT_S = 300.0

# Checkpoint engines rollout fault tolerance refuses, each with its reason: an update under fault
# tolerance has to reach a changed set of replicas, and these engines cannot. Every other engine
# is admitted as it is; the vLLM-native transfers are refused by their class attribute
# (``is_vllm_native``) instead, and only nccl (the name the hccl engine registers under on Ascend)
# is fault-injection verified.
FT_UNSUPPORTED_BACKENDS = {
    "naive": "it transfers weights in process between a colocated trainer and rollout, "
    "so it has no transfer for a standalone pool",
    "delta_sharded": "it sends sparse deltas after the first full sync, "
    "so a rebuilt replica would silently install wrong weights",
    "kimi_ckpt_engine": "it does not rebuild its process group after a failed sync (rebuild_group "
    "does so only after a completed one), so a retry never rendezvouses with a changed membership",
}


# ── Error taxonomy ────────────────────────────────────────────────────────────


class ReplicaRestartError(RuntimeError):
    """Restart primitive failed (cleanup/fence/probe). Fail-closed: keep ISOLATED."""


class ReplicaTeardownError(ReplicaRestartError):
    """Teardown could not be verified (shutdown refused/timed out or process survived).
    Fail-closed: mark replica DEAD instead of retrying teardown on the same devices."""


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


@ray.remote(num_cpus=0)
def _run_on_node_task(fn, *args):
    return fn(*args)


async def run_on_node(node_id: str, fn, *args, timeout: float):
    """Run ``fn(*args)`` once on ``node_id`` and return what it returns.

    The manager actor that hosts the supervisor can be scheduled on any node,
    so whatever has to observe a replica's node (its processes, its files, its
    mounts) runs on that node. The task takes no CPU, so it starts even when
    the node's CPUs are fully reserved by the replicas. The pin is hard: the
    task never runs on another node.

    The wait is bounded by ``timeout`` plus a fixed startup allowance
    (:data:`_NODE_TASK_STARTUP_ALLOWANCE_S`), because a fresh worker on the
    node first imports this module. A task that overruns is cancelled and the
    wait raises ``asyncio.TimeoutError``:
    one that has not started is dropped, one that is running ends when its
    current call returns. Nothing stays behind on the node.

    A node that is not in the cluster any more, never seen or gone since the
    replica was launched, makes Ray refuse the task with
    ``TaskUnschedulableError``; it is reported here as
    :class:`ReplicaRestartError` and the submitting process stays alive
    (checked on Ray 2.41 for a node that died, from a driver and from an
    actor, and on 2.60 for an unknown node id).
    """
    if not node_id:
        raise ReplicaRestartError("the node of the replica is unknown, so no task can be run on it")
    task = _run_on_node_task.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    ).remote(fn, *args)
    try:
        return await asyncio.wait_for(task, timeout=timeout + _NODE_TASK_STARTUP_ALLOWANCE_S)
    except ray.exceptions.TaskUnschedulableError as exc:
        raise ReplicaRestartError(f"cannot run a task on node {node_id}: it is not part of the Ray cluster") from exc
    except asyncio.TimeoutError:
        ray.cancel(task)
        raise


def unlink_stale_weight_transfer_sockets(replica_rank: int) -> None:
    """Remove the weight-transfer IPC sockets a previous server of ``replica_rank``
    left on this node.

    The path embeds the Ray job id, which does not protect against a
    same-job restart: a stale file makes the new receiver fail. Meant to run
    on the replica's node through :func:`run_on_node`, where the sockets were
    created.
    """
    # Imported here to keep this module free of the engine packages.
    from verl.workers.rollout.vllm.utils.weight_transfer_sockets import weight_transfer_socket_path

    job_id = ray.get_runtime_context().get_job_id()
    for path in glob.glob(weight_transfer_socket_path(job_id, replica_rank, "*")):
        try:
            os.remove(path)
        except OSError:
            logger.warning("failed to unlink stale IPC socket %s", path, exc_info=True)


async def confirm_process_dead(node_id: str, pid: int, create_time: float) -> None:
    """Wait until ``node_id`` no longer runs the process ``(pid, create_time)``.

    Ray can report an actor dead before its process has left the node, and the
    replacement is about to use the same devices. The process is inspected
    from its own node; the check is retried within a bounded window because
    the process may take a moment to exit, and a window that ends without a
    confirmation fails closed.
    """
    deadline = time.monotonic() + _PROCESS_DEATH_CONFIRM_WINDOW_S
    while True:
        try:
            dead = await run_on_node(node_id, verify_process_dead, pid, create_time, timeout=_NODE_PROBE_TIMEOUT_S)
            if dead:
                return
        except Exception as exc:
            logger.debug("process-death probe on node %s did not answer (pid=%s): %s", node_id, pid, exc)
        if time.monotonic() >= deadline:
            raise ReplicaRestartError(
                f"could not confirm that process {pid} left node {node_id} in time "
                f"(window {_PROCESS_DEATH_CONFIRM_WINDOW_S:g}s); refusing to relaunch"
            )
        await asyncio.sleep(1.0)


class EngineProcessAccounting:
    """Track — and verified-cleanup — the engine-owned child processes of one server actor (direct
    children minus the construction-time baseline, so pre-existing children are never touched).
    :meth:`shutdown_owned` is the verified cleanup ladder: bounded wait -> SIGTERM -> SIGKILL; any
    survivor raises, since it would fight its replacement for the same devices."""

    def __init__(self):
        self._pid = os.getpid()
        snapshot = self._snapshot_children()
        self._scan_failed = snapshot is None
        self._baseline: Optional[set[int]] = {child.pid for child in snapshot} if snapshot is not None else None
        self._owned: list[psutil.Process] = []

    def _snapshot_children(self) -> Optional[list[psutil.Process]]:
        try:
            return psutil.Process(self._pid).children(recursive=False)
        except psutil.Error:
            return None

    def record(self) -> list[psutil.Process]:
        """Refresh the owned set: current direct children minus the baseline."""
        if self._baseline is None:
            # Construction-time baseline scan failed: do not adopt unknown
            # pre-existing children into _owned; keep _scan_failed latched so
            # shutdown refuses to issue a witness.
            self._scan_failed = True
            return list(self._owned)
        snapshot = self._snapshot_children()
        if snapshot is None:
            self._scan_failed = True
            return list(self._owned)
        self._scan_failed = False
        current = {child.pid: child for child in snapshot}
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
        if owned:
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
        if self._scan_failed:
            raise ReplicaRestartError("process enumeration failed during shutdown; child cleanup cannot be verified")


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


class CheckpointRootMissing(CheckpointUnavailable):
    """The checkpoint root does not exist where it was looked up.

    Raised when the lookup runs on a rollout node: either nothing has been
    saved yet, or the node does not see the directory the trainer saves to.
    """


def _hf_export_ready(hf_dir: str) -> bool:
    """An engine-cold-startable HF export: tokenizer files and a complete weight set.

    Completeness is the merger's own rule (``validate_hf_model_output``: a readable config, every
    indexed shard present and nonempty). An export with a missing or empty shard cannot be loaded,
    so it is no cold-start source: the replica defers to the next weight sync instead of spending a
    restart attempt on a load bound to fail."""
    if not os.path.isdir(hf_dir):
        return False
    names = os.listdir(hf_dir)
    if not any(name.endswith(".safetensors") for name in names):
        return False
    if not any(name.startswith("tokenizer") for name in names):
        return False
    try:
        validate_hf_model_output(hf_dir)
    except RuntimeError:
        return False
    return True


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
        raise CheckpointRootMissing(f"checkpoint root does not exist or is not a directory: {root!r}")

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


_SYNCABLE_STATES = (ReplicaRuntimeState.SERVING, ReplicaRuntimeState.COLD_START)
# A replica in one of these states was convicted: nothing still waiting on it can complete.
_CONVICTED_STATES = (ReplicaRuntimeState.ISOLATED, ReplicaRuntimeState.DEAD)

# How often a weight sync checks whether a replica it is still waiting on has been convicted
# meanwhile: the trainer's commit wait and the pool's calls on the replicas.
CONVICTED_MEMBER_POLL_S = 1.0


def _query_actor_state(handle) -> tuple[bool, Optional[dict]]:
    """Query an actor's state through Ray's state API.

    Returns ``(ok, state_dict)`` where ``ok=False`` means the state query itself
    raised an error (unavailable), distinct from ``(True, None)`` (not found).

    Every actor-state query of this module goes through here. The state API is an
    HTTP call to the head node's dashboard, and the rollout manager actor is not
    pinned to a node, so on more than one node the dashboard has to be reachable
    from every node (start the head with ``--dashboard-host=0.0.0.0``, as
    ``docs/start/multinode.rst`` does). Where it is not, detection still works: a
    failed query reads as unknown and the engine probe decides. A restart does
    not: it cannot confirm that the old actors are gone, and the replica goes DEAD.
    """
    try:
        from ray.experimental.state.api import get_actor

        return True, get_actor(handle._actor_id.hex())
    except Exception:
        return False, None


def _get_actor_state_dict(handle) -> Optional[dict]:
    """Actor state through Ray's state API (the ``_is_worker_alive`` pattern);
    ``None`` when the actor is not found or the query itself failed."""
    ok, state = _query_actor_state(handle)
    return state if ok else None


class ReplicaFaultSupervisor:
    """Detection + orchestration state machine owned by the actorized ``LLMServerManager``.

    The manager keeps its replicas in pools; this supervisor watches one of
    them and reaches everything through the manager: the pool's replicas
    (``supervised_replicas()``), the embedded load balancer, and the fencing
    state the weight sync reads back (``invalidate_group()`` /
    ``mark_fatal()``).

    The poll is the single detection path (no client-to-manager report channel) and the supervisor
    is the load balancer's only writer: the request path never removes a server, it spaces its
    replays by ``probe_interval_s`` instead. ``start()`` spawns the periodic polling task; recovery
    runs as on-demand asyncio tasks, so a restart never blocks the manager's other RPCs.
    """

    def __init__(
        self,
        manager: Any,
        config: Any,
        rollout_config: Any,
        model_config: Any = None,
        *,
        hybrid: bool = False,
    ):
        self._ensure_logger_handler()
        self._manager = manager
        self._config = config
        self._rollout_config = rollout_config
        self._model_config = model_config
        self._hybrid = hybrid
        self._states: dict[str, ReplicaRuntimeState] = {}
        self._budgets: dict[str, RestartBudget] = {}
        self._failed_rounds: dict[str, int] = {}
        self._recovering: set[str] = set()
        self._recovery_tasks: set[asyncio.Task] = set()  # strong refs so rebuilds are not GC-ed
        self._incarnations: dict[str, int] = {}
        """Bumped whenever a recovery is scheduled for a replica: a probe that began before
        the bump answers about the incarnation that was replaced (see _probe_and_classify)."""
        self._poll_task: asyncio.Task | None = None
        self._last_issued_syncable_keys: set[str] | None = None
        self._weight_sync_issued_at: float | None = None
        self._unavailable_since: float | None = None
        self._synced_version: int | None = None
        """Version of the last weight sync that completed with a version stamp."""
        self._pending_promotions: dict[str, int] = {}
        """A COLD_START replica that was not promoted to a version it may hold, by key, with
        that version: the polling rounds retry it (see _promote)."""
        self._promoting: set[str] = set()

    def _replicas(self) -> list:
        """The replicas of the supervised pool, as the manager holds them now."""
        return list(self._manager.supervised_replicas() or [])

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _replica_key(replica) -> str:
        return f"{replica.replica_rank}{getattr(replica, 'name_suffix', '') or ''}"

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Validate applicability, then start the periodic polling task on the
        manager actor's event loop (must be called from a coroutine context)."""
        self._validate_applicability()
        self._poll_task = asyncio.create_task(self._poll_loop())

    @staticmethod
    def _ensure_logger_handler() -> None:
        """Emit detection/recovery markers regardless of root-logger state:
        a dedicated stdout handler with propagation disabled, immune to
        later root-handler swaps. The root logger itself is left alone: the manager
        process's other loggers report as they do without fault tolerance."""
        if logger.handlers:
            return
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s:%(lineno)d] => %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False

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

    async def detect_faults(self, *, proven_deaths_only: bool = False) -> None:
        """One polling round: probe every registered replica concurrently and
        reconcile runtime states. Never raises: a broken detection channel
        must not break the sync or the actor.

        A round with ``proven_deaths_only`` runs outside the polling cadence
        (the update-weights entry): it convicts a proven death at once and
        leaves an unproven failure to the periodic poll, so that two rounds
        seeing one failure never pass for the two polling rounds a conviction
        needs."""
        replicas = self._replicas()
        await asyncio.gather(
            *(self._probe_and_classify(replica, self._replica_key(replica), proven_deaths_only) for replica in replicas)
        )
        if not proven_deaths_only:
            self._check_unavailable_grace()

    async def _probe_replica(self, replica) -> Optional[FaultEvidence]:
        """One health pass: actor states from Ray's state API (authoritative) + engine probe."""
        actors = list(getattr(replica, "servers", []) or []) + list(getattr(replica, "workers", []) or [])
        for actor in actors:
            # Blocking state-API query — keep it off the manager actor's event loop.
            state_dict = await asyncio.to_thread(_get_actor_state_dict, actor)
            if state_dict is not None and state_dict.get("state") != "ALIVE":
                return FaultEvidence(source="actor_state", error_class="ActorGCSDead")
        try:
            await asyncio.wait_for(replica.check_health(), timeout=_HEALTH_PROBE_TIMEOUT_S)
        except asyncio.TimeoutError:
            return FaultEvidence(source="detect_faults", error_class="probe_timeout")
        except Exception as exc:
            inner = _unwrap_ray_exception(exc)
            return FaultEvidence(source="detect_faults", error_class=type(inner).__name__)
        return None

    async def _probe_and_classify(self, replica, key: str, proven_deaths_only: bool = False) -> None:
        if key in self._promoting:
            # A promotion retry is in flight; it owns the replica until it settles.
            return
        state = self._states.get(key, ReplicaRuntimeState.SERVING)
        if state in (ReplicaRuntimeState.RESTARTING, ReplicaRuntimeState.VERIFYING, ReplicaRuntimeState.DEAD):
            # RESTARTING / VERIFYING are driven by their own recovery task; DEAD is terminal.
            return
        if state == ReplicaRuntimeState.ISOLATED:
            # Conviction is irreversible in v1: once isolated (e.g. restart deferred by
            # in-flight weight sync or cooldown), retry recovery on the next regular poll
            # without requiring another failed probe.
            if proven_deaths_only or key in self._recovering:
                return
            self._on_confirmed(
                replica, key, FaultEvidence(source="detect_faults", error_class="deferred_recovery_retry")
            )
            return
        # SERVING, or COLD_START awaiting promotion — if it died meanwhile,
        # the poll is the backstop that convicts it.
        incarnation = self._incarnations.get(key, 0)
        evidence = await self._probe_replica(replica)
        if self._incarnations.get(key, 0) != incarnation:
            # A recovery was scheduled while the probe ran: the evidence is about the
            # replica that was replaced and must not convict the replacement.
            return
        if self._states.get(key, ReplicaRuntimeState.SERVING) not in (
            ReplicaRuntimeState.SERVING,
            ReplicaRuntimeState.COLD_START,
        ):
            return
        if evidence is None:
            self._failed_rounds.pop(key, None)
            if (
                not proven_deaths_only
                and not self._has_in_flight_sync()
                and key in self._pending_promotions
                and self._states.get(key) == ReplicaRuntimeState.COLD_START
            ):
                self._schedule_promotion_retry(replica, key)
            return
        if evidence.error_class not in _AUTHORITATIVE_DEATH_CLASSES:
            # Not a proven death: convict only if the next polling round fails too.
            if proven_deaths_only:
                return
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
        self._states[key] = ReplicaRuntimeState.ISOLATED
        self._pending_promotions.pop(key, None)  # whatever it held is gone with its engine
        self._schedule_recovery(replica, key, evidence)

    def _schedule_recovery(self, replica, key: str, evidence: FaultEvidence) -> None:
        if key in self._recovering:
            logger.info("recovery already in flight for replica %s", key)
            return
        self._recovering.add(key)
        self._incarnations[key] = self._incarnations.get(key, 0) + 1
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
        if self._in_flight_sync_member(key):
            # A restart kills the replica's weight-sync workers. Inside a sync they may be in a
            # collective, and killing them fails the sync for every member: stay ISOLATED and let
            # the polling rounds retry once the sync has ended.
            self._states[key] = ReplicaRuntimeState.ISOLATED
            logger.info("restart for replica %s deferred until the weight sync in flight has ended", key)
            return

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
        override = await self._plan_weight_source(replica)
        try:
            await replica.restart(weight_source=override)
        except ReplicaTeardownError:
            logger.exception("teardown verification failed for replica %s — going DEAD", key)
            self._states[key] = ReplicaRuntimeState.DEAD
            self._check_all_dead()
            return
        except Exception:
            logger.exception("restart failed for replica %s; staying ISOLATED (retry on next polling round)", key)
            self._states[key] = ReplicaRuntimeState.ISOLATED
            return

        if override is None:
            self._states[key] = ReplicaRuntimeState.COLD_START
            # Deferred weight sync: wait for the next weight sync; its
            # completion notification (weight_sync_succeeded) finishes recovery.
            logger.warning(
                "replica %s relaunched without a checkpoint weight source (deferred to the next weight sync)", key
            )
            return

        # A failure here falls back to the deferred-weight-sync semantics: the
        # rebuild is up, so stranding it ISOLATED would fence a healthy
        # replica forever; as COLD_START a polling round retries the promotion
        # and otherwise the next sync finishes recovery.
        self._states[key] = ReplicaRuntimeState.VERIFYING
        try:
            new_server = replica.servers[0]
            await asyncio.wait_for(
                new_server.set_global_steps.remote(override.global_steps), timeout=_HEALTH_PROBE_TIMEOUT_S
            )
        except Exception:
            logger.exception(
                "could not stamp replica %s with its checkpoint version; deferring to the next weight sync", key
            )
            self._states[key] = ReplicaRuntimeState.COLD_START
            return
        if await self._promote(replica, key, override.global_steps):
            logger.info("replica %s recovered via checkpoint cold start at version %s", key, override.global_steps)
            await self._refresh_metrics()

    async def _refresh_metrics(self) -> None:
        """A restarted replica reports its metrics under a new address: point the
        metrics targets at the pool again. Recovery is complete at this point, so
        a failed refresh is logged instead of raised."""
        try:
            await asyncio.wait_for(self._manager.refresh_pool_metrics(), timeout=_METRICS_REFRESH_TIMEOUT_S)
        except Exception:
            logger.warning("could not refresh the metrics targets after a recovery", exc_info=True)

    async def weight_sync_succeeded(self, global_steps: Optional[int] = None) -> None:
        """A weight sync installing ``global_steps`` completed: promote every COLD_START replica that
        now reports exactly that version (verified, then re-registered).

        The version check keeps out replicas the sync did not cover — one that landed on
        COLD_START while a sync was already in flight, or one a failed checkpoint cold start left
        stamped with an older version. Without a version nothing is promoted; a failed promotion
        returns the replica to COLD_START, to be retried by the polling rounds."""
        self._weight_sync_issued_at = None  # the sync that took the targets has ended
        if global_steps is None:
            logger.info(
                "weight sync without a version stamp completed; COLD_START replicas wait for the next versioned sync"
            )
            return
        self._synced_version = global_steps
        promoted = False
        for replica in self._replicas():
            key = self._replica_key(replica)
            if key in self._promoting:
                # A retry in flight is left to finish; it passes on the version recorded above. It
                # may be a stale one that found this version already installed and dropped its
                # pending entry: queue it again, or nothing would promote the replica before the
                # next sync. A retry that then succeeds clears the entry itself.
                if self._states.get(key) == ReplicaRuntimeState.COLD_START:
                    self._pending_promotions[key] = global_steps
                continue
            if self._states.get(key) != ReplicaRuntimeState.COLD_START:
                continue
            self._states[key] = ReplicaRuntimeState.VERIFYING
            promoted = await self._promote(replica, key, global_steps) or promoted
        if promoted:
            await self._refresh_metrics()

    async def _isolate(self, replica, key: str) -> None:
        """LB CAS fence + best-effort abort of the dead replica.

        The balancer is embedded in the manager actor (the supervisor's host),
        so these are in-process calls — no cross-actor RPC."""
        lb = self._manager.global_load_balancer
        for address, handle in replica.get_request_server_endpoints():
            if address is None:
                continue
            try:
                lb.remove_server_if_current(address, handle)
            except Exception:
                logger.warning("CAS removal unavailable; falling back to remove_servers", exc_info=True)
                try:
                    lb.remove_servers([address])
                except Exception:
                    logger.warning("remove_servers fallback failed (non-fatal)", exc_info=True)
        self._manager.refresh_pool_registry()
        try:
            await asyncio.wait_for(replica.abort_all_requests(reject_request=True), timeout=PROBE_TIMEOUT_S)
        except Exception:
            # Expected when the actor is already gone — best-effort by design.
            logger.debug("best-effort abort on dead replica %s failed (expected)", key, exc_info=True)

    async def _plan_weight_source(self, replica) -> Optional[WeightSourceOverride]:
        """Locate a checkpoint for a cold start; on any miss defer the
        replica to the next weight sync. The result rides the restart chain
        explicitly (``replica.restart(weight_source=...)``).

        The checkpoint is looked up from the replica's node, because that is
        where the rebuilt engine loads it from: a directory the node cannot
        read is no cold-start source, whatever the manager's node sees."""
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
        node_id = replica.server_node_id

        try:
            model_path, global_steps = await run_on_node(
                node_id, _locate_cold_start_checkpoint, str(checkpoint_dir), timeout=_LOCATE_TIMEOUT_S
            )
        except asyncio.TimeoutError:
            logger.warning(
                "checkpoint locate on node %s did not finish within its bound of %ss (plus the node-task "
                "startup allowance) — deferring to the next weight sync",
                node_id,
                _LOCATE_TIMEOUT_S,
            )
            return None
        except CheckpointRootMissing:
            logger.warning(
                "checkpoint cold start unavailable on node %s: no checkpoint directory at %s — deferring to "
                "the next weight sync. Either no checkpoint has been saved yet, or the directory is not "
                "visible from that node; with rollout replicas on several nodes it has to be on storage "
                "shared with every rollout node (see rollout.fault_tolerance.weight_source)",
                node_id,
                checkpoint_dir,
            )
            return None
        except Exception as exc:
            logger.warning(
                "checkpoint cold start unavailable on node %s (%s: %s) — deferring to the next weight sync",
                node_id,
                type(exc).__name__,
                exc,
            )
            return None
        logger.info("checkpoint cold start from %s (version %s)", model_path, global_steps)
        return WeightSourceOverride(model_path=model_path, global_steps=global_steps)

    async def _promote(self, replica, key: str, version: int) -> bool:
        """Register a COLD_START replica that holds ``version`` and answers; it is SERVING
        then, and COLD_START again otherwise.

        The version check keeps out replicas the sync did not cover — one that landed on
        COLD_START while a sync was already in flight, or one a failed checkpoint cold start
        left stamped with an older version: they wait for the sync that installs their version
        and are not retried. A replica that may hold ``version`` but failed its check is
        retried: with a single replica the trainer cannot reach the next sync, so the next
        sync's notification is no retry. The polling rounds re-run this for it
        (``_retry_promotion``). A version read that differs but is the last completed sync's
        also passes: a sync can complete while a retry of the previous version is in flight.
        The health check is repeated here although a polling round has just probed the
        replica: the retry is its own task and registers on this result. A probe can convict
        the replica while these checks run (a retry keeps it COLD_START): nothing is registered
        or reset then, its recovery takes over."""
        self._pending_promotions[key] = version
        # A conviction schedules a replacement and drops the pending entry: from then on the
        # replica's state and routing are the recovery's to set, whatever these checks yield.
        incarnation = self._incarnations.get(key, 0)

        def convicted() -> bool:
            return self._incarnations.get(key, 0) != incarnation

        try:
            server = replica.servers[0]
            actual = await asyncio.wait_for(server.get_global_steps.remote(), timeout=_HEALTH_PROBE_TIMEOUT_S)
            if actual != version and actual != self._synced_version:
                if not convicted():
                    self._pending_promotions.pop(key, None)
                    logger.info("replica %s holds version %s, not %s: it waits for its own sync", key, actual, version)
                    self._states[key] = ReplicaRuntimeState.COLD_START
                return False
            await asyncio.wait_for(replica.check_health(), timeout=_HEALTH_PROBE_TIMEOUT_S)
            if convicted():
                return False  # an answer from before the conviction registers nothing
            await self._register(replica, key)
        except Exception as exc:
            if not convicted():
                logger.warning(
                    "replica %s not promoted to version %s (%s: %s); a polling round retries",
                    key,
                    version,
                    type(exc).__name__,
                    exc,
                )
                self._states[key] = ReplicaRuntimeState.COLD_START
            return False
        self._pending_promotions.pop(key, None)
        logger.info("replica %s recovered at version %s (verified, registered)", key, actual)
        return True

    def _schedule_promotion_retry(self, replica, key: str) -> None:
        """One promotion retry at a time per replica. The replica stays COLD_START while it
        runs, so the unavailable window of a trainer waiting for samples keeps running."""
        self._promoting.add(key)
        task = asyncio.create_task(self._retry_promotion(replica, key))
        self._recovery_tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            self._promoting.discard(key)
            self._recovery_tasks.discard(finished)

        task.add_done_callback(_done)

    async def _retry_promotion(self, replica, key: str) -> None:
        version = self._pending_promotions.get(key)
        if version is not None and await self._promote(replica, key, version):
            # Refreshed in a task of its own: the retry ends once the promotion settles, so that
            # a slow refresh does not keep the probes off the replica (they skip one in _promoting).
            metrics = asyncio.create_task(self._refresh_metrics())
            self._recovery_tasks.add(metrics)
            metrics.add_done_callback(self._recovery_tasks.discard)

    async def _register(self, replica, key: str) -> None:
        """Re-register with the LB — strictly the last step of recovery.
        In-process calls into the embedded balancer (same actor)."""
        endpoints = dict(endpoint for endpoint in replica.get_request_server_endpoints() if endpoint[0] is not None)
        if not endpoints:
            # The replica has no server (a restart reset it meanwhile); registering it would route
            # requests to nothing.
            raise ReplicaRestartError(f"replica {key} has no server to register")
        lb = self._manager.global_load_balancer
        lb.add_servers(endpoints)
        lb.clear_sticky_cache()
        self._states[key] = ReplicaRuntimeState.SERVING
        self._manager.refresh_pool_registry()

    def _check_all_dead(self) -> None:
        replica_keys = {self._replica_key(r) for r in self._replicas()}
        dead_keys = {k for k, s in self._states.items() if s == ReplicaRuntimeState.DEAD}
        if replica_keys and dead_keys >= replica_keys:
            message = "all rollout replicas are DEAD"
            logger.critical(message)
            # Fatal lives on the manager (the membership authority); the
            # pulled snapshot propagates it and the next update_weights
            # fails closed.
            self._manager.mark_fatal(message)

    def _has_in_flight_sync(self) -> bool:
        if self._last_issued_syncable_keys is None or self._weight_sync_issued_at is None:
            return False
        return (time.monotonic() - self._weight_sync_issued_at) <= _WEIGHT_SYNC_IN_FLIGHT_CAP_S

    def _pool_unavailable(self) -> bool:
        """Whether no replica can serve or recover on its own right now: every replica is
        COLD_START or DEAD, and no weight sync is in flight."""
        replicas = self._replicas()
        return (
            bool(replicas)
            and not self._has_in_flight_sync()
            and all(
                self._state_of(replica) in (ReplicaRuntimeState.COLD_START, ReplicaRuntimeState.DEAD)
                for replica in replicas
            )
        )

    def _check_unavailable_grace(self) -> None:
        """One polling round's bookkeeping of the unavailable window: it opens once the
        pool is unavailable (``_pool_unavailable``) and closes as soon as that changes.
        The round acts on nothing; the window is read by ``unavailable_grace_expired``
        for a trainer that waits for samples."""
        if not self._pool_unavailable():
            self._unavailable_since = None
        elif self._unavailable_since is None:
            self._unavailable_since = time.monotonic()

    def unavailable_grace_expired(self) -> Optional[str]:
        """Why a trainer waiting for samples must give up once every replica has been
        unavailable for the grace window, else ``None``. The manager answers the trainer's
        wait from here, so the supervisor stays inside the rollout side.

        The pool is checked again rather than taken from the last polling round: a replica
        that recovered since (promoted by a weight sync, or rebuilt on its own) closes the
        window at once. A round can come late, with a long ``probe_interval_s`` or
        actor-state queries waiting out their timeout, and a verdict read in that gap
        would fail a job whose replicas are serving again."""
        if not self._pool_unavailable():
            self._unavailable_since = None
            return None
        since = self._unavailable_since
        if since is None or time.monotonic() - since < _UNAVAILABLE_GRACE_S:
            return None
        return (
            "all rollout replicas have been unavailable (waiting for weight sync or DEAD) "
            f"for over {_UNAVAILABLE_GRACE_S:.0f}s"
        )

    # ── membership authority ──────────────────────────────────────────────────

    def _state_of(self, replica) -> ReplicaRuntimeState:
        return self._states.get(self._replica_key(replica), ReplicaRuntimeState.SERVING)

    def is_serving(self, replica) -> bool:
        """Whether the replica is registered with the load balancer."""
        return self._state_of(replica) is ReplicaRuntimeState.SERVING

    def is_syncable(self, replica) -> bool:
        """Whether a weight update has to reach the replica: it is serving, or it is
        rebuilt and waits for the update to install its weights."""
        return self._state_of(replica) in _SYNCABLE_STATES

    def is_convicted(self, replica) -> bool:
        """Whether the replica was convicted since (ISOLATED, or DEAD): a pool call that is
        still waiting on it is dropped, because its engine is gone and it will not answer."""
        return self._state_of(replica) in _CONVICTED_STATES

    def issued_member_convicted(self) -> bool:
        """Whether a replica the last weight sync was issued to has been convicted since: it can
        no longer answer that sync. Read-only, for the trainer's commit wait: unlike
        ``syncable_replicas`` it runs no detection round, re-fences nothing and leaves the
        in-flight bookkeeping alone."""
        return any(self._states.get(key) in _CONVICTED_STATES for key in (self._last_issued_syncable_keys or ()))

    def syncable_replicas(self) -> list:
        """The replicas the next weight sync has to reach: those in SERVING or
        COLD_START. Every other replica is fenced out of the weight-sync group.

        Any change of the set re-fences the group: a replica joining or
        leaving changes the next sync's world_size/ranks, and the survivors'
        cached fenced group (same fence value, stale layout) would trip the
        engines' idempotent-reuse asserts and stall the fresh worker's group
        rendezvous. A conviction raises the generation itself, but only after
        its own awaited steps, so the set is compared here as well, at the
        only point it is issued."""
        replicas = [replica for replica in self._replicas() if self.is_syncable(replica)]
        syncable_keys = {self._replica_key(replica) for replica in replicas}
        if self._last_issued_syncable_keys is not None and syncable_keys != self._last_issued_syncable_keys:
            generation = self._manager.invalidate_group()
            logger.info("membership change re-fenced: weight-sync group generation -> %s", generation)
        self._last_issued_syncable_keys = syncable_keys
        return replicas

    async def probe_syncable_replicas(self) -> list:
        """Fresh membership for the ``update_weights`` entry: run one
        detection round now (bounded), then return the syncable replicas.

        The periodic poll's view can be up to ``probe_interval_s`` stale: a
        replica that died inside that window would otherwise enter the sync
        group as SERVING and stall the transfer until the commit watchdog
        fails the attempt. One fresh round convicts a proven death here, so
        the survivors sync without waiting for the rebuild (which rejoins at
        the following sync); an unproven failure stays with the periodic poll.
        A round that overruns or raises falls back to the last replica states
        (the commit watchdog is the backstop).
        """
        try:
            await asyncio.wait_for(self.detect_faults(proven_deaths_only=True), timeout=_ENTRY_ROUND_TIMEOUT_S)
        except asyncio.TimeoutError:
            logger.warning(
                "update_weights-entry detection round did not finish within %.0fs; using the last replica states",
                _ENTRY_ROUND_TIMEOUT_S,
            )
        except Exception:
            logger.warning("update_weights-entry detection round failed (non-fatal)", exc_info=True)
        # From here until the completion notification, the replicas issued below may have their
        # weight-sync workers inside a collective (see _in_flight_sync_member).
        self._weight_sync_issued_at = time.monotonic()
        return self.syncable_replicas()

    def _in_flight_sync_member(self, key: str) -> bool:
        """Whether ``key`` belongs to a weight sync that may still be transferring: the trainer
        took the sync targets with the replica among them, and no completion notification has
        arrived since. A replica the entry round itself leaves out is not among them."""
        issued_at = self._weight_sync_issued_at
        return (
            issued_at is not None
            and time.monotonic() - issued_at < _WEIGHT_SYNC_IN_FLIGHT_CAP_S
            and key in (self._last_issued_syncable_keys or ())
        )

    # ── applicability gate ────────────────────────────────────────────────────

    def _validate_applicability(self) -> None:
        """Fail-loud applicability gate."""
        self.validate_applicability(self._rollout_config, self._model_config, hybrid=self._hybrid)

    @staticmethod
    def validate_applicability(rollout_cfg: Any, model_cfg: Any = None, *, hybrid: bool = False) -> None:
        """Fail-loud applicability gate for ``rollout.fault_tolerance``: a pure config
        check with no supervisor state, so ``LLMServerManager`` runs it before
        it launches the engines of a pool and :meth:`ReplicaFaultSupervisor.start`
        re-runs it unchanged.

        Args:
            rollout_cfg: ``actor_rollout_ref.rollout``.
            model_cfg: ``actor_rollout_ref.model``.
            hybrid: the manager also holds a hybrid pool, whose replicas
                share GPUs with the training workers; replica restart is only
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
        replica_world_size = (
            int(getattr(rollout_cfg, "tensor_model_parallel_size", 1) or 1)
            * int(getattr(rollout_cfg, "data_parallel_size", 1) or 1)
            * int(getattr(rollout_cfg, "pipeline_model_parallel_size", 1) or 1)
        )
        gpus_per_node = int(getattr(rollout_cfg, "n_gpus_per_node", 1) or 0)
        if replica_world_size > gpus_per_node:
            # restart() tears down and relaunches one single-node replica; a replica
            # that spans nodes needs a coordinated restart of every node's part.
            raise NotImplementedError(
                "rollout.fault_tolerance requires single-node rollout replicas: tensor_model_parallel_size * "
                f"data_parallel_size * pipeline_model_parallel_size (= {replica_world_size}) must not exceed "
                f"rollout.n_gpus_per_node (= {gpus_per_node}). The replicas themselves may be spread over any "
                "number of nodes (rollout.nnodes)."
            )
        lora_cfg = getattr(model_cfg, "lora", None)
        nested_lora_rank = getattr(lora_cfg, "get", lambda *_: None)("rank", None)
        lora_rank = int(nested_lora_rank or getattr(model_cfg, "lora_rank", 0) or 0)
        lora_merged = bool(getattr(lora_cfg, "get", lambda *_: False)("merge", False))
        if lora_rank > 0 and not lora_merged:
            raise NotImplementedError(
                "rollout.fault_tolerance requires merged full weights (unmerged LoRA is not supported)"
            )
        engine_cfg = getattr(rollout_cfg, "checkpoint_engine", None)
        backend = str(getattr(engine_cfg, "backend", "") or "")
        from verl.checkpoint_engine.base import CheckpointEngineRegistry

        if backend in FT_UNSUPPORTED_BACKENDS:
            # An update under fault tolerance has to reach a changed set of replicas. Every other
            # engine is admitted as it is: only nccl (the name the hccl engine registers under on
            # Ascend) is fault-injection verified.
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: "
                f"{FT_UNSUPPORTED_BACKENDS[backend]}"
            )
        from verl.utils.misc.import_utils import import_external_libs

        # Whatever class sits behind the name is looked up only after a plugin module had its
        # chance to register, as the manager and the workers arrange before their own lookups.
        import_external_libs(getattr(engine_cfg, "custom_backend_module", None) or None)
        engine_cls = CheckpointEngineRegistry.get(backend)
        if getattr(engine_cls, "is_vllm_native", False):
            # The vLLM-native transfer path bypasses the fenced weight sync
            # (no completion notification, so a rebuilt replica is never
            # promoted back into service).
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support the vLLM-native weight-transfer backends yet "
                f"(checkpoint_engine.backend={backend})"
            )
        # An engine asks for the fencing generation with needs_group_generation, and the manager
        # sends it only from the first build after a conviction or a failed attempt. An engine that
        # asks without a way to take it, or takes it without asking, would show that only there.
        parameters = inspect.signature(engine_cls.init_process_group).parameters
        takes_generation = "group_generation" in parameters
        takes_any_keyword = any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())
        needs_generation = bool(getattr(engine_cls, "needs_group_generation", False))
        if needs_generation and not (takes_generation or takes_any_keyword):
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: it asks "
                "for the fencing generation (needs_group_generation) but its init_process_group takes none"
            )
        if takes_generation and not needs_generation:
            raise NotImplementedError(
                f"rollout.fault_tolerance does not support checkpoint_engine.backend={backend!r}: its "
                "init_process_group takes group_generation but it does not set needs_group_generation"
            )
        vllm_engine_kwargs = getattr(getattr(rollout_cfg, "engine_kwargs", None), "get", lambda *_: None)("vllm") or {}
        underscore_executor = vllm_engine_kwargs.get("distributed_executor_backend")
        dashed_executor = vllm_engine_kwargs.get("distributed-executor-backend")
        if underscore_executor is not None and dashed_executor is not None and underscore_executor != dashed_executor:
            raise ValueError(
                "conflicting engine_kwargs.vllm keys: "
                f"distributed_executor_backend={underscore_executor!r} vs "
                f"distributed-executor-backend={dashed_executor!r}"
            )
        executor_backend = dashed_executor if dashed_executor is not None else underscore_executor
        transfer_backend = (vllm_engine_kwargs.get("weight_transfer_config") or {}).get("backend")
        # The verified shutdown only accounts for the 'mp' engine process tree;
        # sharded_rdt forces the 'ray' executor.
        if executor_backend not in (None, "mp") or transfer_backend == "sharded_rdt":
            raise NotImplementedError(
                "rollout.fault_tolerance requires the vLLM 'mp' executor: leave engine_kwargs.vllm."
                "distributed_executor_backend unset or 'mp' (sharded_rdt forces 'ray')"
            )
        # ``enabled`` is a property of the dataclass config and is absent on the Hydra DictConfig the
        # manager receives at runtime: read the fields it is derived from.
        quantization = getattr(rollout_cfg, "quantization", None)
        # vLLM also takes the method from engine_kwargs.vllm.quantization; a quantization the
        # HF model config declares itself is not seen here.
        quantized = bool(vllm_engine_kwargs.get("quantization")) or (
            quantization is not None
            and any(getattr(quantization, field, None) for field in ("linear", "moe", "config_file"))
        )
        if quantized:
            raise NotImplementedError(
                "rollout.fault_tolerance does not support quantized rollout (refit × HF cold start unverified)"
            )
        fault_tolerance_cfg = getattr(rollout_cfg, "fault_tolerance", None)
        if fault_tolerance_cfg is not None and getattr(fault_tolerance_cfg, "enabled", False):
            probe_interval_s = float(getattr(fault_tolerance_cfg, "probe_interval_s", 5.0))
            if not (math.isfinite(probe_interval_s) and probe_interval_s > 0):
                raise ValueError("rollout.fault_tolerance.probe_interval_s must be a finite number of seconds > 0")
            weight_source = str(getattr(fault_tolerance_cfg, "weight_source", "checkpoint"))
            if weight_source not in ("checkpoint", "next_weight_sync"):
                raise ValueError(
                    f"rollout.fault_tolerance.weight_source must be 'checkpoint' or 'next_weight_sync', "
                    f"got {weight_source!r}"
                )

    # ── observability ─────────────────────────────────────────────────────────

    def get_state(self, replica_key: str) -> ReplicaRuntimeState:
        return self._states.get(replica_key, ReplicaRuntimeState.SERVING)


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
