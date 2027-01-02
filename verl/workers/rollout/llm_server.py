# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Utility classes for manage and request LLM servers:
- LLMServerManager: rollout control plane as a single Ray actor per training job
  (zero CPUs): every replica pool and the one load balancer that routes to them.
- LLMServerClient: proxy client to request LLM servers, used by AgentLoopWorker.
"""

import asyncio
import inspect
import logging
import os
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import ray
from omegaconf import DictConfig, OmegaConf

from verl.single_controller.ray.base import RayResourcePool
from verl.utils import normalize_token_ids
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.logger.logging_utils import update_prometheus_config_async
from verl.utils.logger.rollout_trace import rollout_trace_op
from verl.utils.logger.tracking import RLInsightLogger
from verl.workers.rollout.replica import (
    RolloutPoolTargets,
    RolloutReplica,
    TokenOutput,
    collect_rollout_pool_targets,
    finish_replicas_after_drain,
    get_rollout_replica_class,
)
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config  # noqa: F401
from verl.workers.rollout.service_contracts import (
    EndpointDescriptor,
    EndpointState,
    PoolSnapshot,
    ReservationLease,
    RoutingDecision,
    RoutingRequest,
    ServerRole,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _as_actor(cls: type["LLMServerManager"]) -> "ray.actor.ActorClass":
    """Wrap a manager class as a zero-CPU Ray actor.

    Nothing in the actor ties it to the caller's node: the router config is read
    by the caller before the actor starts, and every port a replica needs is
    reserved on the node that uses it. Ray's default scheduling decides where
    the actor runs.
    """
    return ray.remote(cls).options(num_cpus=0)


def _setup_rollout_kv_cache_pool(rollout_config) -> None:
    """Start the job-level Mooncake master on the driver before the manager actor exists."""
    if rollout_config is None or not hasattr(rollout_config, "get"):
        return
    pool = rollout_config.get("kv_cache_pool")
    if pool is None or not bool(pool.get("enabled", False)):
        return
    if rollout_config.get("name") != "vllm":
        return
    from verl.workers.rollout.vllm.kv_cache_pool import setup_kv_cache_pool

    setup_kv_cache_pool(rollout_config)


def _apply_kv_cache_pool_address(rollout_config, source_config) -> None:
    """Copy ``mooncake_master.address`` from ``source_config`` onto ``rollout_config``."""
    if rollout_config is None or not hasattr(rollout_config, "get"):
        return
    pool = rollout_config.get("kv_cache_pool")
    if pool is None or not bool(pool.get("enabled", False)):
        return
    if rollout_config.get("name") != "vllm":
        return
    master = pool.get("mooncake_master")
    auto_start = True if master is None else bool(master.get("auto_start", True))
    current = None if master is None else master.get("address")
    if not auto_start or current:
        return
    address = None
    if source_config is not None and hasattr(source_config, "get"):
        source_pool = source_config.get("kv_cache_pool")
        source_master = None
        if source_pool is not None and hasattr(source_pool, "get"):
            source_master = source_pool.get("mooncake_master")
        if source_master is not None and hasattr(source_master, "get"):
            address = source_master.get("address") or None
    if not address:
        raise ValueError(
            "kv_cache_pool.mooncake_master.auto_start=True requires LLMServerManager.create "
            "to start mooncake_master on the driver from actor_rollout_ref.rollout. "
            "Enable kv_cache_pool on that config, or set auto_start=false and provide "
            "mooncake_master.address or mooncake_store.config_path."
        )
    OmegaConf.update(rollout_config, "kv_cache_pool.mooncake_master.address", address, force_add=True)


_MAX_PENDING_RELEASE_ATTEMPTS = 5
_MAX_PENDING_RELEASE_QUEUE = 1024
_RAW_NAMED_EXCESS_SLACK = 64
_MISSING_HANDLE = object()
_UNKNOWN_HANDLE = object()


def _ray_actor_id_bytes(handle: Any) -> bytes | str | None:
    """Extract stable Ray actor ID from a genuine ``ray.actor.ActorHandle``."""
    actor_handle_cls = getattr(getattr(ray, "actor", None), "ActorHandle", None)
    if not isinstance(actor_handle_cls, type) or not isinstance(handle, actor_handle_cls):
        return None
    actor_id = getattr(handle, "_ray_actor_id", None)
    if actor_id is None:
        return None
    for method_name in ("binary", "hex"):
        extractor = getattr(actor_id, method_name, None)
        if callable(extractor):
            try:
                value = extractor()
            except Exception:
                continue
            if type(value) in (bytes, str) and value:
                return value
    return None


def _same_endpoint_handle(left: Any, right: Any) -> bool:
    """Compare endpoint handles by identity, with Ray actor-ID stability across RPC."""
    if left is _MISSING_HANDLE or right is _MISSING_HANDLE or left is _UNKNOWN_HANDLE or right is _UNKNOWN_HANDLE:
        return False
    if left is right:
        return True
    if left is None or right is None:
        return False
    left_id = _ray_actor_id_bytes(left)
    if left_id is None:
        return False
    right_id = _ray_actor_id_bytes(right)
    return right_id is not None and type(left_id) is type(right_id) and left_id == right_id


def _get_balancer_per_server_inflight(
    balancer: Any,
    server_id: str,
    *,
    status_servers: Mapping[str, Any] | None = None,
) -> int | None:
    """Best-effort per-server inflight observation (never falls back to total)."""
    for method_name in ("get_inflight_count", "get_server_inflight"):
        get_inflight = getattr(balancer, method_name, None)
        if callable(get_inflight):
            try:
                count = get_inflight(server_id)
                if type(count) is int:
                    return count
            except Exception:
                pass
    inflight_map = getattr(balancer, "_inflight_requests", None)
    if isinstance(inflight_map, Mapping) and server_id in inflight_map:
        count = inflight_map[server_id]
        if type(count) is int:
            return count
    if isinstance(status_servers, Mapping) and server_id in status_servers:
        entry = status_servers[server_id]
        if isinstance(entry, Mapping) and "inflight" in entry:
            count = entry["inflight"]
            if type(count) is int:
                return count
        elif (
            type(entry) is int
            and isinstance(balancer, GlobalRequestLoadBalancer)
            and type(balancer).get_status is GlobalRequestLoadBalancer.get_status
        ):
            return entry
    return None


def _get_status_servers(balancer: Any) -> Mapping[str, Any] | None:
    get_status = getattr(balancer, "get_status", None)
    if not callable(get_status):
        return None
    try:
        status = get_status()
    except Exception:
        return None
    if isinstance(status, Mapping):
        servers = status.get("servers")
        if isinstance(servers, Mapping):
            return servers
    return None


def _balancer_needs_status_for_inflight(balancer: Any) -> bool:
    return (
        not callable(getattr(balancer, "get_inflight_count", None))
        and not callable(getattr(balancer, "get_server_inflight", None))
        and not isinstance(getattr(balancer, "_inflight_requests", None), Mapping)
    )


def _snapshot_balancer_server_state(
    balancer: Any,
    server_ids: Any,
) -> tuple[dict[str, tuple[bool, Any, int | None, Any]], int | None]:
    """Capture per-ID membership, handle, inflight count, epoch, and total inflight."""
    total_inflight: int | None = None
    get_total = getattr(balancer, "get_total_inflight", None)
    if callable(get_total):
        try:
            total = get_total()
            if type(total) is int:
                total_inflight = total
        except Exception:
            pass
    get_all = getattr(balancer, "get_all_servers", None)
    if not callable(get_all):
        return {}, total_inflight
    try:
        present = set(get_all())
    except Exception:
        return {}, total_inflight
    servers_map = getattr(balancer, "_servers", None)
    if not isinstance(servers_map, Mapping):
        servers_map = getattr(balancer, "servers", None)
    has_handle_map = isinstance(servers_map, Mapping)
    status_servers = _get_status_servers(balancer) if _balancer_needs_status_for_inflight(balancer) else None
    get_epoch = getattr(balancer, "get_server_epoch", None)
    if not callable(get_epoch):
        get_epoch = getattr(balancer, "get_registration_epoch", None)
    state: dict[str, tuple[bool, Any, int | None, Any]] = {}
    for sid in dict.fromkeys(server_ids):
        is_present = sid in present
        if has_handle_map and is_present == (sid in servers_map):
            handle = servers_map.get(sid, _MISSING_HANDLE)
        else:
            handle = _UNKNOWN_HANDLE
        inflight = (
            _get_balancer_per_server_inflight(balancer, sid, status_servers=status_servers) if is_present else None
        )
        epoch: Any = None
        if callable(get_epoch):
            try:
                epoch = get_epoch(sid)
            except Exception:
                epoch = None
        state[sid] = (is_present, handle, inflight, epoch)
    return state, total_inflight


def _normalize_legacy_endpoint_state(state: Any) -> EndpointState:
    if type(state) not in (EndpointState, str):
        raise TypeError(f"state must be EndpointState or plain str, got {type(state).__name__}")
    return EndpointState(state)


def _observe_total_inflight(balancer: Any) -> int | None:
    get_total = getattr(balancer, "get_total_inflight", None)
    if callable(get_total):
        try:
            raw_total = get_total()
            if type(raw_total) is int:
                return raw_total
        except Exception:
            pass
    return None


def _observe_legacy_inflight(balancer: Any, server_id: str) -> tuple[int | None, int | None]:
    """Capture independent ``(per_server, total)`` inflight counts for like-scoped comparison."""
    status_servers = _get_status_servers(balancer) if _balancer_needs_status_for_inflight(balancer) else None
    per_server = _get_balancer_per_server_inflight(balancer, server_id, status_servers=status_servers)
    return per_server, _observe_total_inflight(balancer)


def _observe_orphan_inflight(balancer: Any, server_id: str) -> tuple[int | None, int | None]:
    """Capture independent ``(per_server_orphan, total)`` counts for like-scoped comparison."""
    orphan_count: int | None = None
    orphan_map = getattr(balancer, "_orphaned_legacy_inflight", None)
    if not isinstance(orphan_map, Mapping):
        local_router = getattr(balancer, "_local_router", None)
        orphan_map = getattr(local_router, "_orphaned_legacy_inflight", None)
    if isinstance(orphan_map, Mapping):
        raw_orphan = orphan_map.get(server_id, 0)
        if type(raw_orphan) is int:
            orphan_count = raw_orphan
    return orphan_count, _observe_total_inflight(balancer)


@dataclass
class RolloutPool:
    """One group of replicas owned by :class:`LLMServerManager`."""

    name: str
    replicas: list[RolloutReplica]
    rollout_config: DictConfig
    """The rollout section the replicas were launched with. Its metrics settings
    (:attr:`disable_log_stats`, ``prometheus``) apply to this pool only."""
    server_addresses: list[str]
    server_handles: list["ray.actor.ActorHandle"]


class LLMServerClient:
    """
    A class to manage multiple OpenAI compatible LLM servers. This class provides
    - Load balance: least in-flight requests load balancing via global coordination
    - Sticky session: send multi-turn chat completions to same server for automatic prefix caching
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer). Optional; subclasses
                that manage server routing externally can pass None.
        """
        self.config = config
        self._load_balancer = load_balancer_handle
        # Balancer field declarations, queried lazily once.
        self._lb_require_acquire_fields: list[str] | None = None
        self._lb_require_release_fields: list[str] | None = None

    async def _acquire_server(self, request_id: str, **extra) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        # Only the declared fields are serialized.
        if self._lb_require_acquire_fields is None:
            acquire_fields, release_fields = await asyncio.gather(
                self._load_balancer.require_acquire_fields.remote(),
                self._load_balancer.require_release_fields.remote(),
            )
            self._lb_require_acquire_fields = list(acquire_fields)
            self._lb_require_release_fields = list(release_fields)
        fields = {name: extra[name] for name in self._lb_require_acquire_fields if name in extra}
        return await self._load_balancer.acquire_server.remote(request_id=request_id, **fields)

    def _release_server(self, server_id: str, request_id: str | None = None) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        pool = {"request_id": request_id}
        fields = {name: pool[name] for name in self._lb_require_release_fields if name in pool}
        self._load_balancer.release_server.remote(server_id=server_id, **fields)

    def _vllm_request_id(self, request_id: str) -> str:
        # request_id passed to vLLM. Default: a fresh uuid per turn so each turn
        # is an independent vLLM request. Under full_determinism the caller's
        # request_id is passed straight through so vLLM sees a stable id across runs.
        if getattr(self.config.actor_rollout_ref.rollout, "full_determinism", False):
            return request_id
        return uuid4().hex

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.

        Returns:
            TokenOutput | DiffusionOutput: token or diffusion output
        """
        server_id, server = await self._acquire_server(
            request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            **kwargs,
        )
        try:
            multimodal_kwargs = {}
            if audio_data is not None:
                multimodal_kwargs["audio_data"] = audio_data
            if mm_processor_kwargs:
                multimodal_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
            # SGLang cannot take raw frames: its video_data accepts only a path/url/base64 or a
            # processor_output dict. Always hand it the pre-computed payload (None when the model's
            # processor produced no pixel_values_videos, e.g. a non-Qwen-VL family) and never the raw
            # frames -- dropping video beats sending SGLang tensors it cannot parse. vLLM keeps the
            # frames and never enters this branch. Neither server signature accepts **kwargs, so pop.
            mm_processor_output = kwargs.pop("mm_processor_output", None)
            if self.config.actor_rollout_ref.rollout.name == "sglang":
                video_data = mm_processor_output
            # priority is only supported by vLLM rollout server.
            priority = kwargs.pop("priority", 0)
            priority_kwargs = (
                {"priority": priority} if priority != 0 and self.config.actor_rollout_ref.rollout.name == "vllm" else {}
            )
            output: TokenOutput = await server.generate.remote(
                request_id=self._vllm_request_id(request_id),  # use new request_id for each turn
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                **multimodal_kwargs,
                **priority_kwargs,
                session_id=request_id,
                **kwargs,
            )
            global_steps = output.extra_fields.get("global_steps")
            output.extra_fields.setdefault("min_global_steps", global_steps)
            output.extra_fields.setdefault("max_global_steps", global_steps)
            return output
        finally:
            self._release_server(
                server_id,
                request_id=request_id,
            )


class FullyAsyncLLMServerClient(LLMServerClient):
    """FullyLLMServerClient supports resume generation on partial rollout, making rollout interruption
    invisible to the AgentLoop.
    """

    def __init__(
        self,
        config: DictConfig,
        load_balancer_handle: ray.actor.ActorHandle = None,
        only_hybrid: bool = False,
        **kwargs,
    ):
        """Initialize the FullyAsyncLLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer).
            only_hybrid (bool): When ``True``, hybrid replicas are the *only* rollout
                resource.  If the load balancer is temporarily empty (e.g. during
                weight synchronisation) :meth:`_acquire_server` will keep retrying
                every 1 second instead of raising immediately.
        """
        super().__init__(config=config, load_balancer_handle=load_balancer_handle, **kwargs)
        self._only_hybrid = only_hybrid

    async def _acquire_server(self, request_id: str, **extra) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        # When only_hybrid is True, hybrid replicas are the sole rollout resource and
        # the LB may be temporarily empty during weight sync / scaling transitions.
        # In that case keep retrying every 1 s until a server becomes available.
        # Otherwise raise immediately so callers see the error right away.
        while True:
            try:
                return await super()._acquire_server(request_id, **extra)
            except RuntimeError as e:
                if "No available servers in load balancer" in str(e) and self._only_hybrid:
                    await asyncio.sleep(1)
                else:
                    raise

    def _configured_response_length(self) -> Optional[int]:
        """Per-response token budget from the rollout config, or ``None`` when unavailable.

        Tests and lightweight callers may pass a config stub without the rollout section; in that
        case the resume loop keeps its previous behaviour of deferring to the server default.
        """
        rollout_config = getattr(getattr(self.config, "actor_rollout_ref", None), "rollout", None)
        response_length = getattr(rollout_config, "response_length", None)
        if isinstance(response_length, int) and response_length > 0:
            return response_length
        return None

    @rollout_trace_op
    async def generate(
        self,
        request_id,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Generate tokens from prompt ids.

        Args:
            request_id (str): request id for sticky session.
            prompt_ids (List[int]): List of prompt token ids.
            sampling_params (Dict[str, Any]): Sampling parameters for the chat completion.
            image_data (Optional[List[Any]]): Image data for the chat completion.
            video_data (Optional[List[Any]]): Video data for the chat completion.
            audio_data (Optional[List[Any]]): Audio data for the chat completion.
            mm_processor_kwargs (Optional[Dict[str, Any]]): Multimodal processor kwargs.

        Returns:
            TokenOutput: token output
        """
        prompt_ids = normalize_token_ids(prompt_ids)

        limit_key = None
        if "max_tokens" in sampling_params:
            limit_key = "max_tokens"
        elif "max_new_tokens" in sampling_params:
            limit_key = "max_new_tokens"
        original_max_tokens = sampling_params.get(limit_key) if limit_key else None

        # The budget below is rewritten on every attempt, and the caller reuses its dict across
        # turns, so never mutate the caller's copy.
        sampling_params = dict(sampling_params)

        if original_max_tokens is None:
            # Without an explicit limit each attempt falls back to the server-side default, which is
            # derived from len(prompt_ids) and is only correct on the first attempt: a resume passes
            # prompt + tokens generated so far, so the default charges generated tokens against the
            # *prompt* budget and re-permits close to a full response_length every time. Pin the
            # cumulative budget here instead, which also makes the bookkeeping in step 3 effective.
            response_length = self._configured_response_length()
            if response_length is not None:
                limit_key = "max_tokens"
                original_max_tokens = response_length
                sampling_params[limit_key] = response_length

        final_output = TokenOutput(
            token_ids=[],
            log_probs=[],
            num_preempted=0,
        )
        min_global_steps, max_global_steps = None, None
        salt_global_steps, last_salt_global_steps = None, None
        saw_salted_tokens = False
        saw_unsalted_tokens = False
        last_attempt_salted = False
        # Prefix-cache hits are reported per prefill. The base client returns the
        # server's TokenOutput directly (so sync mode surfaces num_cached_tokens),
        # but here we rebuild a fresh TokenOutput across resume iterations, so we
        # must carry it forward explicitly or the consumer sees 0. Take the first
        # (initial-prompt) prefill's hit count, matching single-prefill semantics.
        num_cached_tokens = None

        while True:
            # 1. generate tokens
            output = await super().generate(
                request_id=request_id,
                prompt_ids=prompt_ids + final_output.token_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )

            # 2. merge output into final_output
            final_output.token_ids.extend(output.token_ids)
            if output.log_probs is not None:
                final_output.log_probs.extend(output.log_probs)
            # On partial rollout resume the model version may differ, so keep
            # existing routing and only append routing for newly generated tokens.
            if output.routed_experts is not None and len(output.token_ids) > 0:
                if final_output.routed_experts is None:
                    final_output.routed_experts = output.routed_experts
                else:
                    final_output.routed_experts = np.concatenate(
                        [final_output.routed_experts, output.routed_experts[-len(output.token_ids) :]]
                    )
            if output.num_preempted is not None:
                final_output.num_preempted += output.num_preempted
            # sampler top-k heads for score centering, one row per newly generated token
            for key in ("response_topk_ids", "response_topk_log_probs"):
                if key in output.extra_fields:
                    previous = final_output.extra_fields.get(key)
                    final_output.extra_fields[key] = (
                        output.extra_fields[key]
                        if previous is None
                        else np.concatenate([previous, output.extra_fields[key]])
                    )
            if "response_topk_ids" in output.extra_fields:
                current = output.extra_fields.get("response_support_complete")
                if current is None:
                    current = np.zeros(len(output.extra_fields["response_topk_ids"]), dtype=np.bool_)
                previous = final_output.extra_fields.get("response_support_complete")
                if previous is None:
                    previous = np.zeros(len(final_output.token_ids) - len(output.token_ids), dtype=np.bool_)
                final_output.extra_fields["response_support_complete"] = np.concatenate([previous, current])
            final_output.stop_reason = output.stop_reason

            # Each resume is a new backend request. Only aggregate reported
            # counters: some backends omit statistics for aborted segments.
            for key in ("spec_num_draft_tokens", "spec_num_accepted_tokens", "spec_num_verify_steps"):
                value = output.extra_fields.get(key)
                if value is not None:
                    final_output.extra_fields[key] = final_output.extra_fields.get(key, 0) + int(value)

            # carry the initial prefill's prefix-cache hit count forward
            if num_cached_tokens is None:
                num_cached_tokens = output.extra_fields.get("num_cached_tokens")

            # update model weights version (only when this attempt generated tokens,
            # and keep min/max monotonic across retries that may hit an older replica)
            global_steps = output.extra_fields.get("global_steps", None)
            if global_steps is not None and len(output.token_ids) > 0:
                # The version the server admitted this attempt on: a keep-mode weight sync can land
                # mid-request, so ``global_steps`` is the version the attempt *finished* on.
                start = output.extra_fields.get("min_global_steps")
                if start is None:  # a server that does not report it, or reports None
                    start = global_steps
                min_global_steps = start if min_global_steps is None else min(min_global_steps, start)
                max_global_steps = global_steps if max_global_steps is None else max(max_global_steps, global_steps)

            has_salt = "salt_global_steps" in output.extra_fields
            attempt_salt = output.extra_fields.get("salt_global_steps", None)
            last_attempt_salted = has_salt
            last_salt_global_steps = attempt_salt if has_salt else None
            if len(output.token_ids) > 0:
                if has_salt:
                    saw_salted_tokens = True
                    if attempt_salt is not None:
                        salt_global_steps = (
                            attempt_salt if salt_global_steps is None else min(salt_global_steps, attempt_salt)
                        )
                else:
                    saw_unsalted_tokens = True

            # 3. update max_new_tokens
            if original_max_tokens is not None:
                sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
                if len(final_output.token_ids) >= original_max_tokens:
                    final_output.stop_reason = "length"
                    break

            # 4. check stop reason
            # Partial rollout is always enabled in V1 async training; retain the prefix and retry.
            if output.stop_reason not in ("aborted", "abort"):
                break

            await asyncio.sleep(1)

        final_output.extra_fields["global_steps"] = global_steps
        if min_global_steps is None and global_steps is not None:
            min_global_steps = global_steps
        if max_global_steps is None and global_steps is not None:
            max_global_steps = global_steps
        final_output.extra_fields["min_global_steps"] = min_global_steps
        final_output.extra_fields["max_global_steps"] = max_global_steps
        final_output.extra_fields["num_cached_tokens"] = num_cached_tokens
        if saw_salted_tokens:
            final_output.extra_fields["salt_global_steps"] = salt_global_steps
        elif not saw_unsalted_tokens and last_attempt_salted:
            final_output.extra_fields["salt_global_steps"] = last_salt_global_steps
        return final_output


class LLMServerManager:
    """Rollout control plane of one training job, run as a zero-CPU Ray actor.

    The actor owns all rollout replicas of the job, grouped into pools, and routes
    requests to them through one load balancer:

    - ``hybrid``: the inference engine runs inside the training workers
      (:meth:`init_hybrid_pool`).
    - ``standalone``: the replicas have workers and GPUs of their own
      (:meth:`init_standalone_pool`).

    A pool receives requests as soon as it is created; :meth:`enable_pool` and
    :meth:`disable_pool` move it in and out of routing afterwards. Callers keep
    the actor handle only. Replicas stay inside the actor, and everything that
    has to reach them (weight synchronization, sleeping and waking engines) goes
    through the actor, so it always acts on the current replicas.

    The actor is launched without a name and is not recreated when it dies. It
    owns every replica, so they die with it, and each pool operation (sleeping,
    waking, aborting and resuming included) has to go through it. A job whose
    manager died has to be restarted.

    Create it with :meth:`create` and call methods via ``handle.method.remote()``.
    The class itself is plain Python, so unit tests can instantiate it directly
    (``__new__``).

    Args:
        config: Config of the trainer entrypoint. It launches the hybrid pool
            and, unless given another config, the standalone pool.
        load_balancer_cls: Optional subclass of the default router strategy's
            load balancer. When given, it takes precedence over
            ``rollout.router_config_path``. Pass a subclass that overrides
            :meth:`acquire_server` to take full control of routing.
        router_config: The router plugin config, already loaded from
            ``rollout.router_config_path`` by the caller. ``None`` selects the
            default strategy.
    """

    STANDALONE_POOL = "standalone"
    HYBRID_POOL = "hybrid"

    def __init__(
        self,
        config: DictConfig,
        load_balancer_cls: type | None = None,
        router_config: dict | None = None,
    ):
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self._load_balancer_cls = load_balancer_cls
        self._router_config = router_config
        self._pools: dict[str, RolloutPool] = {}
        self._pool_lock = asyncio.Lock()
        # Reservations are changed only by single statements between awaits: a creation that fails
        # ends its own without the pool lock, which another creation may be holding.
        self._reserved_ranks: dict[str, range] = {}
        self._next_replica_rank = 0
        # Metrics registration rewrites the Prometheus config on every node, and two
        # registrations at once would lose the targets of one of them: they take turns
        # on this lock, which orders the registrations made through this actor. It is
        # not the pool lock, so a pool that finishes while another one is registered
        # is recorded, enabled and disabled right away.
        self._metrics_lock = asyncio.Lock()
        self._ensure_service_state()

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(
                self.rollout_config.name,
                disaggregation_enabled=self.rollout_config.disaggregation.enabled,
            )

        if self.rollout_config.trace.enable_otel and self.rollout_config.name != "vllm":
            logger.warning(
                "rollout.trace.enable_otel is only supported by the vLLM rollout engine; "
                "engine request traces stay disabled for rollout.name=%s",
                self.rollout_config.name,
            )

    @classmethod
    def _launch_manager_actor(cls, args: tuple, kwargs: dict) -> "ray.actor.ActorHandle":
        """Launch the manager actor (see :func:`_as_actor`)."""
        return _as_actor(cls).remote(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, config: DictConfig, **constructor_kwargs):
        """Create the LLMServerManager actor with an empty load balancer.

        No replica is launched here: add the pools with :meth:`init_hybrid_pool`
        and :meth:`init_standalone_pool`.

        The router config file is read in the calling process, so that a
        relative ``rollout.router_config_path`` resolves against the caller's
        working directory. It is not read when ``load_balancer_cls`` is passed:
        the injected balancer takes precedence over the file.

        Args:
            config: Config for the trainer entrypoint.
            **constructor_kwargs: Forwarded to the actor's constructor, e.g.
                ``load_balancer_cls``. Arguments that are left out keep the
                defaults of the constructor, including those of a subclass.
                ``router_config`` is added when ``rollout.router_config_path``
                names a file, so the constructor of a subclass has to accept
                that keyword too.

        Returns:
            The actor handle.
        """
        rollout_config = getattr(getattr(config, "actor_rollout_ref", None), "rollout", None)
        _setup_rollout_kv_cache_pool(rollout_config)
        if constructor_kwargs.get("load_balancer_cls") is None:
            router_config = load_router_config(getattr(config.actor_rollout_ref.rollout, "router_config_path", None))
            if router_config is not None:
                constructor_kwargs["router_config"] = router_config
        handle = cls._launch_manager_actor((config,), constructor_kwargs)
        try:
            await handle._init_global_load_balancer.remote()
        except BaseException:
            # The caller never receives the handle, so nothing else could clean the actor up.
            ray.kill(handle)
            raise
        return handle

    @classmethod
    def build_client(
        cls,
        manager_handle: "ray.actor.ActorHandle",
        config: DictConfig,
        client_cls: type[LLMServerClient] | None = None,
        **kwargs,
    ) -> LLMServerClient:
        """Build an :class:`LLMServerClient` that routes through a manager actor.

        The client holds the strong actor handle it is given, which keeps the
        actor alive for as long as the client is used.

        Args:
            manager_handle: Handle returned by :meth:`create`.
            config: Whole config for the main entrypoint.
            client_cls: The client class to instantiate. Defaults to
                :class:`LLMServerClient`. Pass a subclass to customize
                request-id handling (e.g. a deterministic client that forwards
                the caller's ``request_id` straight to vLLM), or
                :class:`FullyAsyncLLMServerClient` for abort-resume support.
            **kwargs: Forwarded to the client constructor.
        """
        client_cls = client_cls or LLMServerClient
        return client_cls(config=config, load_balancer_handle=manager_handle, **kwargs)

    async def _init_global_load_balancer(self) -> None:
        """Host the load balancer as a plain object inside this actor."""
        from verl.workers.rollout.router import create_embedded_load_balancer

        self.global_load_balancer = create_embedded_load_balancer(
            servers={},
            router_config=self._router_config,
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
            load_balancer_cls=self._load_balancer_cls,
        )
        self._release_takes_request_id = "request_id" in self.global_load_balancer.require_release_fields()
        self._ensure_service_state()

    # ── pools: replica lifecycle ────────────────────────────────────────────

    @staticmethod
    def replica_world_size(rollout_config) -> int:
        """Number of workers one replica needs under ``rollout_config``.

        Trainers use it to lay out the ranks of the pools they request: the
        replica count of a worker group is its worker count divided by this.
        """
        world_size = (
            rollout_config.tensor_model_parallel_size
            * rollout_config.data_parallel_size
            * rollout_config.pipeline_model_parallel_size
        )
        disagg = getattr(rollout_config, "disaggregation", None)
        if disagg is not None and getattr(disagg, "enabled", False):
            prefill_tp = rollout_config.tensor_model_parallel_size
            # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
            decode_tp = (
                disagg.decode_tensor_model_parallel_size
                if disagg.decode_tensor_model_parallel_size is not None
                else prefill_tp
            )
            world_size = (
                (prefill_tp * disagg.prefill_replicas + decode_tp * disagg.decode_replicas)
                * rollout_config.data_parallel_size
                * rollout_config.pipeline_model_parallel_size
            )
        return world_size

    def _pool(self, name: str) -> RolloutPool:
        try:
            return self._pools[name]
        except KeyError:
            raise ValueError(f"Unknown rollout pool {name!r}. Created pools: {sorted(self._pools)}.") from None

    def _taken_ranks(self) -> set[int]:
        """Replica ranks that pools use: the recorded pools and the ones being created."""
        ranks = {replica.replica_rank for pool in self._pools.values() for replica in pool.replicas}
        ranks.update(*self._reserved_ranks.values())
        return ranks

    def _check_pool_absent(self, name: str) -> None:
        """Reject the creation of a pool that is recorded or already being created."""
        if name in self._pools:
            raise ValueError(f"The {name} pool already exists.")
        if name in self._reserved_ranks:
            raise ValueError(f"The {name} pool is already being created.")

    def _commit_pool(self, name: str, replicas: list[RolloutReplica], rollout_config) -> None:
        """Record a pool whose replicas have launched; its ranks extend the ones in use.

        The pool lock is held. The reservation itself ends in the creation's
        ``finally``, whether the pool was recorded or not.
        """
        self._register_pool(name, replicas, rollout_config)
        self._next_replica_rank = max(self._next_replica_rank, self._reserved_ranks[name].stop)

    @staticmethod
    def _check_metrics_config(rollout_config) -> None:
        """Reject a pool that asks for server metrics while statistics are disabled.

        Args:
            rollout_config: The rollout section the pool is launched with. Each
                pool is checked against its own settings, not the actor's.
        """
        needs_metrics = rollout_config.prometheus.enable or RLInsightLogger.enabled()
        if rollout_config.disable_log_stats and needs_metrics:
            raise ValueError("Metrics monitoring requires disable_log_stats=False, but it is currently True.")

    def _register_pool(self, name: str, replicas: list[RolloutReplica], rollout_config) -> RolloutPool:
        """Record a launched pool and route requests to its servers.

        The pool is recorded only once the load balancer has taken its servers.
        When it rejects them, nothing stays behind: the servers the attempt had
        already routed are taken back out, and the caller destroys the replicas.

        Args:
            name: Name of the pool.
            replicas: The replicas that were launched.
            rollout_config: The rollout section they were launched with. It is
                kept with the pool for :meth:`_register_pool_metrics`.
        """
        request_endpoints = [endpoint for replica in replicas for endpoint in replica.get_request_server_endpoints()]
        pool = RolloutPool(
            name=name,
            replicas=replicas,
            rollout_config=rollout_config,
            server_addresses=[address for address, _ in request_endpoints],
            server_handles=[handle for _, handle in request_endpoints],
        )
        preflight_handles: dict[str, Any] = {}
        preflight_descriptors: list[EndpointDescriptor] = []
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is not None:
            ensure_fn()
            seen_req: set[str] = set()
            for addr in pool.server_addresses:
                if addr in seen_req:
                    raise ValueError(f"Duplicate request server_id {addr!r} in pool {name!r}")
                seen_req.add(addr)
            own_existing_ids: set[str] = set()
            if name in self._pools:
                own_existing_ids.update(self._pools[name].server_addresses)
            if name in self._pool_descriptors:
                own_existing_ids.update(desc.server_id for desc in self._pool_descriptors[name])
            existing_ids: set[str] = set()
            for existing_name, existing_pool in self._pools.items():
                if existing_name != name:
                    existing_ids.update(existing_pool.server_addresses)
            for existing_name, descriptors in self._pool_descriptors.items():
                if existing_name != name:
                    existing_ids.update(desc.server_id for desc in descriptors)
            get_all = getattr(self.global_load_balancer, "get_all_servers", None)
            if callable(get_all):
                existing_ids.update(get_all())
            existing_ids.update(self._endpoint_handles.keys())
            existing_ids -= own_existing_ids
            req_collisions = sorted(seen_req & existing_ids)
            if req_collisions:
                raise ValueError(f"Pool {name!r} duplicates existing server_id(s): {req_collisions}")
            seen_desc: set[str] = set()
            batch_owners: dict[str, int] = {}
            for replica_idx, replica in enumerate(replicas):
                r_req_ids = {addr for addr, _ in replica.get_request_server_endpoints()}
                r_descs = self._collect_replica_descriptors(replica, pool_name=name)
                r_desc_ids = {desc.server_id for desc in r_descs}
                owned_by_replica = r_req_ids | r_desc_ids
                r_handles = self._collect_replica_endpoint_handles(replica)
                foreign_handle_keys = sorted(set(r_handles) - owned_by_replica)
                if foreign_handle_keys:
                    raise ValueError(
                        f"Pool {name!r} returned foreign handle key(s) not matching its descriptors: "
                        f"{foreign_handle_keys}"
                    )
                for sid in sorted(owned_by_replica | set(r_handles)):
                    prev_owner = batch_owners.get(sid)
                    if prev_owner is not None and prev_owner != replica_idx:
                        raise ValueError(
                            f"Pool {name!r} has conflicting ownership for server_id {sid!r} "
                            f"across replicas {prev_owner} and {replica_idx}"
                        )
                    batch_owners[sid] = replica_idx
                for desc in r_descs:
                    if desc.server_id in seen_desc:
                        raise ValueError(f"Duplicate descriptor server_id {desc.server_id!r} in pool {name!r}")
                    seen_desc.add(desc.server_id)
                preflight_handles.update(r_handles)
                preflight_descriptors.extend(r_descs)
            desc_collisions = sorted(seen_desc & existing_ids)
            if desc_collisions:
                raise ValueError(f"Pool {name!r} duplicates existing descriptor server_id(s): {desc_collisions}")
            handle_collisions = sorted(set(preflight_handles) & existing_ids)
            if handle_collisions:
                raise ValueError(f"Pool {name!r} duplicates existing handle key(s): {handle_collisions}")
        try:
            self.global_load_balancer.add_servers(dict(zip(pool.server_addresses, pool.server_handles, strict=True)))
            if ensure_fn is not None:
                self._bump_legacy_generation(pool.server_addresses)
            record_fn = getattr(self, "_record_pool_descriptors", None)
            if record_fn is not None:
                record_fn(
                    name,
                    replicas,
                    precollected_handles=preflight_handles if ensure_fn is not None else None,
                    precollected_descriptors=preflight_descriptors if ensure_fn is not None else None,
                )
        except BaseException:
            # The balancer, typically a plugin, may have routed part of the servers before
            # raising. The balancer's error is the one the caller sees.
            try:
                self.global_load_balancer.remove_servers(pool.server_addresses)
                if ensure_fn is not None:
                    self._bump_legacy_generation(pool.server_addresses, allowed_ids=self._known_server_ids())
                    self._prune_legacy_generations()
            except Exception as unwind_error:
                logger.warning(
                    "Failed to take the servers of pool %r back out of the load balancer: %s", name, unwind_error
                )
            raise
        self._pools[name] = pool
        print(f"LLMServerManager: {name} pool servers: {pool.server_addresses}")
        return pool

    async def _register_pool_metrics(self, pool: RolloutPool) -> None:
        """Point Prometheus and RL-Insight at the servers of a pool that was just recorded.

        A pool is registered once, when its creation ends, with the settings it
        was launched with: a pool given a config of its own reports under its
        own name and only when its own statistics are enabled. Scrape targets
        may include engines that are not generation entries (PD decode). The
        Prometheus update adds the addresses of this pool to the targets that
        are already configured; RL-Insight has no async API, so its
        synchronous call runs in a thread.

        The pool lock is not held: the update writes the config file on every
        node and reloads Prometheus there, which must not keep another pool
        from being recorded or from being enabled and disabled.

        Prometheus and RL-Insight log their own errors and nothing retries a
        failed update, so a pool is missing from the targets of a node whose
        write failed. An error raised while a replica names its metrics
        endpoints reaches the caller and leaves the pool in place: the callers
        create pools while the job starts, and the job fails on the error.
        """
        async with self._metrics_lock:
            rollout_config = pool.rollout_config
            if rollout_config.disable_log_stats:
                return
            metrics_addresses = []
            metrics_labels = []
            for replica in pool.replicas:
                for address, endpoint_labels in replica.get_metrics_server_endpoints():
                    metrics_addresses.append(address)
                    metrics_labels.append(endpoint_labels)

            if rollout_config.prometheus.enable:
                await update_prometheus_config_async(rollout_config.prometheus, metrics_addresses, rollout_config.name)
            if RLInsightLogger.enabled():
                await asyncio.to_thread(
                    RLInsightLogger.register_rollout_metrics,
                    metrics_addresses,
                    rollout_config.name,
                    labels=metrics_labels,
                )

    @staticmethod
    def _kill_launched_actors(replicas: list[RolloutReplica], *, include_workers: bool) -> None:
        """Kill the inference actors that a failed pool creation already launched.

        Only the servers are killed, plus the workers when ``include_workers`` is
        set. The workers of hybrid replicas are training workers and always stay.
        """
        for replica in replicas:
            actors = list(getattr(replica, "servers", None) or [])
            if include_workers:
                actors.extend(getattr(replica, "workers", None) or [])
            for actor in actors:
                ray.kill(actor)

    @staticmethod
    async def _launch_all(coroutines: list) -> None:
        """Wait for every launch to finish; raise the first failure after they all ended.

        A failed launch must not leave its siblings running: they could still create
        actors after the caller cleaned up. All of them are awaited before the caller
        is told about the failure.
        """
        results = await asyncio.gather(*coroutines, return_exceptions=True)
        failure = next((result for result in results if isinstance(result, BaseException)), None)
        if failure is not None:
            raise failure

    @staticmethod
    def _check_standalone_topology(pool_rollout_config, manager_rollout_config) -> None:
        """Reject a pool config that would launch another kind of replica than the manager's.

        The replica class is chosen once, from the manager's own rollout config,
        while a pool config sizes the replicas. Letting the two disagree sizes a
        replica for one kind of engine and instantiates another.
        """

        def engine_of(rollout_config) -> tuple:
            disaggregation = getattr(rollout_config, "disaggregation", None)
            return rollout_config.name, getattr(disaggregation, "enabled", False)

        pool_engine = engine_of(pool_rollout_config)
        manager_engine = engine_of(manager_rollout_config)
        if pool_engine != manager_engine:
            raise ValueError(
                "The standalone pool config must launch the same kind of replica as its manager: it has "
                f"rollout.name={pool_engine[0]!r}, disaggregation.enabled={pool_engine[1]!r}, but the manager "
                f"launches rollout.name={manager_engine[0]!r}, disaggregation.enabled={manager_engine[1]!r}. "
                "Other rollout settings, such as gpu_memory_utilization, may differ."
            )

    async def init_hybrid_pool(
        self,
        worker_handles: list["ray.actor.ActorHandle"],
        rollout_resource_pool: RayResourcePool = None,
    ) -> int:
        """Create the hybrid pool on training workers and route requests to it.

        Each replica receives its own slice of ``worker_handles`` and starts the
        inference engine inside those workers.

        A training worker finds its engine through a name derived from its own
        rank, so hybrid replica ranks are fixed to ``0 .. N-1``. Create this pool
        before the standalone pool, or leave the leading ranks free for it (see
        the ``start_rank`` argument of :meth:`init_standalone_pool`).

        This pool and the standalone pool can be created at the same time: a
        pool takes its name and ranks when its creation starts, and keeps them
        until it is recorded or the creation fails. Give the standalone pool a
        ``start_rank`` above the hybrid replica count: without it, the
        standalone pool takes the leading ranks whenever it validates first,
        and the hybrid pool is rejected.

        Args:
            worker_handles: The training workers, in rank order. Their count must
                be a multiple of the replica world size.
            rollout_resource_pool: Resource pool of the training workers. Only
                needed by TensorRT-LLM.

        Returns:
            The number of replicas created.

        Raises:
            ValueError: The pool already exists or is being created, the worker
                count does not fit whole replicas, or another pool already uses
                a rank the hybrid pool needs.
            Exception: Whatever the load balancer raises when it rejects the
                servers of the pool. The engines launched for it are destroyed.
        """
        async with self._pool_lock:
            rollout_config = self.rollout_config
            _apply_kv_cache_pool_address(rollout_config, self.rollout_config)
            self._check_pool_absent(self.HYBRID_POOL)
            self._check_metrics_config(rollout_config)
            replica_world_size = self.replica_world_size(rollout_config)
            if not worker_handles:
                raise ValueError("The hybrid pool needs at least one training worker.")
            if len(worker_handles) % replica_world_size != 0:
                raise ValueError(
                    f"Got {len(worker_handles)} training workers, which is not a multiple of the "
                    f"replica world size {replica_world_size}."
                )
            num_replicas = len(worker_handles) // replica_world_size
            taken_ranks = self._taken_ranks() & set(range(num_replicas))
            if taken_ranks:
                raise ValueError(
                    f"Ranks 0..{num_replicas - 1} are reserved for the hybrid pool, because each "
                    "training worker finds its engine by a name derived from its own rank, but "
                    f"another pool already uses {sorted(taken_ranks)}. "
                    "Create the hybrid pool first, or give the standalone pool a start_rank "
                    "above the hybrid replica count."
                )
            replicas = [
                self.rollout_replica_class(
                    replica_rank=index,
                    config=rollout_config,
                    model_config=self.model_config,
                    gpus_per_node=rollout_config.n_gpus_per_node,
                )
                for index in range(num_replicas)
            ]

            def replica_workers(index: int) -> list["ray.actor.ActorHandle"]:
                return worker_handles[index * replica_world_size : (index + 1) * replica_world_size]

            if rollout_config.name == "trtllm":
                # TODO: unify trtllm to init_hybrid
                launches = [
                    replica.init_hybrid_colocated(
                        replica_workers(index), rollout_resource_pool, bundle_offset=index * replica_world_size
                    )
                    for index, replica in enumerate(replicas)
                ]
            else:
                launches = [replica.init_hybrid(replica_workers(index)) for index, replica in enumerate(replicas)]

            self._reserved_ranks[self.HYBRID_POOL] = range(num_replicas)

        try:
            await self._launch_all(launches)
            async with self._pool_lock:
                self._commit_pool(self.HYBRID_POOL, replicas, rollout_config)
        except BaseException:
            self._kill_launched_actors(replicas, include_workers=False)
            raise
        finally:
            self._reserved_ranks.pop(self.HYBRID_POOL, None)
        await self._register_pool_metrics(self._pools[self.HYBRID_POOL])
        return num_replicas

    async def init_standalone_pool(self, config: DictConfig = None, start_rank: int | None = None) -> int:
        """Create the standalone pool: replicas with workers and GPUs of their own.

        The replicas are created and routed to right away. If the hybrid pool was
        created first, this pool's ranks continue after it. A pool takes its
        ranks when its creation starts, so a hybrid pool that is still being
        created counts as created.

        Args:
            config: Config used to launch the replicas. Defaults to this actor's
                own config. Pass a copy to give the pool settings of its own
                (e.g. a different ``gpu_memory_utilization``).
            start_rank: First replica rank of the pool. Defaults to the next
                free rank. Ranks name the server and worker actors and must be
                unique across pools. When this pool is created before the hybrid
                pool, set ``start_rank`` to the number of hybrid replicas that
                will follow, so their fixed ranks (starting at 0) stay free.
                That number is the training worker count divided by
                :meth:`replica_world_size`.

        Returns:
            The number of replicas created.

        Raises:
            ValueError: The pool already exists or is being created,
                ``start_rank`` overlaps a rank already taken, ``config`` changes
                the rollout backend or the PD setting (the manager launches one
                kind of replica), or the pool's config asks for metrics while
                its statistics are off.
            Exception: Whatever the load balancer raises when it rejects the
                servers of the pool. The replicas launched for it are destroyed
                and their placement groups released.
        """
        async with self._pool_lock:
            self._check_pool_absent(self.STANDALONE_POOL)
            rollout_config = self.rollout_config if config is None else config.actor_rollout_ref.rollout
            _apply_kv_cache_pool_address(rollout_config, self.rollout_config)
            model_config = self.model_config if config is None else config.actor_rollout_ref.model
            self._check_metrics_config(rollout_config)
            self._check_standalone_topology(rollout_config, self.rollout_config)
            assert rollout_config.nnodes > 0, "nnodes must be > 0 in standalone mode"
            replica_world_size = self.replica_world_size(rollout_config)
            num_replicas = (rollout_config.n_gpus_per_node * rollout_config.nnodes) // replica_world_size
            if start_rank is None:
                first_rank = max([self._next_replica_rank, *(ranks.stop for ranks in self._reserved_ranks.values())])
            else:
                first_rank = start_rank
            if first_rank < self._next_replica_rank:
                raise ValueError(
                    f"start_rank={start_rank} overlaps ranks already in use. "
                    f"The first free replica rank is {self._next_replica_rank}."
                )
            taken_ranks = self._taken_ranks() & set(range(first_rank, first_rank + num_replicas))
            if taken_ranks:
                raise ValueError(
                    f"start_rank={start_rank} overlaps ranks taken by another pool: {sorted(taken_ranks)}."
                )
            replicas = [
                self.rollout_replica_class(
                    replica_rank=rank,
                    config=rollout_config,
                    model_config=model_config,
                    gpus_per_node=rollout_config.n_gpus_per_node,
                )
                for rank in range(first_rank, first_rank + num_replicas)
            ]
            self._reserved_ranks[self.STANDALONE_POOL] = range(first_rank, first_rank + num_replicas)

        try:
            for replica in replicas:
                await replica.prepare_standalone()
            await self._launch_all([replica.launch_servers() for replica in replicas])
            async with self._pool_lock:
                self._commit_pool(self.STANDALONE_POOL, replicas, rollout_config)
        except BaseException:
            self._kill_launched_actors(replicas, include_workers=True)
            for replica in replicas:
                replica.release_standalone_resources()
            raise
        finally:
            self._reserved_ranks.pop(self.STANDALONE_POOL, None)
        await self._register_pool_metrics(self._pools[self.STANDALONE_POOL])
        return num_replicas

    # ── pools: routing and engine state ─────────────────────────────────────

    async def enable_pool(self, name: str, clear_sticky_cache: bool = False) -> None:
        """Route requests to a pool again after :meth:`disable_pool`.

        Calling it for a pool that is already routed to only adds the servers
        that are missing, so the in-flight count of the others is left as it is.
        The pool's engines are not touched: callers wake them where their own
        ordering requires it. A pool whose creation has not finished is unknown
        here: wait for :meth:`init_hybrid_pool` or :meth:`init_standalone_pool`
        to return first.

        Args:
            name: The pool to enable.
            clear_sticky_cache: Forget which server each request used, so that
                the next turn of a multi-turn request can move to a replica of
                the newly enabled pool.
        """
        async with self._pool_lock:
            pool = self._pool(name)
            ensure_fn = getattr(self, "_ensure_service_state", None)
            if ensure_fn is not None:
                ensure_fn()
                self._reconcile_unresolved_removals()
            routed = set(self.global_load_balancer.get_all_servers())
            decode_ids = self._decode_server_ids() if ensure_fn is not None else set()
            missing = {
                address: handle
                for address, handle in zip(pool.server_addresses, pool.server_handles, strict=True)
                if address not in routed and address not in decode_ids
            }
            if missing:
                self.global_load_balancer.add_servers(missing)
                if ensure_fn is not None:
                    self._bump_legacy_generation(missing)
            if ensure_fn is not None:
                request_handles = dict(zip(pool.server_addresses, pool.server_handles, strict=True))
                pool_descriptors = self._pool_descriptors.get(name, ())
                desc_roles = {desc.server_id: desc.role for desc in pool_descriptors}
                all_pool_ids = list(dict.fromkeys([*pool.server_addresses, *desc_roles]))
                for sid in all_pool_ids:
                    if sid not in self._unattested_endpoints:
                        if desc_roles.get(sid) is ServerRole.DECODE:
                            if sid in self._attested_endpoint_handles:
                                self._endpoint_handles[sid] = self._attested_endpoint_handles[sid]
                        elif sid in request_handles:
                            self._endpoint_handles[sid] = request_handles[sid]
                        elif sid in self._attested_endpoint_handles:
                            self._endpoint_handles[sid] = self._attested_endpoint_handles[sid]
                    self._quarantined_dynamic_endpoints.discard(sid)
                    self._removed_endpoints.discard(sid)
                self._sync_excluded_servers()
            if clear_sticky_cache:
                self.global_load_balancer.clear_sticky_cache()
            set_enabled = getattr(self, "_set_pool_enabled_state", None)
            if set_enabled is not None:
                set_enabled(name, True)

    async def disable_pool(self, name: str) -> None:
        """Stop routing to a pool and release the memory its engines hold.

        The three steps run in this order: the pool's servers leave the load
        balancer, its in-flight requests are aborted and late arrivals are
        rejected instead of parked, and its engines go to sleep. A pool whose
        creation has not finished is unknown here: wait for it to be recorded.
        The pool lock is held for all three steps, so that the pool is not
        enabled again while its engines are being put to sleep.
        """
        async with self._pool_lock:
            pool = self._pool(name)
            ensure_fn = getattr(self, "_ensure_service_state", None)
            if ensure_fn is not None:
                ensure_fn()
                self._remove_balancer_servers_with_reconciliation(
                    pool.server_addresses,
                    mark_removed_if_pool=False,
                    disable_pool_name=name,
                )
                self._record_orphan_retire_generations(pool.server_addresses)
                self._bump_legacy_generation(pool.server_addresses)
            else:
                self.global_load_balancer.remove_servers(pool.server_addresses)
            sync_error: Exception | asyncio.CancelledError | None = None
            set_enabled = getattr(self, "_set_pool_enabled_state", None)
            if set_enabled is not None:
                try:
                    set_enabled(name, False)
                except (Exception, asyncio.CancelledError) as exc:
                    sync_error = exc
            try:
                await asyncio.gather(*[replica.abort_all_requests(reject_request=True) for replica in pool.replicas])
                await finish_replicas_after_drain(pool.replicas, "sleep_engines")
            except BaseException:
                if sync_error is not None:
                    logger.warning(
                        "Snapshot sync also failed while disabling pool %r: %s",
                        name,
                        sync_error,
                    )
                raise
            if sync_error is not None:
                raise sync_error

    async def _call_pool(self, name: str, method: str, **kwargs) -> None:
        """Run an async replica method on every replica of a pool."""
        await asyncio.gather(*[getattr(replica, method)(**kwargs) for replica in self._pool(name).replicas])

    async def sleep_pool(self, name: str) -> None:
        """Sleep the engines of a pool: free weight and KV cache device memory."""
        await finish_replicas_after_drain(self._pool(name).replicas, "sleep_engines")

    async def wake_up_pool(self, name: str) -> None:
        """Wake the engines of a pool: recover KV cache and weights device memory."""
        await self._call_pool(name, "wake_up")

    async def abort_pool(self, name: str, reject_request: bool = False) -> None:
        """Abort the in-flight requests of a pool.

        Args:
            reject_request: Fail requests that arrive while generation is blocked
                instead of holding them until the next resume.
        """
        await self._call_pool(name, "abort_all_requests", reject_request=reject_request)

    async def resume_generation_pool(self, name: str) -> None:
        """Resume generation on the engines of a pool after :meth:`abort_pool`."""
        await self._call_pool(name, "resume_generation")

    async def release_kv_cache_pool(self, name: str) -> None:
        """Release only the KV cache memory of a pool, keeping its model weights in place."""
        await finish_replicas_after_drain(self._pool(name).replicas, "release_kv_cache_engines")

    async def resume_kv_cache_pool(self, name: str) -> None:
        """Restore the KV cache memory of a pool after a weight sync."""
        await self._call_pool(name, "resume_kv_cache")

    async def get_pool_weight_transfer_targets(self, name: str) -> RolloutPoolTargets:
        """Return the rollout-side actors a weight update of a pool has to reach.

        The trainer asks for this before every weight update, so it always
        reaches the replicas the pool holds at that moment.
        """
        return collect_rollout_pool_targets(self._pool(name).replicas)

    # ── load-balancing plane: the embedded balancer's surface, exposed as
    # this actor's RPC methods ─────────────────────────────────────────────

    async def acquire_server(self, request_id: str, **extra) -> tuple[str, "ray.actor.ActorHandle"]:
        """Sticky-session + least-inflight acquire: returns ``(server_id, handle)``."""
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is not None:
            ensure_fn()
            self._drain_pending_cleanups()
            server_id, handle = self._acquire_server_excluding_quarantined(request_id, **extra)
            legacy_gen = self._legacy_server_generation.get(server_id, 0)
            self._record_raw_acquire(server_id, request_id, legacy_gen)
            return server_id, handle
        return self.global_load_balancer.acquire_server(request_id, **extra)

    async def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes.

        Anonymous (``request_id=None``) releases prefer the oldest live
        generation to protect replacement counts. Within each
        ``(server_id, generation)``, mixed anonymous completions retain up to
        ``live + 64`` named entries (preserving the oldest live names and
        evicting newest excess entries beyond that slack). Callers requiring
        exact cross-generation mixed-order attribution or idempotent retry
        after post-debit failures must pass ``request_id`` consistently (or use
        ``acquire_decision()`` / ``release_lease()``); ``LLMServerManager``
        tracks ``request_id`` for positive ownership even when the downstream
        balancer's ``require_release_fields()`` is empty.
        """
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is None:
            # Forward request_id only when the strategy declares it: legacy
            # release_server(self, server_id) signatures must keep working.
            if self._release_takes_request_id:
                return self.global_load_balancer.release_server(server_id, request_id=request_id)
            return self.global_load_balancer.release_server(server_id)
        ensure_fn()
        self._reconcile_unresolved_removals()
        has_record, legacy_gen, matched_named = self._peek_raw_acquire(server_id, request_id)
        if not has_record and self._manager_acquisition_seen:
            return None
        balancer = self.global_load_balancer
        err: Exception | None = None
        if has_record:
            finalized, err = self._try_legacy_release_once(server_id, request_id, legacy_gen)
            if finalized:
                self._consume_raw_acquire(server_id, request_id, legacy_gen, matched_named=matched_named)
            result = None
        else:
            if self._release_takes_request_id:
                result = balancer.release_server(server_id, request_id=request_id)
            else:
                result = balancer.release_server(server_id)
        if server_id in self._quarantined_dynamic_endpoints and self._is_dynamic_server_idle(server_id):
            try:
                self._detach_quarantined_dynamic_servers([server_id])
            except Exception as detach_err:
                logger.warning("Best-effort quarantine detach failed for server_id=%r: %s", server_id, detach_err)
        self._prune_legacy_generations()
        if err is not None:
            raise err
        return result

    async def require_acquire_fields(self) -> list[str]:
        """Acquire-time ``generate()`` kwargs this router consumes."""
        return self.global_load_balancer.require_acquire_fields()

    async def require_release_fields(self) -> list[str]:
        """Release-time identity fields this manager and its router consume."""
        fields = list(self.global_load_balancer.require_release_fields())
        if "request_id" not in fields:
            fields.append("request_id")
        return fields

    async def add_servers(
        self,
        servers: dict[str, "ray.actor.ActorHandle"],
        descriptors: Mapping[str, EndpointDescriptor] | None = None,
    ) -> None:
        """Bulk-add servers to the embedded load balancer pool and handle registry.

        When replacing a pool-owned endpoint with a different actor handle,
        callers targeting typed admission must supply a matching validated
        ``EndpointDescriptor`` in ``descriptors``; unattested replacements stay
        routable on the legacy path but are published as ``PAUSED`` until
        attested.
        """
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is None:
            self.global_load_balancer.add_servers(servers)
            return
        ensure_fn()
        self._reconcile_unresolved_removals()
        pool_desc_index: dict[str, tuple[str, int, EndpointDescriptor]] = {
            desc.server_id: (pool_name, idx, desc)
            for pool_name, pool_descs in self._pool_descriptors.items()
            for idx, desc in enumerate(pool_descs)
        }
        validated_descriptors: dict[str, EndpointDescriptor] = {}
        if descriptors is not None:
            if not isinstance(descriptors, Mapping):
                raise TypeError(
                    "descriptors must be a Mapping of server_id to EndpointDescriptor, "
                    f"got {type(descriptors).__name__}"
                )
            for sid, desc in descriptors.items():
                if sid not in servers:
                    raise ValueError(f"Descriptor key {sid!r} is missing from servers")
                if type(desc) is not EndpointDescriptor:
                    raise TypeError(
                        f"Descriptor for server_id={sid!r} must be an EndpointDescriptor, got {type(desc).__name__}"
                    )
                if desc.server_id != sid:
                    raise ValueError(f"Descriptor server_id={desc.server_id!r} does not match key {sid!r}")
                if sid not in pool_desc_index:
                    raise ValueError(f"Cannot attest descriptor for non-pool endpoint server_id={sid!r}")
                owner_pool = pool_desc_index[sid][0]
                if desc.pool_name != owner_pool:
                    raise ValueError(
                        f"Descriptor pool_name={desc.pool_name!r} for server_id={sid!r} "
                        f"does not match owning pool {owner_pool!r}"
                    )
                validated_descriptors[sid] = desc
        decode_ids = {
            desc.server_id
            for descriptors_list in self._pool_descriptors.values()
            for desc in descriptors_list
            if desc.role is ServerRole.DECODE
        }
        effective_decode_ids = set(decode_ids)
        transitioning_to_decode: list[str] = []
        for sid, desc in validated_descriptors.items():
            if desc.role is ServerRole.DECODE:
                effective_decode_ids.add(sid)
                if sid not in decode_ids:
                    transitioning_to_decode.append(sid)
            else:
                effective_decode_ids.discard(sid)
        pool_ids = set(pool_desc_index)
        routed_servers = {sid: handle for sid, handle in servers.items() if sid not in effective_decode_ids}
        removed_for_transition: list[str] = []
        saved_remove_handles: dict[str, Any] = {}
        if transitioning_to_decode:
            get_all_before = getattr(self.global_load_balancer, "get_all_servers", None)
            present_before: set[str] | None = None
            if callable(get_all_before):
                try:
                    present_before = set(get_all_before())
                except Exception:
                    present_before = None
            to_remove = [
                sid for sid in dict.fromkeys(transitioning_to_decode) if present_before is None or sid in present_before
            ]
            for sid in to_remove:
                if sid in self._endpoint_handles:
                    saved_remove_handles[sid] = self._endpoint_handles[sid]
                else:
                    for pool in self._pools.values():
                        if sid in pool.server_addresses:
                            saved_remove_handles[sid] = pool.server_handles[pool.server_addresses.index(sid)]
                            break
            if to_remove:
                pre_remove_gens = {sid: self._legacy_server_generation.get(sid, 0) for sid in to_remove}
                previously_known, _ = self._remove_balancer_servers_with_reconciliation(
                    to_remove,
                    mark_removed_if_pool=True,
                )
                self._record_orphan_retire_generations(to_remove, pre_remove_gens=pre_remove_gens)
                self._bump_legacy_generation(to_remove, allowed_ids=previously_known)
                removed_for_transition = list(to_remove)
        if routed_servers:
            pre_state, pre_total = _snapshot_balancer_server_state(self.global_load_balancer, routed_servers)
            try:
                self.global_load_balancer.add_servers(routed_servers)
            except BaseException:
                post_state, post_total = _snapshot_balancer_server_state(self.global_load_balancer, routed_servers)
                total_dropped = pre_total is not None and post_total is not None and post_total < pre_total
                direct_mutated: set[str] = set()
                for sid in routed_servers:
                    pre = pre_state.get(sid)
                    post = post_state.get(sid)
                    if pre is None or post is None:
                        direct_mutated.add(sid)
                        continue
                    pre_present, pre_handle, pre_inf, pre_epoch = pre
                    post_present, post_handle, post_inf, post_epoch = post
                    if (
                        pre_present != post_present
                        or pre_epoch != post_epoch
                        or (
                            pre_handle is not _UNKNOWN_HANDLE
                            and post_handle is not _UNKNOWN_HANDLE
                            and pre_handle is not post_handle
                        )
                        or (pre_inf is not None and post_inf is not None and post_inf != pre_inf)
                    ):
                        direct_mutated.add(sid)
                mutated_set = set(direct_mutated)
                if total_dropped and not direct_mutated:
                    unknown_present = [
                        sid
                        for sid in routed_servers
                        if sid in pre_state
                        and sid in post_state
                        and pre_state[sid][0]
                        and post_state[sid][0]
                        and (pre_state[sid][2] is None or post_state[sid][2] is None)
                    ]
                    active_unknown = [sid for sid in unknown_present if not self._is_dynamic_server_idle(sid)]
                    candidates = active_unknown if active_unknown else unknown_present
                    if len(candidates) == 1:
                        mutated_set.add(candidates[0])
                uncertain_ids: list[str] = []
                for sid in routed_servers:
                    if sid in mutated_set:
                        continue
                    pre_present, pre_handle, pre_inf, _ = pre_state[sid]
                    post_present, post_handle, post_inf, _ = post_state[sid]
                    if not pre_present and not post_present:
                        continue
                    if pre_handle is _UNKNOWN_HANDLE or post_handle is _UNKNOWN_HANDLE:
                        uncertain_ids.append(sid)
                    elif routed_servers[sid] is not pre_handle:
                        # Distinct replacement was requested, yet pre_handle stayed visibly intact.
                        continue
                    elif total_dropped and (pre_inf is None or post_inf is None):
                        # Ambiguous multi-ID total drop during same-handle reinstall: block admission
                        # without bumping generation so preserved lease debits stay owned.
                        uncertain_ids.append(sid)
                mutated_ids = [sid for sid in routed_servers if sid in mutated_set]
                if mutated_ids:
                    self._bump_legacy_generation(mutated_ids)
                marked_removed = False
                mutated_dynamic_ids: list[str] = []
                for sid in mutated_ids:
                    if sid in pool_ids:
                        if sid not in self._removed_endpoints:
                            self._removed_endpoints.add(sid)
                            marked_removed = True
                        attested = self._attested_endpoint_handles.get(sid, _MISSING_HANDLE)
                        post_handle = post_state[sid][1] if sid in post_state else _UNKNOWN_HANDLE
                        if not _same_endpoint_handle(routed_servers[sid], attested) or (
                            post_handle is not _UNKNOWN_HANDLE
                            and post_handle is not _MISSING_HANDLE
                            and not _same_endpoint_handle(post_handle, attested)
                        ):
                            if sid not in self._unattested_endpoints:
                                self._unattested_endpoints.add(sid)
                                marked_removed = True
                        replica_handle = self._replica_owned_handles.get(sid, _MISSING_HANDLE)
                        if not _same_endpoint_handle(routed_servers[sid], replica_handle) or (
                            post_handle is not _UNKNOWN_HANDLE
                            and post_handle is not _MISSING_HANDLE
                            and not _same_endpoint_handle(post_handle, replica_handle)
                        ):
                            self._externally_replaced_endpoints.add(sid)
                    else:
                        self._quarantined_dynamic_endpoints.add(sid)
                        self._endpoint_handles.pop(sid, None)
                        mutated_dynamic_ids.append(sid)
                for sid in mutated_ids:
                    if sid in decode_ids:
                        try:
                            self.global_load_balancer.remove_servers([sid])
                        except Exception as detach_err:
                            logger.warning(
                                "Best-effort removal of failed decode promotion server_id=%r failed: %s",
                                sid,
                                detach_err,
                            )
                self._sync_excluded_servers()
                if mutated_dynamic_ids:
                    self._detach_quarantined_dynamic_servers(mutated_dynamic_ids)
                for sid in uncertain_ids:
                    if sid in pool_ids:
                        if sid not in self._removed_endpoints:
                            self._removed_endpoints.add(sid)
                            marked_removed = True
                        attested = self._attested_endpoint_handles.get(sid, _MISSING_HANDLE)
                        post_handle = post_state[sid][1] if sid in post_state else _UNKNOWN_HANDLE
                        if not _same_endpoint_handle(routed_servers[sid], attested) or (
                            post_handle is not _UNKNOWN_HANDLE
                            and post_handle is not _MISSING_HANDLE
                            and not _same_endpoint_handle(post_handle, attested)
                        ):
                            if sid not in self._unattested_endpoints:
                                self._unattested_endpoints.add(sid)
                                marked_removed = True
                        replica_handle = self._replica_owned_handles.get(sid, _MISSING_HANDLE)
                        if not _same_endpoint_handle(routed_servers[sid], replica_handle) or (
                            post_handle is not _UNKNOWN_HANDLE
                            and post_handle is not _MISSING_HANDLE
                            and not _same_endpoint_handle(post_handle, replica_handle)
                        ):
                            self._externally_replaced_endpoints.add(sid)
                    else:
                        self._quarantined_dynamic_endpoints.add(sid)
                        self._endpoint_handles.pop(sid, None)
                        if self._is_dynamic_server_idle(sid):
                            self._detach_quarantined_dynamic_servers([sid])
                for sid in removed_for_transition:
                    restore_handle = saved_remove_handles.get(sid, _MISSING_HANDLE)
                    restored = False
                    if restore_handle is not _MISSING_HANDLE:
                        try:
                            self.global_load_balancer.add_servers({sid: restore_handle})
                            self._bump_legacy_generation([sid])
                            restored = True
                        except Exception as restore_error:
                            logger.warning(
                                "Failed to restore server_id=%r after partial add_servers failure: %s",
                                sid,
                                restore_error,
                            )
                    if not restored and sid in pool_ids:
                        if sid not in self._removed_endpoints:
                            self._removed_endpoints.add(sid)
                            marked_removed = True
                        if not _same_endpoint_handle(
                            restore_handle, self._attested_endpoint_handles.get(sid, _MISSING_HANDLE)
                        ):
                            if sid not in self._unattested_endpoints:
                                self._unattested_endpoints.add(sid)
                                marked_removed = True
                        if not _same_endpoint_handle(
                            restore_handle, self._replica_owned_handles.get(sid, _MISSING_HANDLE)
                        ):
                            self._externally_replaced_endpoints.add(sid)
                self._sync_excluded_servers()
                if marked_removed or self._snapshot_sync_dirty:
                    self._refresh_pool_descriptor_states()
                    try:
                        self._rebuild_and_sync_pool_snapshot()
                    except Exception as sync_error:
                        logger.warning(
                            "Failed to publish reconciled snapshot after partial add_servers: %s", sync_error
                        )
                self._prune_legacy_generations()
                raise
            self._bump_legacy_generation(routed_servers)
        self._endpoint_handles.update(servers)
        snapshot_changed = False
        for sid, new_handle in servers.items():
            self._quarantined_dynamic_endpoints.discard(sid)
            if sid in pool_desc_index:
                owner_pool, idx, existing_desc = pool_desc_index[sid]
                if _same_endpoint_handle(new_handle, self._replica_owned_handles.get(sid, _MISSING_HANDLE)):
                    self._externally_replaced_endpoints.discard(sid)
                else:
                    self._externally_replaced_endpoints.add(sid)
                if sid in validated_descriptors:
                    new_desc = validated_descriptors[sid]
                    self._sync_pool_request_endpoint(
                        owner_pool,
                        sid,
                        new_handle,
                        is_decode=(new_desc.role is ServerRole.DECODE),
                    )
                    self._pool_descriptors[owner_pool][idx] = new_desc
                    self._attested_endpoint_handles[sid] = new_handle
                    self._unattested_endpoints.discard(sid)
                    self._removed_endpoints.discard(sid)
                    if new_desc.state is EndpointState.READY:
                        self._endpoint_state_overrides.pop(sid, None)
                    else:
                        self._endpoint_state_overrides[sid] = new_desc.state
                    snapshot_changed = True
                else:
                    if existing_desc.role is not ServerRole.DECODE:
                        self._sync_pool_request_endpoint(owner_pool, sid, new_handle, is_decode=False)
                    if sid in self._attested_endpoint_handles and _same_endpoint_handle(
                        new_handle, self._attested_endpoint_handles[sid]
                    ):
                        if sid in self._unattested_endpoints or sid in self._removed_endpoints:
                            snapshot_changed = True
                        self._unattested_endpoints.discard(sid)
                        self._removed_endpoints.discard(sid)
                    else:
                        if sid in self._removed_endpoints:
                            self._removed_endpoints.discard(sid)
                            snapshot_changed = True
                        if sid not in self._unattested_endpoints:
                            self._unattested_endpoints.add(sid)
                            snapshot_changed = True
            else:
                if sid in routed_servers:
                    for pool in self._pools.values():
                        for idx, addr in enumerate(pool.server_addresses):
                            if addr == sid:
                                pool.server_handles[idx] = routed_servers[sid]
                self._removed_endpoints.discard(sid)
        self._sync_excluded_servers()
        if snapshot_changed or self._snapshot_sync_dirty:
            self._refresh_pool_descriptor_states()
            self._rebuild_and_sync_pool_snapshot()
        self._prune_legacy_generations()

    async def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the embedded load balancer pool and dynamic handles."""
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is None:
            self.global_load_balancer.remove_servers(server_ids)
            return
        ensure_fn()
        previously_known, _ = self._remove_balancer_servers_with_reconciliation(
            server_ids,
            mark_removed_if_pool=True,
        )
        self._apply_confirmed_removals(
            list(dict.fromkeys(server_ids)),
            previously_known=previously_known,
            mark_removed_if_pool=True,
            swallow_sync_error=False,
        )

    async def clear_sticky_cache(self) -> dict:
        """Clear sticky-session state to force request redistribution."""
        return self.global_load_balancer.clear_sticky_cache()

    async def get_total_inflight(self) -> int:
        """Total in-flight requests across registered servers."""
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is not None:
            ensure_fn()
            self._drain_pending_cleanups()
        return self.global_load_balancer.get_total_inflight()

    async def get_all_servers(self) -> list[str]:
        """List all active server IDs."""
        return self.global_load_balancer.get_all_servers()

    async def get_status(self) -> dict:
        """Current load balancer state for debugging."""
        ensure_fn = getattr(self, "_ensure_service_state", None)
        if ensure_fn is not None:
            ensure_fn()
            self._drain_pending_cleanups()
        return self.global_load_balancer.get_status()

    async def get_addresses(self) -> list[str]:
        """Get the OpenAI chat completion API http addresses of the servers of every pool."""
        return [address for pool in self._pools.values() for address in pool.server_addresses]

    async def get_server_registry(self) -> dict[str, "ray.actor.ActorHandle"]:
        """Get the ``{server_address: server actor handle}`` mapping over every pool."""
        return {
            address: handle
            for pool in self._pools.values()
            for address, handle in zip(pool.server_addresses, pool.server_handles, strict=True)
        }

    async def start_profile(self, **kwargs):
        """Start profiling on the rollout replicas of every pool."""
        await asyncio.gather(
            *[replica.start_profile(**kwargs) for pool in self._pools.values() for replica in pool.replicas]
        )

    async def stop_profile(self):
        """Stop profiling on the rollout replicas of every pool."""
        await asyncio.gather(*[replica.stop_profile() for pool in self._pools.values() for replica in pool.replicas])

    # ── typed service control-plane & decision routing ──────────────────────

    def _ensure_service_state(self) -> None:
        """Lazily initialize descriptor snapshot and lease tracking state.

        Keeps ``object.__new__(LLMServerManager)`` unit tests safe.
        """
        if not hasattr(self, "_endpoint_handles"):
            self._endpoint_handles: dict[str, Any] = {}
        if not hasattr(self, "_attested_endpoint_handles"):
            self._attested_endpoint_handles: dict[str, Any] = {}
        if not hasattr(self, "_unattested_endpoints"):
            self._unattested_endpoints: set[str] = set()
        if not hasattr(self, "_replica_owned_handles"):
            self._replica_owned_handles: dict[str, Any] = {}
        if not hasattr(self, "_externally_replaced_endpoints"):
            self._externally_replaced_endpoints: set[str] = set()
        if not hasattr(self, "_pool_descriptors"):
            self._pool_descriptors: dict[str, list[EndpointDescriptor]] = {}
        if not hasattr(self, "_pool_enabled"):
            self._pool_enabled: dict[str, bool] = {}
        if not hasattr(self, "_endpoint_state_overrides"):
            self._endpoint_state_overrides: dict[str, EndpointState] = {}
        if not hasattr(self, "_removed_endpoints"):
            self._removed_endpoints: set[str] = set()
        if not hasattr(self, "_quarantined_dynamic_endpoints"):
            self._quarantined_dynamic_endpoints: set[str] = set()
        if not hasattr(self, "_raw_server_inflight"):
            self._raw_server_inflight: dict[str, int] = {}
        if not hasattr(self, "_manager_acquisition_seen"):
            self._manager_acquisition_seen: bool = False
        if not hasattr(self, "_raw_anon_live"):
            self._raw_anon_live: dict[tuple[str, int], int] = {}
        if not hasattr(self, "_raw_gen_live"):
            self._raw_gen_live: dict[tuple[str, int], int] = {}
        if not hasattr(self, "_raw_server_gens"):
            self._raw_server_gens: dict[str, set[int]] = {}
        if not hasattr(self, "_raw_tracked_requests"):
            self._raw_tracked_requests: dict[tuple[str, str], deque[int]] = {}
        if not hasattr(self, "_raw_named_by_server_gen"):
            self._raw_named_by_server_gen: dict[tuple[str, int], OrderedDict[str, int]] = {}
        if not hasattr(self, "_raw_named_total"):
            self._raw_named_total: dict[tuple[str, int], int] = {}
        if not hasattr(self, "_orphan_retire_generations"):
            self._orphan_retire_generations: dict[str, set[int]] = {}
        if not hasattr(self, "_unresolved_removal_candidates"):
            self._unresolved_removal_candidates: dict[str, tuple[int, bool, str | None]] = {}
        if not hasattr(self, "_snapshot_version"):
            self._snapshot_version: int = 0
        if not hasattr(self, "_snapshot_sync_dirty"):
            self._snapshot_sync_dirty: bool = False
        if not hasattr(self, "_active_leases"):
            self._active_leases: dict[str, ReservationLease] = {}
        if not hasattr(self, "_legacy_leases"):
            self._legacy_leases: dict[str, tuple[ReservationLease, str, int]] = {}
        if not hasattr(self, "_legacy_server_generation"):
            self._legacy_server_generation: dict[str, int] = {}
        if not hasattr(self, "_next_legacy_generation"):
            self._next_legacy_generation: int = 1
        if not hasattr(self, "_pending_legacy_releases"):
            self._pending_legacy_releases: list[tuple[tuple[str, str | None, int], int]] = []
        if not hasattr(self, "_exhausted_legacy_releases"):
            self._exhausted_legacy_releases: list[tuple[str, str | None, int]] = []
        if not hasattr(self, "_pending_service_lease_releases"):
            self._pending_service_lease_releases: list[tuple[str, int]] = []
        if not hasattr(self, "_exhausted_service_lease_releases"):
            self._exhausted_service_lease_releases: list[str] = []
        if not hasattr(self, "_cleanup_queue_overflows"):
            self._cleanup_queue_overflows: int = 0

    def _known_server_ids(self) -> set[str]:
        known: set[str] = set(self._endpoint_handles)
        for pool in self._pools.values():
            known.update(pool.server_addresses)
        for descriptors in self._pool_descriptors.values():
            known.update(desc.server_id for desc in descriptors)
        balancer = getattr(self, "global_load_balancer", None)
        get_all = getattr(balancer, "get_all_servers", None)
        if callable(get_all):
            known.update(get_all())
        for _, server_id, _ in self._legacy_leases.values():
            known.add(server_id)
        for (server_id, _, _), _ in self._pending_legacy_releases:
            known.add(server_id)
        for server_id, _, _ in self._exhausted_legacy_releases:
            known.add(server_id)
        for server_id, _ in self._raw_gen_live:
            known.add(server_id)
        known.update(self._unresolved_removal_candidates)
        return known

    def _bump_legacy_generation(self, server_ids: Any, *, allowed_ids: set[str] | None = None) -> None:
        for sid in dict.fromkeys(server_ids):
            if allowed_ids is not None and sid not in allowed_ids and sid not in self._legacy_server_generation:
                continue
            self._legacy_server_generation[sid] = self._next_legacy_generation
            self._next_legacy_generation += 1

    def _prune_legacy_generations(self) -> None:
        if not self._legacy_server_generation:
            return
        try:
            known = self._known_server_ids()
        except Exception as exc:
            logger.warning("Skipping legacy generation pruning due to balancer inspection failure: %s", exc)
            return
        for sid in list(self._legacy_server_generation):
            if sid not in known:
                del self._legacy_server_generation[sid]

    def _balancer_requires_request_id(self) -> bool:
        if getattr(self, "_release_takes_request_id", False):
            return True
        balancer = getattr(self, "global_load_balancer", None)
        req_fields = getattr(balancer, "require_release_fields", None)
        if callable(req_fields):
            try:
                return "request_id" in req_fields()
            except Exception:
                return False
        return False

    def _release_legacy_server(self, server_id: str, request_id: str | None) -> None:
        balancer = self.global_load_balancer
        if self._balancer_requires_request_id():
            balancer.release_server(server_id, request_id=request_id)
        else:
            balancer.release_server(server_id)

    def _has_live_generation_records(self, server_id: str, legacy_gen: int) -> bool:
        if self._raw_gen_live.get((server_id, legacy_gen), 0) > 0:
            return True
        if any(sid == server_id and gen == legacy_gen for _, sid, gen in self._legacy_leases.values()):
            return True
        if any((sid, gen) == (server_id, legacy_gen) for (sid, _, gen), _ in self._pending_legacy_releases):
            return True
        return any((sid, gen) == (server_id, legacy_gen) for sid, _, gen in self._exhausted_legacy_releases)

    def _decode_server_ids(self) -> set[str]:
        return {
            desc.server_id
            for descriptors in self._pool_descriptors.values()
            for desc in descriptors
            if desc.role is ServerRole.DECODE
        }

    def _record_orphan_retire_generations(
        self,
        server_ids: Any,
        *,
        pre_remove_gens: Mapping[str, int] | None = None,
    ) -> None:
        for sid in dict.fromkeys(server_ids):
            old_gen = (
                pre_remove_gens[sid]
                if pre_remove_gens is not None and sid in pre_remove_gens
                else self._legacy_server_generation.get(sid, 0)
            )
            if self._has_live_generation_records(sid, old_gen):
                self._orphan_retire_generations.setdefault(sid, set()).add(old_gen)

    def _apply_confirmed_removals(
        self,
        actually_removed: list[str],
        *,
        previously_known: set[str] | None,
        mark_removed_if_pool: bool,
        disable_pool_name: str | None = None,
        pre_remove_gens: Mapping[str, int] | None = None,
        swallow_sync_error: bool = True,
    ) -> None:
        self._record_orphan_retire_generations(actually_removed, pre_remove_gens=pre_remove_gens)
        self._bump_legacy_generation(actually_removed, allowed_ids=previously_known)
        pool_ids = {desc.server_id for descriptors in self._pool_descriptors.values() for desc in descriptors}
        present_after: set[str] | None = None
        if not swallow_sync_error:
            get_all = getattr(self.global_load_balancer, "get_all_servers", None)
            if callable(get_all):
                try:
                    present_after = set(get_all())
                except Exception:
                    present_after = None
        needs_snapshot = False
        for sid in actually_removed:
            if present_after is None or sid not in present_after:
                self._quarantined_dynamic_endpoints.discard(sid)
                if not self._has_live_raw_request(sid):
                    self._raw_server_inflight.pop(sid, None)
            if mark_removed_if_pool:
                if sid in pool_ids:
                    if sid not in self._removed_endpoints:
                        self._removed_endpoints.add(sid)
                        needs_snapshot = True
                else:
                    self._endpoint_handles.pop(sid, None)
        if not mark_removed_if_pool and disable_pool_name is not None and disable_pool_name in self._pool_descriptors:
            if self._pool_enabled.get(disable_pool_name, True):
                self._pool_enabled[disable_pool_name] = False
                needs_snapshot = True
        self._sync_excluded_servers()
        if needs_snapshot or self._snapshot_sync_dirty:
            self._refresh_pool_descriptor_states()
            if swallow_sync_error:
                try:
                    self._rebuild_and_sync_pool_snapshot()
                except Exception as sync_error:
                    logger.warning(
                        "Failed to publish reconciled snapshot after partial removal: %s",
                        sync_error,
                    )
            else:
                self._rebuild_and_sync_pool_snapshot()
        self._prune_legacy_generations()

    def _reconcile_unresolved_removals(self) -> None:
        if not self._unresolved_removal_candidates:
            return
        get_all = getattr(self.global_load_balancer, "get_all_servers", None)
        if not callable(get_all):
            return
        try:
            present = set(get_all())
        except Exception:
            return
        candidates = dict(self._unresolved_removal_candidates)
        self._unresolved_removal_candidates.clear()
        removed_explicit: list[str] = []
        removed_by_pool: dict[str | None, list[str]] = {}
        pre_gens: dict[str, int] = {}
        for sid, (pre_gen, mark_removed_if_pool, pool_name) in candidates.items():
            if sid in present:
                continue
            pre_gens[sid] = pre_gen
            if mark_removed_if_pool:
                removed_explicit.append(sid)
            else:
                removed_by_pool.setdefault(pool_name, []).append(sid)
        if removed_explicit:
            self._apply_confirmed_removals(
                removed_explicit,
                previously_known=None,
                mark_removed_if_pool=True,
                pre_remove_gens=pre_gens,
            )
        for pool_name, sids in removed_by_pool.items():
            self._apply_confirmed_removals(
                sids,
                previously_known=None,
                mark_removed_if_pool=False,
                disable_pool_name=pool_name,
                pre_remove_gens=pre_gens,
            )

    def _remove_balancer_servers_with_reconciliation(
        self,
        server_ids: list[str],
        *,
        mark_removed_if_pool: bool,
        disable_pool_name: str | None = None,
    ) -> tuple[set[str], set[str] | None]:
        self._reconcile_unresolved_removals()
        previously_known = self._known_server_ids()
        decode_ids = self._decode_server_ids()
        unique_ids = list(dict.fromkeys(server_ids))
        pre_gens = {sid: self._legacy_server_generation.get(sid, 0) for sid in unique_ids}
        get_all = getattr(self.global_load_balancer, "get_all_servers", None)
        before_present: set[str] | None = None
        if callable(get_all):
            try:
                before_present = set(get_all())
            except Exception:
                before_present = None
        try:
            self.global_load_balancer.remove_servers(server_ids)
        except BaseException:
            after_present: set[str] | None = None
            if callable(get_all):
                try:
                    after_present = set(get_all())
                except Exception:
                    after_present = None
            if before_present is not None and after_present is not None:
                actually_removed = [sid for sid in unique_ids if sid in before_present and sid not in after_present]
                if actually_removed:
                    self._apply_confirmed_removals(
                        actually_removed,
                        previously_known=previously_known,
                        mark_removed_if_pool=mark_removed_if_pool,
                        disable_pool_name=disable_pool_name,
                        pre_remove_gens=pre_gens,
                    )
            else:
                for sid in unique_ids:
                    if sid in decode_ids:
                        continue
                    was_candidate = sid in before_present if before_present is not None else sid in previously_known
                    if was_candidate:
                        self._unresolved_removal_candidates.setdefault(
                            sid,
                            (pre_gens[sid], mark_removed_if_pool, disable_pool_name),
                        )
            raise
        return previously_known, before_present

    def _prune_orphan_retire_generation(self, server_id: str, legacy_gen: int) -> None:
        gens = self._orphan_retire_generations.get(server_id)
        if not gens or legacy_gen not in gens:
            return
        if not self._has_live_generation_records(server_id, legacy_gen):
            gens.discard(legacy_gen)
            if not gens:
                del self._orphan_retire_generations[server_id]

    def _try_legacy_release_once(
        self,
        server_id: str,
        request_id: str | None,
        legacy_gen: int,
    ) -> tuple[bool, Exception | None]:
        """Attempt one legacy release with generation fencing and like-scoped debit observation."""
        balancer = self.global_load_balancer
        generation_safe = bool(getattr(balancer, "generation_safe_release", False))
        idempotent = bool(getattr(balancer, "idempotent_release", False))
        if not generation_safe and self._legacy_server_generation.get(server_id, 0) != legacy_gen:
            if request_id is not None:
                retire_stale = getattr(balancer, "retire_stale_request", None)
                if callable(retire_stale):
                    try:
                        retire_stale(server_id, request_id=request_id)
                    except Exception as exc:
                        return False, exc
            if legacy_gen in self._orphan_retire_generations.get(server_id, ()):
                retire_orphan = getattr(balancer, "retire_orphaned_legacy", None)
                if callable(retire_orphan):
                    before_orphan, before_total = _observe_orphan_inflight(balancer, server_id)
                    try:
                        retire_orphan(server_id)
                    except Exception as exc:
                        after_orphan, after_total = _observe_orphan_inflight(balancer, server_id)
                        if before_orphan is not None and after_orphan is not None:
                            obs_before, obs_after = before_orphan, after_orphan
                        elif before_total is not None and after_total is not None:
                            obs_before, obs_after = before_total, after_total
                        else:
                            obs_before, obs_after = None, None
                        if obs_before is not None and obs_after is not None and obs_after < obs_before:
                            logger.warning(
                                "Orphan retirement raised after decrementing server_id=%r (%d -> %d); not retrying: %s",
                                server_id,
                                obs_before,
                                obs_after,
                                exc,
                            )
                            return True, exc
                        return False, exc
            return True, None
        before_per, before_total = (None, None) if idempotent else _observe_legacy_inflight(balancer, server_id)
        try:
            self._release_legacy_server(server_id, request_id)
        except Exception as exc:
            if not idempotent:
                after_per, after_total = _observe_legacy_inflight(balancer, server_id)
                if before_per is not None and after_per is not None:
                    observed_before, observed_after = before_per, after_per
                elif before_total is not None and after_total is not None:
                    observed_before, observed_after = before_total, after_total
                else:
                    observed_before, observed_after = None, None
                if observed_before is not None and observed_after is not None and observed_after < observed_before:
                    logger.warning(
                        "Legacy release raised after decrementing server_id=%r (%d -> %d); not retrying: %s",
                        server_id,
                        observed_before,
                        observed_after,
                        exc,
                    )
                    return True, exc
            return False, exc
        return True, None

    def _enqueue_cleanup(
        self,
        pending: list[tuple[Any, int]],
        exhausted: list[Any],
        payload: Any,
        *,
        kind: str,
        dedupe: bool = False,
    ) -> None:
        if dedupe and (any(item == payload for item, _ in pending) or any(item == payload for item in exhausted)):
            return
        if len(pending) >= _MAX_PENDING_RELEASE_QUEUE:
            evicted, _ = pending.pop(0)
            exhausted.append(evicted)
            self._cleanup_queue_overflows += 1
            logger.error(
                "Pending %s release queue full (%d); retained oldest entry %r in exhausted cleanups (overflows=%d)",
                kind,
                _MAX_PENDING_RELEASE_QUEUE,
                evicted,
                self._cleanup_queue_overflows,
            )
        pending.append((payload, 1))

    def _drain_cleanup_queue(
        self,
        pending: list[tuple[Any, int]],
        exhausted: list[Any],
        attempt_fn: Any,
        *,
        kind: str,
    ) -> list[Any]:
        if not pending:
            return []
        remaining: list[tuple[Any, int]] = []
        finalized: list[Any] = []
        for payload, attempts in pending:
            done, exc = attempt_fn(payload)
            if done:
                finalized.append(payload)
                continue
            next_attempts = attempts + 1
            if next_attempts > _MAX_PENDING_RELEASE_ATTEMPTS:
                exhausted.append(payload)
                logger.error(
                    "Pending %s release %r exhausted %d retries; retained in exhausted cleanups: %s",
                    kind,
                    payload,
                    attempts,
                    exc,
                )
                continue
            logger.warning(
                "Deferred %s release failed for %r (attempt %d/%d): %s",
                kind,
                payload,
                attempts,
                _MAX_PENDING_RELEASE_ATTEMPTS,
                exc,
            )
            remaining.append((payload, next_attempts))
        pending[:] = remaining
        return finalized

    def _finalize_legacy_cleanup_gens(self, finalized_gens: list[tuple[str, int]]) -> None:
        if not finalized_gens:
            return
        for server_id, legacy_gen in finalized_gens:
            self._prune_orphan_retire_generation(server_id, legacy_gen)
        if self._quarantined_dynamic_endpoints:
            idle_q = [sid for sid in list(self._quarantined_dynamic_endpoints) if self._is_dynamic_server_idle(sid)]
            if idle_q:
                self._detach_quarantined_dynamic_servers(idle_q)
        self._prune_legacy_generations()

    def _enqueue_pending_legacy_release(self, server_id: str, request_id: str | None, legacy_gen: int) -> None:
        self._enqueue_cleanup(
            self._pending_legacy_releases,
            self._exhausted_legacy_releases,
            (server_id, request_id, legacy_gen),
            kind="legacy",
        )

    def _drain_pending_legacy_releases(self) -> None:
        finalized = self._drain_cleanup_queue(
            self._pending_legacy_releases,
            self._exhausted_legacy_releases,
            lambda item: self._try_legacy_release_once(item[0], item[1], item[2]),
            kind="legacy",
        )
        self._finalize_legacy_cleanup_gens([(sid, gen) for sid, _, gen in finalized])

    def _drain_pending_cleanups(self) -> None:
        self._drain_pending_legacy_releases()
        self._drain_pending_service_lease_releases()

    async def retry_exhausted_cleanups(self) -> dict[str, int]:
        """Retry cleanup records retained after automatic retry exhaustion or queue overflow."""
        self._ensure_service_state()
        self._reconcile_unresolved_removals()
        recovered_legacy = 0
        if self._exhausted_legacy_releases:
            remaining_legacy: list[tuple[str, str | None, int]] = []
            finalized_gens: list[tuple[str, int]] = []
            for server_id, request_id, legacy_gen in self._exhausted_legacy_releases:
                finalized, _ = self._try_legacy_release_once(server_id, request_id, legacy_gen)
                if finalized:
                    recovered_legacy += 1
                    finalized_gens.append((server_id, legacy_gen))
                else:
                    remaining_legacy.append((server_id, request_id, legacy_gen))
            self._exhausted_legacy_releases = remaining_legacy
            self._finalize_legacy_cleanup_gens(finalized_gens)

        recovered_service = 0
        balancer = self.global_load_balancer
        if self._exhausted_service_lease_releases and hasattr(balancer, "release_lease"):
            remaining_service: list[str] = []
            for lease_id in self._exhausted_service_lease_releases:
                try:
                    balancer.release_lease(lease_id)
                except Exception as exc:
                    logger.warning("Explicit retry failed for exhausted service lease_id=%r: %s", lease_id, exc)
                    remaining_service.append(lease_id)
                else:
                    recovered_service += 1
            self._exhausted_service_lease_releases = remaining_service

        return {
            "recovered_legacy": recovered_legacy,
            "recovered_service_leases": recovered_service,
            "remaining_legacy": len(self._exhausted_legacy_releases),
            "remaining_service_leases": len(self._exhausted_service_lease_releases),
            "queue_overflows": self._cleanup_queue_overflows,
        }

    def _sync_excluded_servers(self) -> None:
        balancer = getattr(self, "global_load_balancer", None)
        setter = getattr(balancer, "set_excluded_servers", None)
        if callable(setter):
            setter(tuple(sorted(self._quarantined_dynamic_endpoints)))

    def _record_raw_acquire(self, server_id: str, request_id: str | None, legacy_gen: int) -> None:
        self._manager_acquisition_seen = True
        self._raw_server_inflight[server_id] = self._raw_server_inflight.get(server_id, 0) + 1
        gen_key = (server_id, legacy_gen)
        self._raw_gen_live[gen_key] = self._raw_gen_live.get(gen_key, 0) + 1
        self._raw_server_gens.setdefault(server_id, set()).add(legacy_gen)
        if request_id is None:
            self._raw_anon_live[gen_key] = self._raw_anon_live.get(gen_key, 0) + 1
            return
        req_key = (server_id, request_id)
        q = self._raw_tracked_requests.get(req_key)
        if q is None:
            self._raw_tracked_requests[req_key] = deque([legacy_gen])
        else:
            q.append(legacy_gen)
        named = self._raw_named_by_server_gen.get(gen_key)
        if named is None:
            named = OrderedDict()
            self._raw_named_by_server_gen[gen_key] = named
        named[request_id] = named.get(request_id, 0) + 1
        named.move_to_end(request_id)
        self._raw_named_total[gen_key] = self._raw_named_total.get(gen_key, 0) + 1

    def _remove_tracked_request_gen(
        self,
        server_id: str,
        request_id: str,
        legacy_gen: int,
        *,
        count: int = 1,
    ) -> None:
        req_key = (server_id, request_id)
        q = self._raw_tracked_requests.get(req_key)
        if not q:
            return
        for _ in range(count):
            if not q:
                break
            if q[0] == legacy_gen:
                q.popleft()
            else:
                try:
                    q.remove(legacy_gen)
                except ValueError:
                    break
        if not q:
            del self._raw_tracked_requests[req_key]

    def _peek_raw_acquire(self, server_id: str, request_id: str | None) -> tuple[bool, int, bool]:
        if request_id is not None:
            q = self._raw_tracked_requests.get((server_id, request_id))
            if q:
                return True, q[0], True
            return False, 0, False
        gens = self._raw_server_gens.get(server_id)
        if not gens:
            return False, 0, False
        return True, min(gens), False

    def _consume_raw_acquire(
        self,
        server_id: str,
        request_id: str | None,
        legacy_gen: int,
        *,
        matched_named: bool,
    ) -> None:
        gen_key = (server_id, legacy_gen)
        if matched_named and request_id is not None:
            self._remove_tracked_request_gen(server_id, request_id, legacy_gen, count=1)
            named = self._raw_named_by_server_gen.get(gen_key)
            if named is not None and request_id in named:
                next_named = named[request_id] - 1
                if next_named <= 0:
                    del named[request_id]
                    if not named:
                        del self._raw_named_by_server_gen[gen_key]
                else:
                    named[request_id] = next_named
                named_total = self._raw_named_total.get(gen_key, 0) - 1
                if named_total <= 0:
                    self._raw_named_total.pop(gen_key, None)
                else:
                    self._raw_named_total[gen_key] = named_total
        else:
            anon_count = self._raw_anon_live.get(gen_key, 0)
            if anon_count > 0:
                if anon_count == 1:
                    del self._raw_anon_live[gen_key]
                else:
                    self._raw_anon_live[gen_key] = anon_count - 1
        if gen_key in self._raw_gen_live:
            next_gen = self._raw_gen_live[gen_key] - 1
            if next_gen <= 0:
                del self._raw_gen_live[gen_key]
                self._raw_anon_live.pop(gen_key, None)
                self._raw_named_total.pop(gen_key, None)
                remaining_named = self._raw_named_by_server_gen.pop(gen_key, None)
                if remaining_named:
                    for stale_rid, stale_cnt in remaining_named.items():
                        self._remove_tracked_request_gen(server_id, stale_rid, legacy_gen, count=stale_cnt)
                gens = self._raw_server_gens.get(server_id)
                if gens is not None:
                    gens.discard(legacy_gen)
                    if not gens:
                        del self._raw_server_gens[server_id]
                self._prune_orphan_retire_generation(server_id, legacy_gen)
            else:
                self._raw_gen_live[gen_key] = next_gen
                max_named = next_gen + _RAW_NAMED_EXCESS_SLACK
                named = self._raw_named_by_server_gen.get(gen_key)
                named_total = self._raw_named_total.get(gen_key, 0)
                # Contract A: mixed anonymous completions lack completion identity; cap retained
                # names at live + 64 (evicting newest excess). Pass request_id consistently for O(1) exact retirement.
                while named and named_total > max_named:
                    evicted_rid, evicted_cnt = named.popitem(last=True)
                    excess = named_total - max_named
                    if evicted_cnt > excess:
                        named[evicted_rid] = evicted_cnt - excess
                        self._remove_tracked_request_gen(server_id, evicted_rid, legacy_gen, count=excess)
                        named_total -= excess
                    else:
                        self._remove_tracked_request_gen(server_id, evicted_rid, legacy_gen, count=evicted_cnt)
                        named_total -= evicted_cnt
                if named_total <= 0 or not named:
                    self._raw_named_total.pop(gen_key, None)
                    self._raw_named_by_server_gen.pop(gen_key, None)
                else:
                    self._raw_named_total[gen_key] = named_total
        if server_id in self._raw_server_inflight:
            next_count = self._raw_server_inflight[server_id] - 1
            if next_count <= 0:
                del self._raw_server_inflight[server_id]
            else:
                self._raw_server_inflight[server_id] = next_count

    def _has_live_raw_request(self, server_id: str) -> bool:
        return bool(self._raw_server_gens.get(server_id))

    def _has_live_legacy_lease(self, server_id: str) -> bool:
        return (
            any(sid == server_id for _, sid, _ in self._legacy_leases.values())
            or any(sid == server_id for (sid, _, _), _ in self._pending_legacy_releases)
            or any(sid == server_id for sid, _, _ in self._exhausted_legacy_releases)
        )

    def _is_dynamic_server_idle(self, server_id: str) -> bool:
        return not self._has_live_legacy_lease(server_id) and not self._has_live_raw_request(server_id)

    def _detach_quarantined_dynamic_servers(self, server_ids: Any) -> None:
        targets = list(dict.fromkeys(server_ids))
        if not targets:
            return
        balancer = self.global_load_balancer
        try:
            balancer.remove_servers(targets)
        except Exception as cleanup_error:
            logger.warning(
                "Failed to remove quarantined dynamic server(s) %s: %s",
                targets,
                cleanup_error,
            )
        get_all = getattr(balancer, "get_all_servers", None)
        if not callable(get_all):
            return
        try:
            present = set(get_all())
        except Exception:
            return
        for sid in targets:
            if sid not in present:
                self._quarantined_dynamic_endpoints.discard(sid)
                self._raw_server_inflight.pop(sid, None)
        self._sync_excluded_servers()

    def _acquire_server_excluding_quarantined(self, request_id: str, **extra) -> tuple[str, Any]:
        balancer = self.global_load_balancer
        quarantined = self._quarantined_dynamic_endpoints
        if quarantined:
            idle_q = [sid for sid in list(quarantined) if self._is_dynamic_server_idle(sid)]
            if idle_q:
                self._detach_quarantined_dynamic_servers(idle_q)
        self._sync_excluded_servers()
        if quarantined:
            get_all = getattr(balancer, "get_all_servers", None)
            if callable(get_all):
                healthy = [sid for sid in get_all() if sid not in quarantined]
                if not healthy:
                    raise RuntimeError(
                        f"All dynamic servers are quarantined pending re-registration: {sorted(quarantined)}"
                    )
        sid, handle = balancer.acquire_server(request_id, **extra)
        if sid in quarantined:
            legacy_gen = self._legacy_server_generation.get(sid, 0)
            finalized, cleanup_error = self._try_legacy_release_once(sid, request_id, legacy_gen)
            if not finalized and cleanup_error is not None:
                logger.warning(
                    "Failed to release quarantined acquisition for server_id=%r; queuing retry: %s",
                    sid,
                    cleanup_error,
                )
                self._enqueue_pending_legacy_release(sid, request_id, legacy_gen)
            raise RuntimeError(f"Dynamic server_id={sid!r} is quarantined pending re-registration")
        return sid, handle

    def _enqueue_pending_service_lease_release(self, lease_id: str) -> None:
        self._enqueue_cleanup(
            self._pending_service_lease_releases,
            self._exhausted_service_lease_releases,
            lease_id,
            kind="service lease",
            dedupe=True,
        )

    def _drain_pending_service_lease_releases(self) -> None:
        balancer = self.global_load_balancer
        if not self._pending_service_lease_releases or not hasattr(balancer, "release_lease"):
            return

        def _attempt(lease_id: str) -> tuple[bool, Exception | None]:
            try:
                balancer.release_lease(lease_id)
            except Exception as exc:
                return False, exc
            return True, None

        self._drain_cleanup_queue(
            self._pending_service_lease_releases,
            self._exhausted_service_lease_releases,
            _attempt,
            kind="service lease",
        )

    @staticmethod
    def _collect_replica_endpoint_handles(replica: Any) -> dict[str, Any]:
        """Collect ``{server_id: actor_handle}`` including PD decode actors."""
        handles: dict[str, Any] = {}
        get_service_handles = getattr(replica, "get_service_endpoint_handles", None)
        if callable(get_service_handles):
            handles.update(get_service_handles())
        for address, handle in replica.get_request_server_endpoints():
            handles[address] = handle
        prefill_addresses = getattr(replica, "_prefill_server_addresses", None)
        prefill_servers = getattr(replica, "_prefill_servers", None)
        if prefill_addresses and prefill_servers and len(prefill_addresses) == len(prefill_servers):
            for address, handle in zip(prefill_addresses, prefill_servers, strict=True):
                handles[address] = handle
        else:
            single_prefill = getattr(replica, "_prefill_server_address", None)
            if single_prefill and prefill_servers and len(prefill_servers) == 1:
                handles[single_prefill] = prefill_servers[0]
        decode_addresses = getattr(replica, "_decode_server_addresses", None)
        decode_servers = getattr(replica, "_decode_servers", None)
        if decode_addresses and decode_servers and len(decode_addresses) == len(decode_servers):
            for address, handle in zip(decode_addresses, decode_servers, strict=True):
                handles[address] = handle
        return handles

    @staticmethod
    def _collect_replica_descriptors(replica: Any, pool_name: str) -> list[EndpointDescriptor]:
        """Collect typed handle-free descriptors from ``replica``."""
        get_descriptors = getattr(replica, "get_endpoint_descriptors", None)
        if callable(get_descriptors):
            return list(get_descriptors(pool_name=pool_name))
        rank = int(getattr(replica, "replica_rank", 0))
        return [
            EndpointDescriptor(
                server_id=address,
                role=ServerRole.UNIFIED,
                pool_name=pool_name,
                replica_rank=rank,
                state=EndpointState.READY,
                http_address=address,
                metadata={"replica": rank},
            )
            for address, _ in replica.get_request_server_endpoints()
        ]

    def _sync_pool_request_endpoint(
        self,
        pool_name: str,
        server_id: str,
        handle: Any,
        *,
        is_decode: bool,
    ) -> None:
        """Keep ``pool.server_addresses`` and ``pool.server_handles`` aligned with endpoint role."""
        pool = self._pools.get(pool_name)
        if pool is None:
            return
        if is_decode:
            if server_id in pool.server_addresses:
                idx = pool.server_addresses.index(server_id)
                pool.server_addresses.pop(idx)
                pool.server_handles.pop(idx)
            return
        if server_id in pool.server_addresses:
            pool.server_handles[pool.server_addresses.index(server_id)] = handle
        else:
            pool.server_addresses.append(server_id)
            pool.server_handles.append(handle)

    def _effective_endpoint_state(self, pool_name: str, server_id: str) -> EndpointState:
        """Compute effective scheduling state from removal, attestation, override, and pool enable flags."""
        if server_id in self._removed_endpoints or server_id in self._unattested_endpoints:
            return EndpointState.PAUSED
        override = self._endpoint_state_overrides.get(server_id)
        if override is not None:
            return override
        if not self._pool_enabled.get(pool_name, True):
            return EndpointState.PAUSED
        return EndpointState.READY

    def _refresh_pool_descriptor_states(self, pool_name: str | None = None) -> None:
        """Refresh stored descriptor states to match effective scheduling state."""
        names = (
            list(self._pool_descriptors)
            if pool_name is None
            else ([pool_name] if pool_name in self._pool_descriptors else [])
        )
        for name in names:
            updated = [
                _dc_replace(desc, state=effective)
                if desc.state is not (effective := self._effective_endpoint_state(name, desc.server_id))
                else desc
                for desc in self._pool_descriptors[name]
            ]
            self._pool_descriptors[name] = updated

    def _record_pool_descriptors(
        self,
        name: str,
        replicas: list[RolloutReplica],
        *,
        precollected_handles: dict[str, Any] | None = None,
        precollected_descriptors: list[EndpointDescriptor] | None = None,
    ) -> PoolSnapshot:
        """Atomically record handles/descriptors for a pool and publish the snapshot."""
        self._ensure_service_state()
        prev_descriptors = {k: list(v) for k, v in self._pool_descriptors.items()}
        prev_enabled = dict(self._pool_enabled)
        prev_handles = dict(self._endpoint_handles)
        prev_attested_handles = dict(self._attested_endpoint_handles)
        prev_unattested = set(self._unattested_endpoints)
        prev_replica_handles = dict(self._replica_owned_handles)
        prev_externally_replaced = set(self._externally_replaced_endpoints)
        prev_overrides = dict(self._endpoint_state_overrides)
        prev_removed = set(self._removed_endpoints)
        prev_version = self._snapshot_version
        prev_dirty = self._snapshot_sync_dirty
        sync_attempted = False

        new_handles: dict[str, Any] = dict(precollected_handles or {})
        new_descriptors: list[EndpointDescriptor] = list(precollected_descriptors or [])
        try:
            if precollected_handles is None or precollected_descriptors is None:
                new_handles = {}
                new_descriptors = []
                for replica in replicas:
                    new_handles.update(self._collect_replica_endpoint_handles(replica))
                    new_descriptors.extend(self._collect_replica_descriptors(replica, pool_name=name))
            self._endpoint_handles.update(new_handles)
            self._pool_descriptors[name] = new_descriptors
            self._pool_enabled[name] = True
            new_desc_ids = {desc.server_id for desc in new_descriptors}
            for old_desc in prev_descriptors.get(name, ()):
                if old_desc.server_id not in new_desc_ids:
                    self._attested_endpoint_handles.pop(old_desc.server_id, None)
                    self._unattested_endpoints.discard(old_desc.server_id)
                    self._replica_owned_handles.pop(old_desc.server_id, None)
                    self._externally_replaced_endpoints.discard(old_desc.server_id)
            for desc in new_descriptors:
                if desc.server_id in new_handles:
                    self._attested_endpoint_handles[desc.server_id] = new_handles[desc.server_id]
                    self._replica_owned_handles[desc.server_id] = new_handles[desc.server_id]
                self._unattested_endpoints.discard(desc.server_id)
                self._externally_replaced_endpoints.discard(desc.server_id)
                self._removed_endpoints.discard(desc.server_id)
                if desc.state is EndpointState.READY:
                    self._endpoint_state_overrides.pop(desc.server_id, None)
                else:
                    self._endpoint_state_overrides[desc.server_id] = desc.state
            self._refresh_pool_descriptor_states(name)
            self._snapshot_version += 1
            snapshot = self._build_pool_snapshot()
            balancer = getattr(self, "global_load_balancer", None)
            if balancer is not None and hasattr(balancer, "sync_pool_snapshot"):
                sync_attempted = True
                self._snapshot_sync_dirty = True
                balancer.sync_pool_snapshot(snapshot)
                self._snapshot_sync_dirty = False
            return snapshot
        except BaseException:
            self._pool_descriptors = prev_descriptors
            self._pool_enabled = prev_enabled
            self._endpoint_handles = prev_handles
            self._attested_endpoint_handles = prev_attested_handles
            self._unattested_endpoints = prev_unattested
            self._replica_owned_handles = prev_replica_handles
            self._externally_replaced_endpoints = prev_externally_replaced
            self._endpoint_state_overrides = prev_overrides
            self._removed_endpoints = prev_removed
            if not sync_attempted:
                self._snapshot_version = prev_version
                self._snapshot_sync_dirty = prev_dirty
            else:
                self._snapshot_version = max(self._snapshot_version, prev_version) + 1
                balancer = getattr(self, "global_load_balancer", None)
                if balancer is not None and hasattr(balancer, "sync_pool_snapshot"):
                    try:
                        balancer.sync_pool_snapshot(self._build_pool_snapshot())
                        self._snapshot_sync_dirty = False
                    except Exception as unwind_error:
                        self._snapshot_sync_dirty = True
                        logger.warning(
                            "Failed to publish rollback PoolSnapshot version=%d on pool %r unwind: %s",
                            self._snapshot_version,
                            name,
                            unwind_error,
                        )
            raise

    def _set_pool_enabled_state(self, name: str, enabled: bool) -> PoolSnapshot:
        """Reflect pool enable/disable transitions while preserving explicit overrides."""
        self._ensure_service_state()
        self._pool_enabled[name] = bool(enabled)
        self._refresh_pool_descriptor_states(name)
        return self._rebuild_and_sync_pool_snapshot()

    def _build_pool_snapshot(self) -> PoolSnapshot:
        """Build a handle-free ``PoolSnapshot`` without advancing ``_snapshot_version``."""
        self._ensure_service_state()
        endpoints: list[EndpointDescriptor] = []
        for pool_name, descriptors in self._pool_descriptors.items():
            for desc in descriptors:
                effective = self._effective_endpoint_state(pool_name, desc.server_id)
                endpoints.append(_dc_replace(desc, state=effective) if desc.state is not effective else desc)
        return PoolSnapshot(
            snapshot_version=self._snapshot_version,
            endpoints=tuple(endpoints),
            has_registered_pools=bool(self._pool_descriptors),
        )

    def _rebuild_and_sync_pool_snapshot(self) -> PoolSnapshot:
        """Advance ``_snapshot_version`` and publish the snapshot to the router."""
        self._ensure_service_state()
        self._snapshot_version += 1
        snapshot = self._build_pool_snapshot()
        balancer = getattr(self, "global_load_balancer", None)
        if balancer is not None and hasattr(balancer, "sync_pool_snapshot"):
            self._snapshot_sync_dirty = True
            balancer.sync_pool_snapshot(snapshot)
            self._snapshot_sync_dirty = False
        return snapshot

    async def get_pool_snapshot(self) -> PoolSnapshot:
        """Return the current versioned, handle-free ``PoolSnapshot``."""
        return self._build_pool_snapshot()

    async def set_pool_policy_version(
        self,
        pool_name: str,
        global_steps: int,
        state: EndpointState | str | None = None,
    ) -> PoolSnapshot:
        """Update ``policy_version`` (and optional state override) for ``pool_name``."""
        self._ensure_service_state()
        if type(global_steps) is not int:
            raise TypeError(
                f"global_steps must be an exact int (not bool or subclass), got {type(global_steps).__name__}"
            )
        if pool_name not in self._pool_descriptors:
            raise ValueError(f"Unknown rollout pool {pool_name!r}. Created pools: {sorted(self._pool_descriptors)}.")
        coerced_state = None if state is None else _normalize_legacy_endpoint_state(state)
        staged_overrides = dict(self._endpoint_state_overrides)
        updated: list[EndpointDescriptor] = []
        for desc in self._pool_descriptors[pool_name]:
            if coerced_state is not None:
                if coerced_state is EndpointState.READY:
                    staged_overrides.pop(desc.server_id, None)
                else:
                    staged_overrides[desc.server_id] = coerced_state
            if desc.server_id in self._removed_endpoints or desc.server_id in self._unattested_endpoints:
                effective = EndpointState.PAUSED
            elif desc.server_id in staged_overrides:
                effective = staged_overrides[desc.server_id]
            elif not self._pool_enabled.get(pool_name, True):
                effective = EndpointState.PAUSED
            else:
                effective = EndpointState.READY
            target_version = (
                desc.policy_version if desc.server_id in self._externally_replaced_endpoints else global_steps
            )
            updated.append(_dc_replace(desc, policy_version=target_version, state=effective))
        self._endpoint_state_overrides = staged_overrides
        self._pool_descriptors[pool_name] = updated
        return self._rebuild_and_sync_pool_snapshot()

    async def set_endpoint_state(self, server_id: str, state: EndpointState | str) -> PoolSnapshot:
        """Update the explicit scheduling state of a single endpoint and sync the snapshot."""
        self._ensure_service_state()
        coerced_state = _normalize_legacy_endpoint_state(state)
        for pool_name, descriptors in self._pool_descriptors.items():
            for idx, desc in enumerate(descriptors):
                if desc.server_id == server_id:
                    staged_overrides = dict(self._endpoint_state_overrides)
                    if coerced_state is EndpointState.READY:
                        staged_overrides.pop(server_id, None)
                    else:
                        staged_overrides[server_id] = coerced_state
                    if server_id in self._removed_endpoints or server_id in self._unattested_endpoints:
                        effective = EndpointState.PAUSED
                    elif server_id in staged_overrides:
                        effective = staged_overrides[server_id]
                    elif not self._pool_enabled.get(pool_name, True):
                        effective = EndpointState.PAUSED
                    else:
                        effective = EndpointState.READY
                    updated = list(descriptors)
                    updated[idx] = _dc_replace(desc, state=effective)
                    self._endpoint_state_overrides = staged_overrides
                    self._pool_descriptors[pool_name] = updated
                    return self._rebuild_and_sync_pool_snapshot()
        raise ValueError(f"Unknown endpoint server_id={server_id!r}")

    def _validate_decision_against_snapshot(
        self,
        request: RoutingRequest,
        decision: RoutingDecision,
    ) -> tuple[Any, Any | None]:
        snapshot = self._build_pool_snapshot()
        target_ep = snapshot.get(decision.target_id)
        if target_ep is None:
            raise RuntimeError(f"Decision target_id={decision.target_id!r} not in PoolSnapshot")
        if target_ep.state is not EndpointState.READY:
            raise RuntimeError(
                f"Decision target_id={decision.target_id!r} is not READY (state={target_ep.state.value})"
            )
        if decision.decode_id is not None and decision.target_id == decision.decode_id:
            raise RuntimeError(f"Decision target_id and decode_id must differ: {decision.target_id!r}")
        if request.require_pd_pair or decision.decode_id is not None:
            allowed_roles: tuple[ServerRole, ...] = (ServerRole.PREFILL,)
        else:
            allowed_roles = (ServerRole.UNIFIED, ServerRole.PREFILL)
        if target_ep.role not in allowed_roles:
            raise RuntimeError(f"Decision target_id={decision.target_id!r} has invalid role={target_ep.role.value!r}")
        if request.required_policy_version is not None and target_ep.policy_version != request.required_policy_version:
            raise RuntimeError(
                f"Decision target_id={decision.target_id!r} has policy_version={target_ep.policy_version!r}, "
                f"expected {request.required_policy_version!r}"
            )
        if decision.target_id not in self._endpoint_handles:
            raise RuntimeError(f"No actor handle registered for target_id={decision.target_id!r}")
        target_handle = self._endpoint_handles[decision.target_id]

        decode_handle = None
        if request.require_pd_pair and decision.decode_id is None:
            raise RuntimeError("Decision missing required decode_id for PD pair request")
        if decision.decode_id is not None:
            decode_ep = snapshot.get(decision.decode_id)
            if decode_ep is None:
                raise RuntimeError(f"Decision decode_id={decision.decode_id!r} not in PoolSnapshot")
            if decode_ep.state is not EndpointState.READY:
                raise RuntimeError(
                    f"Decision decode_id={decision.decode_id!r} is not READY (state={decode_ep.state.value})"
                )
            if decode_ep.role is not ServerRole.DECODE:
                raise RuntimeError(
                    f"Decision decode_id={decision.decode_id!r} has invalid role={decode_ep.role.value!r}"
                )
            if (
                request.required_policy_version is not None
                and decode_ep.policy_version != request.required_policy_version
            ):
                raise RuntimeError(
                    f"Decision decode_id={decision.decode_id!r} has policy_version={decode_ep.policy_version!r}, "
                    f"expected {request.required_policy_version!r}"
                )
            if decision.decode_id not in self._endpoint_handles:
                raise RuntimeError(f"No actor handle registered for decode_id={decision.decode_id!r}")
            decode_handle = self._endpoint_handles[decision.decode_id]

        return target_handle, decode_handle

    async def acquire_decision(self, request: RoutingRequest) -> tuple[RoutingDecision, Any, Any | None]:
        """Acquire a routing decision and resolve local actor handle(s).

        Supports both ``ServiceAwareRouter`` strategies (sync or async
        ``select_decision``) and legacy ``RequestLoadBalancer`` plugins for
        non-PD requests.
        """
        self._ensure_service_state()
        self._reconcile_unresolved_removals()
        self._drain_pending_cleanups()
        balancer = self.global_load_balancer
        if hasattr(balancer, "select_decision"):
            if not self._pool_descriptors and self._quarantined_dynamic_endpoints:
                idle_q = [sid for sid in list(self._quarantined_dynamic_endpoints) if self._is_dynamic_server_idle(sid)]
                if idle_q:
                    self._detach_quarantined_dynamic_servers(idle_q)
            self._sync_excluded_servers()
            if not self._pool_descriptors and self._quarantined_dynamic_endpoints:
                get_all = getattr(balancer, "get_all_servers", None)
                if callable(get_all):
                    all_servers = list(get_all())
                    if not [sid for sid in all_servers if sid not in self._quarantined_dynamic_endpoints]:
                        raise RuntimeError(
                            "All dynamic servers are quarantined pending re-registration: "
                            f"{sorted(self._quarantined_dynamic_endpoints)}"
                        )
            decision = balancer.select_decision(request)
            if inspect.isawaitable(decision):
                decision = await decision
            try:
                if self._pool_descriptors:
                    target_handle, decode_handle = self._validate_decision_against_snapshot(request, decision)
                else:
                    if request.required_policy_version is not None:
                        raise RuntimeError("Cannot enforce required_policy_version without a PoolSnapshot")
                    if request.require_pd_pair and decision.decode_id is None:
                        raise RuntimeError("Decision missing required decode_id for PD pair request")
                    if decision.decode_id is not None and decision.target_id == decision.decode_id:
                        raise RuntimeError(f"Decision target_id and decode_id must differ: {decision.target_id!r}")
                    if decision.target_id not in self._endpoint_handles:
                        raise RuntimeError(f"No actor handle registered for target_id={decision.target_id!r}")
                    target_handle = self._endpoint_handles[decision.target_id]
                    decode_handle = None
                    if decision.decode_id is not None:
                        if decision.decode_id not in self._endpoint_handles:
                            raise RuntimeError(f"No actor handle registered for decode_id={decision.decode_id!r}")
                        decode_handle = self._endpoint_handles[decision.decode_id]
            except BaseException:
                if decision.lease is not None and hasattr(balancer, "release_lease"):
                    try:
                        balancer.release_lease(decision.lease.lease_id)
                    except Exception as cleanup_error:
                        logger.warning(
                            "Failed to release rejected service lease_id=%r; queuing retry: %s",
                            decision.lease.lease_id,
                            cleanup_error,
                        )
                        self._enqueue_pending_service_lease_release(decision.lease.lease_id)
                raise
            if decision.lease is not None:
                self._active_leases[decision.lease.lease_id] = decision.lease
            self._manager_acquisition_seen = True
            return decision, target_handle, decode_handle

        if request.require_pd_pair:
            raise RuntimeError(
                "Embedded load balancer does not implement ServiceAwareRouter required for PD-pair decisions."
            )
        if request.required_policy_version is not None:
            raise RuntimeError(
                "Embedded load balancer does not implement ServiceAwareRouter required for required_policy_version."
            )
        require_fields = getattr(balancer, "require_acquire_fields", None)
        declared = list(require_fields()) if callable(require_fields) else []
        forwarded = {field: request.extra[field] for field in declared if field in request.extra}
        server_id, handle = self._acquire_server_excluding_quarantined(request.request_id, **forwarded)
        legacy_gen = self._legacy_server_generation.get(server_id, 0)
        try:
            if self._pool_descriptors:
                snapshot = self._build_pool_snapshot()
                ep = snapshot.get(server_id)
                if ep is None:
                    raise RuntimeError(f"Legacy balancer selected server_id={server_id!r} not in PoolSnapshot")
                if ep.state is not EndpointState.READY:
                    raise RuntimeError(
                        f"Legacy balancer selected server_id={server_id!r} which is not READY (state={ep.state.value})"
                    )
                if ep.role not in (ServerRole.UNIFIED, ServerRole.PREFILL):
                    raise RuntimeError(
                        f"Legacy balancer selected server_id={server_id!r} with invalid role={ep.role.value!r}"
                    )
            if server_id in self._quarantined_dynamic_endpoints:
                raise RuntimeError(f"Dynamic server_id={server_id!r} is quarantined pending re-registration")
            lease = ReservationLease(
                lease_id=uuid4().hex,
                request_id=request.request_id,
                target_id=server_id,
                policy_version=None,
            )
            self._active_leases[lease.lease_id] = lease
            self._legacy_leases[lease.lease_id] = (lease, server_id, legacy_gen)
            self._manager_acquisition_seen = True
            decision = RoutingDecision(target_id=server_id, decode_id=None, lease=lease)
            return decision, handle, None
        except BaseException:
            finalized, cleanup_error = self._try_legacy_release_once(server_id, request.request_id, legacy_gen)
            if not finalized and cleanup_error is not None:
                logger.warning(
                    "Failed to release rejected legacy acquisition for server_id=%r; queuing retry: %s",
                    server_id,
                    cleanup_error,
                )
                self._enqueue_pending_legacy_release(server_id, request.request_id, legacy_gen)
            raise

    async def release_lease(self, lease_id: str, leg: str = "all") -> None:
        """Idempotently release ``prefill``, ``decode``, or ``all`` legs of ``lease_id``."""
        if leg not in ("all", "prefill", "decode"):
            raise ValueError(f"leg must be one of 'all', 'prefill', 'decode'; got {leg!r}")
        self._ensure_service_state()
        self._reconcile_unresolved_removals()
        self._drain_pending_cleanups()
        balancer = self.global_load_balancer

        legacy_entry = self._legacy_leases.get(lease_id)
        if legacy_entry is not None:
            lease, server_id, legacy_gen = legacy_entry
            if leg == "decode" or lease.prefill_released:
                return
            finalized, err = self._try_legacy_release_once(server_id, lease.request_id, legacy_gen)
            if finalized:
                lease.prefill_released = True
                self._legacy_leases.pop(lease_id, None)
                self._active_leases.pop(lease_id, None)
                self._prune_orphan_retire_generation(server_id, legacy_gen)
                if server_id in self._quarantined_dynamic_endpoints and self._is_dynamic_server_idle(server_id):
                    try:
                        self._detach_quarantined_dynamic_servers([server_id])
                    except Exception as detach_err:
                        logger.warning(
                            "Best-effort quarantine detach failed for server_id=%r: %s", server_id, detach_err
                        )
                self._prune_legacy_generations()
            if err is not None:
                raise err
            return

        lease = self._active_leases.get(lease_id)
        if lease is None:
            in_pending = any(existing_id == lease_id for existing_id, _ in self._pending_service_lease_releases)
            in_exhausted = lease_id in self._exhausted_service_lease_releases
            if in_pending or in_exhausted:
                if hasattr(balancer, "release_lease"):
                    balancer.release_lease(lease_id)
                self._pending_service_lease_releases = [
                    item for item in self._pending_service_lease_releases if item[0] != lease_id
                ]
                self._exhausted_service_lease_releases = [
                    existing_id for existing_id in self._exhausted_service_lease_releases if existing_id != lease_id
                ]
            return
        if leg == "prefill":
            balancer.release_prefill(lease_id)
            lease.prefill_released = True
        elif leg == "decode":
            balancer.release_decode(lease_id)
            if lease.decode_id is not None:
                lease.decode_released = True
        else:
            balancer.release_lease(lease_id)
            lease.prefill_released = True
            if lease.decode_id is not None:
                lease.decode_released = True
        if lease.is_fully_released:
            self._active_leases.pop(lease_id, None)
