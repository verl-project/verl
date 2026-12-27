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
from collections.abc import Callable
from dataclasses import dataclass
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
from verl.workers.rollout.request_retry import (
    RequestRetryPolicy,
    TransientFailureEscalation,
    TransientFailureTracker,
    callable_accepts_kwarg,
    classify_transient_error,
    is_transient_request_error,
)
from verl.workers.rollout.request_retry import server_identity as get_server_identity
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config  # noqa: F401

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Parameter default only — NEVER stored on instances (pickling breaks identity checks).
_UNSET = object()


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
        request_retry_config: Any = _UNSET,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer). Optional; subclasses
                that manage server routing externally can pass None.
            request_retry_config: Optional Level 0 retry config overriding
                ``config.actor_rollout_ref.rollout.fault_tolerance.request_retry``
                for this client alone (passing ``None`` explicitly opts the
                client out without inheriting the student rollout setting).
        """
        self.config = config
        self._load_balancer = load_balancer_handle
        # Pickle-safe override encoding (never store an object() sentinel on self).
        self._has_request_retry_override: bool = request_retry_config is not _UNSET
        self._request_retry_override: Any = None if not self._has_request_retry_override else request_retry_config
        # Balancer field declarations, queried lazily once.
        self._lb_require_acquire_fields: list[str] | None = None
        self._lb_require_release_fields: list[str] | None = None
        self._lb_supports_exclude_addresses: bool | None = None
        self._lb_supports_transient_report: bool | None = None
        self._client_acquire_accepts_exclude: bool | None = None

    def _acquire_override_accepts_exclude_addresses(self) -> bool:
        """Lazily check whether bound ``self._acquire_server`` accepts ``exclude_addresses``."""
        cached = getattr(self, "_client_acquire_accepts_exclude", None)
        if cached is not None:
            return cached
        accepted = callable_accepts_kwarg(self._acquire_server, "exclude_addresses")
        self._client_acquire_accepts_exclude = accepted
        return accepted

    def _request_retry_policy(self) -> Optional[RequestRetryPolicy]:
        """Return resolved Level 0 retry policy for this client, or ``None``."""
        if getattr(self, "_has_request_retry_override", False):
            return RequestRetryPolicy.from_config(getattr(self, "_request_retry_override", None))
        actor_rollout_ref = getattr(self.config, "actor_rollout_ref", None)
        rollout_cfg = getattr(actor_rollout_ref, "rollout", None)
        ft_cfg = getattr(rollout_cfg, "fault_tolerance", None)
        retry_cfg = getattr(ft_cfg, "request_retry", None)
        return RequestRetryPolicy.from_config(retry_cfg)

    async def _negotiate_exclude_addresses(self) -> bool:
        """Pre-dispatch capability negotiation (cached once on first nonempty exclusion)."""
        cached = getattr(self, "_lb_supports_exclude_addresses", None)
        if cached is not None:
            return cached
        supports_fn = getattr(self._load_balancer, "supports_exclude_addresses", None)
        if supports_fn is None:
            self._lb_supports_exclude_addresses = False
            return False
        remote_fn = getattr(supports_fn, "remote", None)
        result = remote_fn() if remote_fn is not None else supports_fn()
        if inspect.isawaitable(result):
            result = await result
        supported = bool(result)
        self._lb_supports_exclude_addresses = supported
        return supported

    async def _acquire_server(
        self,
        request_id: str,
        exclude_addresses: frozenset[str] = frozenset(),
        **extra,
    ) -> tuple[str, ray.actor.ActorHandle]:
        # Atomic acquire: returns (server_id, handle) in one Ray RPC.
        # Only the declared fields are serialized; exclude_addresses is added
        # only when non-empty and the balancer declares support pre-dispatch.
        if self._lb_require_acquire_fields is None:
            acquire_fields, release_fields = await asyncio.gather(
                self._load_balancer.require_acquire_fields.remote(),
                self._load_balancer.require_release_fields.remote(),
            )
            self._lb_require_acquire_fields = list(acquire_fields)
            self._lb_require_release_fields = list(release_fields)
        fields = {name: extra[name] for name in self._lb_require_acquire_fields if name in extra}
        if exclude_addresses and await self._negotiate_exclude_addresses():
            fields["exclude_addresses"] = frozenset(exclude_addresses)
        return await self._load_balancer.acquire_server.remote(request_id=request_id, **fields)

    def _report_transient_failure(
        self,
        server_id: str,
        error_class: str,
        request_id: str | None = None,
        server_identity: str | None = None,
    ) -> None:
        """Passively report a transient failure without blocking or failing the request path."""
        if self._load_balancer is None or self._lb_supports_transient_report is False:
            return
        report_fn = getattr(self._load_balancer, "report_transient_failure", None)
        if report_fn is None:
            self._lb_supports_transient_report = False
            return
        kwargs: dict[str, Any] = {
            "server_id": server_id,
            "error_class": error_class,
            "request_id": request_id,
        }
        if server_identity is not None:
            kwargs["server_identity"] = server_identity
        try:
            remote_fn = getattr(report_fn, "remote", None)
            if remote_fn is not None:
                remote_fn(**kwargs)
            else:
                report_fn(**kwargs)
        except Exception:
            logger.debug("Passive transient failure report failed for %s (non-fatal)", server_id, exc_info=True)

    async def _generate_once(
        self,
        server: ray.actor.ActorHandle,
        request_id: str,
        *,
        attempt: int = 0,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """Dispatch and await one generation RPC directly (no mid-flight detachment)."""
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
        return await server.generate.remote(
            request_id=self._attempt_request_id(request_id, attempt=attempt),
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            video_data=video_data,
            **multimodal_kwargs,
            **priority_kwargs,
            session_id=request_id,
            **kwargs,
        )

    def _release_server(self, server_id: str, request_id: str | None = None) -> None:
        # Fire-and-forget: release is just a counter decrement, no need to await.
        # Awaiting here risks blocking the finally clause if the LB actor is unresponsive.
        pool = {"request_id": request_id}
        declared = self._lb_require_release_fields or ()
        fields = {name: pool[name] for name in declared if name in pool}
        self._load_balancer.release_server.remote(server_id=server_id, **fields)

    def _vllm_request_id(self, request_id: str) -> str:
        # request_id passed to vLLM. Default: a fresh uuid per turn so each turn
        # is an independent vLLM request. Subclasses may override this 1-arg hook.
        if getattr(self.config.actor_rollout_ref.rollout, "full_determinism", False):
            return request_id
        return uuid4().hex

    def _attempt_request_id(self, request_id: str, attempt: int = 0) -> str:
        # Derive retry backend IDs from the 1-arg _vllm_request_id hook so
        # existing subclasses overriding _vllm_request_id(self, request_id)
        # remain fully backward-compatible while full_determinism retries stay
        # collision-free.
        base_id = self._vllm_request_id(request_id)
        if attempt > 0 and getattr(self.config.actor_rollout_ref.rollout, "full_determinism", False):
            return f"{base_id}__retry{attempt}"
        return base_id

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
        policy = self._request_retry_policy()
        if policy is None:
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
                output = await self._generate_once(
                    server,
                    request_id,
                    attempt=0,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                    image_data=image_data,
                    video_data=video_data,
                    audio_data=audio_data,
                    mm_processor_kwargs=mm_processor_kwargs,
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

        excluded_addresses: set[str] = set()
        for attempt in range(policy.max_retries + 1):
            acquire_kwargs: dict[str, Any] = {
                "prompt_ids": prompt_ids,
                "sampling_params": sampling_params,
                "image_data": image_data,
                "video_data": video_data,
                "audio_data": audio_data,
                "mm_processor_kwargs": mm_processor_kwargs,
                **kwargs,
            }
            if (
                policy.prefer_healthy_replica
                and excluded_addresses
                and self._acquire_override_accepts_exclude_addresses()
            ):
                acquire_kwargs["exclude_addresses"] = frozenset(excluded_addresses)
            server_id, server = await self._acquire_server(request_id, **acquire_kwargs)
            retry_error_class: Optional[str] = None
            try:
                output = await self._generate_once(
                    server,
                    request_id,
                    attempt=attempt,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                    image_data=image_data,
                    video_data=video_data,
                    audio_data=audio_data,
                    mm_processor_kwargs=mm_processor_kwargs,
                    **kwargs,
                )
                global_steps = output.extra_fields.get("global_steps")
                output.extra_fields.setdefault("min_global_steps", global_steps)
                output.extra_fields.setdefault("max_global_steps", global_steps)
                return output
            except Exception as exc:
                if not is_transient_request_error(exc):
                    raise
                retry_error_class = classify_transient_error(exc)
                self._report_transient_failure(
                    server_id,
                    retry_error_class,
                    request_id=request_id,
                    server_identity=get_server_identity(server),
                )
                if attempt >= policy.max_retries:
                    logger.warning(
                        "Level 0 request retry exhausted for %s on %s after %d attempt(s) (%s)",
                        request_id,
                        server_id,
                        attempt + 1,
                        retry_error_class,
                    )
                    raise
            finally:
                # Always release before sleeping for exponential backoff or propagating.
                self._release_server(
                    server_id,
                    request_id=request_id,
                )

            excluded_addresses.add(server_id)
            backoff_s = policy.backoff_for_retry(attempt + 1)
            logger.warning(
                "Level 0 transient failure for %s on %s (%s); retry %d/%d in %.2fs",
                request_id,
                server_id,
                retry_error_class,
                attempt + 1,
                policy.max_retries,
                backoff_s,
            )
            if backoff_s > 0:
                await asyncio.sleep(backoff_s)
        raise RuntimeError(f"Unreachable retry state for request {request_id}")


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

            # carry the initial prefill's prefix-cache hit count forward
            if num_cached_tokens is None:
                num_cached_tokens = output.extra_fields.get("num_cached_tokens")

            # update model weights version (only when this attempt generated tokens,
            # and keep min/max monotonic across retries that may hit an older replica)
            global_steps = output.extra_fields.get("global_steps", None)
            if global_steps is not None and len(output.token_ids) > 0:
                min_global_steps = global_steps if min_global_steps is None else min(min_global_steps, global_steps)
                max_global_steps = global_steps if max_global_steps is None else max(max_global_steps, global_steps)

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

    _transient_failure_tracker: Optional[TransientFailureTracker] = None
    _transient_escalation_callback: Optional[Callable[[TransientFailureEscalation], Any]] = None
    _acquire_takes_exclude_addresses: Optional[bool] = None
    _tracked_server_handles: Optional[dict[str, Any]] = None
    _tracker_server_identities: Optional[dict[str, str]] = None

    def __init__(
        self,
        config: DictConfig,
        load_balancer_cls: type | None = None,
        router_config: dict | None = None,
        transient_escalation_callback: Optional[Callable[[TransientFailureEscalation], Any]] = None,
    ):
        self.config = config
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self._load_balancer_cls = load_balancer_cls
        self._router_config = router_config
        self._transient_escalation_callback = transient_escalation_callback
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
        self._tracked_server_handles = {}
        self._tracker_server_identities = {}
        self._init_transient_failure_tracker()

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

    def _server_handles_map(self) -> dict[str, Any]:
        handles = getattr(self, "_tracked_server_handles", None)
        if handles is None:
            handles = {}
            self._tracked_server_handles = handles
        return handles

    def _tracker_identities_map(self) -> dict[str, str]:
        identities = getattr(self, "_tracker_server_identities", None)
        if identities is None:
            identities = {}
            self._tracker_server_identities = identities
        return identities

    def _unresolved_add_candidates_map(self) -> dict[str, Any]:
        unresolved = getattr(self, "_unresolved_add_candidates", None)
        if unresolved is None:
            unresolved = {}
            self._unresolved_add_candidates = unresolved
        return unresolved

    def _ambiguous_server_ids_set(self) -> set[str]:
        ambiguous = getattr(self, "_ambiguous_server_ids", None)
        if ambiguous is None:
            ambiguous = set()
            self._ambiguous_server_ids = ambiguous
        return ambiguous

    def _known_active_or_uncertain_server_ids(self) -> set[str]:
        """Return server IDs currently tracked as active, ambiguous, or unresolved."""
        return (
            set(self._server_handles_map())
            | set(self._ambiguous_server_ids_set())
            | set(self._unresolved_add_candidates_map())
        )

    def _get_routed_server_ids(self) -> Optional[set[str]]:
        lb = getattr(self, "global_load_balancer", None)
        get_all = getattr(lb, "get_all_servers", None)
        if not callable(get_all):
            return None
        try:
            return set(get_all())
        except Exception as inspect_error:
            logger.warning("Failed to query routed servers from load balancer: %s", inspect_error)
            return None

    def _reconcile_registered_servers(self, servers: dict[str, "ray.actor.ActorHandle"]) -> None:
        """Update handle/identity tracking for routed servers, retiring changed identities."""
        handles = self._server_handles_map()
        identities = self._tracker_identities_map()
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        tracker = self._transient_failure_tracker
        for sid, handle in servers.items():
            new_id = get_server_identity(handle)
            prev_id = identities.get(sid)
            if prev_id is None and sid in handles:
                prev_id = get_server_identity(handles[sid])
            if tracker is not None and prev_id is not None and prev_id != new_id:
                tracker.retire(sid)
            handles[sid] = handle
            identities[sid] = new_id
            unresolved.pop(sid, None)
            ambiguous.discard(sid)

    def _handle_failed_already_routed_adds(
        self,
        already_routed: dict[str, "ray.actor.ActorHandle"],
        *,
        routed_after: Any = _UNSET,
        known_active_before: Optional[dict[str, bool]] = None,
    ) -> None:
        """Fence pre-existing routes after a failed add without removing them."""
        handles = self._server_handles_map()
        identities = self._tracker_identities_map()
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        tracker = self._transient_failure_tracker
        resolved_routed_after = self._get_routed_server_ids() if routed_after is _UNSET else routed_after
        for addr, candidate_handle in already_routed.items():
            if resolved_routed_after is not None and addr not in resolved_routed_after:
                handles.pop(addr, None)
                unresolved.pop(addr, None)
                ambiguous.discard(addr)
                if known_active_before is None or known_active_before.get(addr, True):
                    identities.pop(addr, None)
                    if tracker is not None:
                        tracker.retire(addr)
                continue
            confirmed_handle = handles.get(addr)
            if (
                confirmed_handle is not None
                and addr not in unresolved
                and addr not in ambiguous
                and get_server_identity(confirmed_handle) == get_server_identity(candidate_handle)
            ):
                continue
            if addr not in identities and confirmed_handle is not None:
                identities[addr] = get_server_identity(confirmed_handle)
            unresolved.pop(addr, None)
            handles.pop(addr, None)
            ambiguous.add(addr)

    def _register_servers_in_balancer(
        self,
        servers: dict[str, "ray.actor.ActorHandle"],
        *,
        rollback_missing: bool = True,
        handle_already_routed_on_error: bool = True,
        pre_routed_ids: Any = _UNSET,
        context_label: str = "registration",
    ) -> Any:
        """Register servers in the balancer using a shallow copy, then reconcile tracking."""
        planned_servers = dict(servers)
        resolved_pre_routed = self._get_routed_server_ids() if pre_routed_ids is _UNSET else pre_routed_ids
        if resolved_pre_routed is None:
            active_or_uncertain = self._known_active_or_uncertain_server_ids()
            initially_missing: dict[str, ray.actor.ActorHandle] = {}
            already_routed = dict(planned_servers)
            known_active_before = {addr: addr in active_or_uncertain for addr in planned_servers}
        else:
            initially_missing = {
                addr: handle for addr, handle in planned_servers.items() if addr not in resolved_pre_routed
            }
            already_routed = {addr: handle for addr, handle in planned_servers.items() if addr in resolved_pre_routed}
            known_active_before = {addr: addr in resolved_pre_routed for addr in planned_servers}
        try:
            result = self.global_load_balancer.add_servers(dict(planned_servers))
        except BaseException:
            if initially_missing and rollback_missing:
                self._rollback_added_servers(initially_missing, context_label=context_label)
            if already_routed and handle_already_routed_on_error:
                self._handle_failed_already_routed_adds(
                    already_routed,
                    known_active_before=known_active_before,
                )
            raise
        self._reconcile_registered_servers(planned_servers)
        return result

    def _reconcile_failed_pool_registration(
        self,
        *,
        planned_servers: dict[str, "ray.actor.ActorHandle"],
        unwind_failed: bool = False,
    ) -> None:
        """Reconcile ambiguity and absent-route cleanup after a failed pool registration."""
        handles = self._server_handles_map()
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        routed_post = self._get_routed_server_ids()
        if routed_post is None and not unwind_failed:
            routed_post = set()
        for addr in planned_servers:
            handles.pop(addr, None)
            unresolved.pop(addr, None)
            if routed_post is not None and addr not in routed_post:
                ambiguous.discard(addr)
            else:
                ambiguous.add(addr)

    def _rollback_added_servers(
        self,
        planned_missing: dict[str, "ray.actor.ActorHandle"],
        *,
        context_label: str,
    ) -> None:
        """Best-effort unwind of newly added servers after a failed add via public APIs."""
        lb = self.global_load_balancer
        handles = self._server_handles_map()
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        routed_after = self._get_routed_server_ids()
        if routed_after is None:
            routed_after = set(planned_missing)

        to_rollback = [addr for addr in planned_missing if addr in routed_after]
        rollback_failed = False
        if to_rollback:
            try:
                lb.remove_servers(list(to_rollback))
            except Exception as unwind_error:
                rollback_failed = True
                logger.warning(
                    "Failed to roll back partially added servers for %s: %s",
                    context_label,
                    unwind_error,
                )

        routed_post = self._get_routed_server_ids()
        if routed_post is None:
            routed_post = set(to_rollback) if rollback_failed else set()

        for addr, candidate_handle in planned_missing.items():
            ambiguous.discard(addr)
            handles.pop(addr, None)
            if addr in routed_post:
                unresolved[addr] = candidate_handle
            else:
                unresolved.pop(addr, None)

    def _reconcile_unresolved_pool_servers(
        self,
        pool_servers: dict[str, "ray.actor.ActorHandle"],
        *,
        routed_ids: set[str],
    ) -> None:
        """Reconcile pool servers left routed after a previous failed add rollback."""
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        to_reconcile = {
            addr: handle
            for addr, handle in pool_servers.items()
            if addr in routed_ids
            and addr not in ambiguous
            and addr in unresolved
            and get_server_identity(unresolved[addr]) == get_server_identity(handle)
        }
        if to_reconcile:
            self._reconcile_registered_servers(to_reconcile)

    @staticmethod
    def _require_callable_acquire_server(balancer: Any) -> Callable[..., Any]:
        acquire_fn = getattr(balancer, "acquire_server", None)
        if acquire_fn is None or not callable(acquire_fn):
            raise TypeError(f"{type(balancer).__name__} must implement callable acquire_server().")
        return acquire_fn

    @classmethod
    def _balancer_accepts_exclude_addresses(cls, balancer: Any) -> bool:
        acquire_fn = cls._require_callable_acquire_server(balancer)
        return callable_accepts_kwarg(acquire_fn, "exclude_addresses")

    def _init_transient_failure_tracker(self) -> None:
        ft_cfg = getattr(self.rollout_config, "fault_tolerance", None)
        retry_cfg = getattr(ft_cfg, "request_retry", None)
        policy = RequestRetryPolicy.from_config(retry_cfg)
        if policy is None:
            self._transient_failure_tracker = None
            return
        self._transient_failure_tracker = TransientFailureTracker(
            window_s=policy.escalation_window_s,
            escalation_threshold=policy.escalation_threshold,
            escalation_cooldown_s=policy.escalation_cooldown_s,
            on_escalation=self._handle_transient_failure_escalation,
        )

    def _handle_transient_failure_escalation(self, escalation: TransientFailureEscalation) -> Any:
        identity_suffix = f", identity={escalation.server_identity}" if escalation.server_identity else ""
        logger.warning(
            "Escalating replica %s after %d transient failures in %.1fs (last_error=%s%s)",
            escalation.server_id,
            escalation.failure_count,
            escalation.window_s,
            escalation.last_error_class,
            identity_suffix,
        )
        if self._transient_escalation_callback is not None:
            return self._transient_escalation_callback(escalation)
        return None

    def set_transient_escalation_callback(
        self,
        callback: Optional[Callable[[TransientFailureEscalation], Any]],
    ) -> None:
        """Register or clear the callback fired when a replica crosses the escalation threshold."""
        self._transient_escalation_callback = callback

    async def _init_global_load_balancer(self) -> None:
        """Host the load balancer as a plain object inside this actor."""
        from verl.workers.rollout.router import create_embedded_load_balancer

        self.global_load_balancer = create_embedded_load_balancer(
            servers={},
            router_config=self._router_config,
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
            load_balancer_cls=self._load_balancer_cls,
        )
        if getattr(self, "_transient_failure_tracker", None) is not None:
            # Validate callability during setup without eager inspect.signature.
            self._require_callable_acquire_server(self.global_load_balancer)
        self._release_takes_request_id = "request_id" in self.global_load_balancer.require_release_fields()
        self._acquire_takes_exclude_addresses = None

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
        planned_servers = dict(zip(pool.server_addresses, pool.server_handles, strict=True))
        pre_routed_ids = self._get_routed_server_ids()
        if pre_routed_ids is not None:
            handles = self._server_handles_map()
            ambiguous = self._ambiguous_server_ids_set()
            unresolved = self._unresolved_add_candidates_map()
            for addr in planned_servers:
                if addr not in pre_routed_ids and addr not in handles:
                    ambiguous.discard(addr)
                    unresolved.pop(addr, None)
        active_or_uncertain = self._known_active_or_uncertain_server_ids()
        colliding = sorted(
            addr
            for addr in planned_servers
            if (pre_routed_ids is not None and addr in pre_routed_ids) or addr in active_or_uncertain
        )
        if colliding:
            raise ValueError(f"Cannot register pool: endpoint(s) {colliding} already active or unresolved")
        try:
            self._register_servers_in_balancer(
                planned_servers,
                rollback_missing=False,
                handle_already_routed_on_error=False,
                pre_routed_ids=pre_routed_ids,
                context_label=f"pool {name!r}",
            )
        except BaseException:
            # The balancer, typically a plugin, may have routed part of the servers before
            # raising. Unwind all verified-non-colliding planned endpoints and surface the error.
            unwind_failed = False
            if planned_servers:
                try:
                    self.global_load_balancer.remove_servers(list(planned_servers))
                except Exception as unwind_error:
                    unwind_failed = True
                    logger.warning(
                        "Failed to take the servers of pool %r back out of the load balancer: %s", name, unwind_error
                    )
            self._reconcile_failed_pool_registration(
                planned_servers=planned_servers,
                unwind_failed=unwind_failed,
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
            pool_servers = dict(zip(pool.server_addresses, pool.server_handles, strict=True))
            routed = set(self.global_load_balancer.get_all_servers())
            planned_missing = {address: handle for address, handle in pool_servers.items() if address not in routed}
            if planned_missing:
                self._register_servers_in_balancer(
                    planned_missing,
                    pre_routed_ids=routed,
                    context_label=f"pool {name!r}",
                )
            self._reconcile_unresolved_pool_servers(pool_servers, routed_ids=routed)
            if clear_sticky_cache:
                self.global_load_balancer.clear_sticky_cache()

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
            planned_ids = list(pool.server_addresses)
            self.global_load_balancer.remove_servers(list(planned_ids))
            routed_after = self._get_routed_server_ids()
            if routed_after is None:
                routed_after = set()
            handles = self._server_handles_map()
            identities = self._tracker_identities_map()
            unresolved = self._unresolved_add_candidates_map()
            ambiguous = self._ambiguous_server_ids_set()
            for sid in planned_ids:
                if sid not in identities and sid in handles:
                    identities[sid] = get_server_identity(handles[sid])
                handles.pop(sid, None)
                if sid not in routed_after:
                    unresolved.pop(sid, None)
                    ambiguous.discard(sid)
            await asyncio.gather(*[replica.abort_all_requests(reject_request=True) for replica in pool.replicas])
            await finish_replicas_after_drain(pool.replicas, "sleep_engines")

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

    async def supports_exclude_addresses(self) -> bool:
        """Whether the embedded load balancer accepts ``exclude_addresses`` as a keyword."""
        if self._acquire_takes_exclude_addresses is None:
            self._acquire_takes_exclude_addresses = self._balancer_accepts_exclude_addresses(self.global_load_balancer)
        return bool(self._acquire_takes_exclude_addresses)

    async def acquire_server(self, request_id: str, **extra) -> tuple[str, "ray.actor.ActorHandle"]:
        """Sticky-session + least-inflight acquire: returns ``(server_id, handle)``."""
        acquire_fn = self._require_callable_acquire_server(self.global_load_balancer)
        exclude_addresses = extra.pop("exclude_addresses", None)
        if exclude_addresses and await self.supports_exclude_addresses():
            server_id, server_handle = acquire_fn(
                request_id,
                exclude_addresses=frozenset(exclude_addresses),
                **extra,
            )
        else:
            server_id, server_handle = acquire_fn(request_id, **extra)
        if server_id in self._ambiguous_server_ids_set() and server_handle is not None:
            self._reconcile_registered_servers({server_id: server_handle})
        return server_id, server_handle

    async def report_transient_failure(
        self,
        server_id: str,
        error_class: str,
        request_id: str | None = None,
        server_identity: str | None = None,
    ) -> Optional[TransientFailureEscalation]:
        """Record a passively reported Level 0 transient failure for an active ``server_id``."""
        if self._transient_failure_tracker is None:
            return None
        lb = getattr(self, "global_load_balancer", None)
        if lb is not None and server_id not in lb.get_all_servers():
            self._transient_failure_tracker.record_ignored_unregistered()
            return None
        if server_id in self._unresolved_add_candidates_map() or server_id in self._ambiguous_server_ids_set():
            self._transient_failure_tracker.record_ignored_stale()
            return None
        current_handle = self._server_handles_map().get(server_id)
        tracked_identity = self._tracker_identities_map().get(server_id)
        expected_identity: Optional[str] = None
        if current_handle is not None:
            resolved_identity = get_server_identity(current_handle)
            if tracked_identity is not None and tracked_identity != resolved_identity:
                self._transient_failure_tracker.record_ignored_stale()
                return None
            if server_identity is not None and resolved_identity != server_identity:
                self._transient_failure_tracker.record_ignored_stale()
                return None
            expected_identity = resolved_identity
        elif server_identity is not None or tracked_identity is not None:
            self._transient_failure_tracker.record_ignored_stale()
            return None
        return self._transient_failure_tracker.record_failure(
            server_id,
            error_class,
            server_identity=expected_identity,
        )

    async def get_transient_failure_status(self) -> dict[str, Any]:
        """Return per-replica transient failure tracking state."""
        if self._transient_failure_tracker is None:
            return {
                "enabled": False,
                "replicas": {},
                "total_escalations": {},
                "archived_escalations": 0,
                "dropped_escalations": 0,
                "pending_callbacks": 0,
                "ignored_unregistered_reports": 0,
                "ignored_stale_reports": 0,
            }
        return self._transient_failure_tracker.get_status()

    async def release_server(self, server_id: str, request_id: str | None = None) -> None:
        """Release a server after a request completes."""
        # Forward request_id only when the strategy declares it: legacy
        # release_server(self, server_id) signatures must keep working.
        if self._release_takes_request_id:
            return self.global_load_balancer.release_server(server_id, request_id=request_id)
        return self.global_load_balancer.release_server(server_id)

    async def require_acquire_fields(self) -> list[str]:
        """Acquire-time ``generate()`` kwargs this router consumes."""
        return self.global_load_balancer.require_acquire_fields()

    async def require_release_fields(self) -> list[str]:
        """Release-time identity fields this router consumes."""
        return self.global_load_balancer.require_release_fields()

    async def add_servers(self, servers: dict[str, "ray.actor.ActorHandle"]) -> None:
        """Bulk-add servers to the embedded load balancer pool."""
        return self._register_servers_in_balancer(servers)

    async def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the embedded load balancer pool."""
        planned_ids = list(server_ids)
        handles = self._server_handles_map()
        identities = self._tracker_identities_map()
        unresolved = self._unresolved_add_candidates_map()
        ambiguous = self._ambiguous_server_ids_set()
        tracker = self._transient_failure_tracker
        try:
            result = self.global_load_balancer.remove_servers(list(planned_ids))
        except BaseException:
            routed_after = self._get_routed_server_ids()
            if routed_after is not None:
                for sid in planned_ids:
                    if sid not in routed_after:
                        handles.pop(sid, None)
                        identities.pop(sid, None)
                        unresolved.pop(sid, None)
                        ambiguous.discard(sid)
                        if tracker is not None:
                            tracker.retire(sid)
            raise
        for sid in planned_ids:
            handles.pop(sid, None)
            identities.pop(sid, None)
            unresolved.pop(sid, None)
            ambiguous.discard(sid)
            if tracker is not None:
                tracker.retire(sid)
        return result

    async def clear_sticky_cache(self) -> dict:
        """Clear sticky-session state to force request redistribution."""
        return self.global_load_balancer.clear_sticky_cache()

    async def get_total_inflight(self) -> int:
        """Total in-flight requests across registered servers."""
        return self.global_load_balancer.get_total_inflight()

    async def get_all_servers(self) -> list[str]:
        """List all active server IDs."""
        return self.global_load_balancer.get_all_servers()

    async def get_status(self) -> dict:
        """Current load balancer state for debugging."""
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
