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
import logging
import os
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
from verl.workers.rollout.pd_transport import (
    PDTransport,
    continue_pd_server_groups,
    pause_pd_server_groups,
    pd_session_index_for_request,
    publish_pd_server_version,
    separated_pd_enabled,
)
from verl.workers.rollout.replica import (
    RolloutPoolTargets,
    RolloutReplica,
    TokenOutput,
    collect_rollout_pool_targets,
    finish_replicas_after_drain,
    get_rollout_replica_class,
)
from verl.workers.rollout.router import GlobalRequestLoadBalancer, load_router_config  # noqa: F401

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
        pd_endpoints: Optional[dict[str, list[Any]]] = None,
        **kwargs,
    ):
        """Initialize the LLMServerClient.

        Args:
            config (DictConfig): whole config for main entrypoint.
            load_balancer_handle (ray.actor.ActorHandle): the LLMServerManager
                actor handle (hosts the load balancer). Optional; subclasses
                that manage server routing externally can pass None.
            pd_endpoints: Separated PD only: ``{"prefill": [PDEndpoint, ...],
                "decode": [PDEndpoint, ...]}``. When unset the client asks the
                manager actor for the current endpoints on first use.
        """
        self.config = config
        self._load_balancer = load_balancer_handle
        self._pd_endpoints = pd_endpoints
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
        if separated_pd_enabled(self.config.actor_rollout_ref.rollout):
            return await self._generate_separated_pd(
                request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )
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

    async def _get_pd_endpoints(self) -> Optional[dict[str, list[Any]]]:
        if self._pd_endpoints is None and self._load_balancer is not None:
            self._pd_endpoints = await self._load_balancer.get_pd_endpoints.remote()
        return self._pd_endpoints

    async def _generate_separated_pd(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput:
        """One generation as a client-orchestrated P -> D pair (``deployment='separated'``).

        The load balancer is bypassed: the manager hands out the prefill and decode
        endpoint groups, and the transport pins one session to one P/D pair. The policy
        version is read from a prefill server (published while both groups are paused);
        a stale version marker (the weights moved on while the segment was pinned) is
        returned as an aborted output with ``pd_stale`` set, so the fully-async client's
        retry loop re-enters this method and re-reads the version.
        """
        endpoints = await self._get_pd_endpoints()
        if not endpoints or not endpoints.get("prefill") or not endpoints.get("decode"):
            raise RuntimeError(
                "separated PD generation requires the manager to provide prefill and decode endpoints"
            )
        prefill_endpoints = endpoints["prefill"]
        version = None
        first_handle = prefill_endpoints[0].handle
        if first_handle is not None:
            state = await first_handle.pd_get_state.remote()
            version = state.get("policy_version")
        transport = PDTransport(prefill=prefill_endpoints, decode=endpoints["decode"])
        disagg = self.config.actor_rollout_ref.rollout.disaggregation
        timeout = float(getattr(disagg, "request_timeout_s", 1800.0))
        priority = kwargs.pop("priority", 0)
        kwargs.pop("mm_processor_output", None)
        output = await transport.generate(
            session_id=request_id,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            session_index=pd_session_index_for_request(request_id),
            policy_version=version,
            timeout=timeout,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            priority=priority,
        )
        global_steps = output.extra_fields.get("global_steps")
        output.extra_fields.setdefault("min_global_steps", global_steps)
        output.extra_fields.setdefault("max_global_steps", global_steps)
        return output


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

        # for recipe to change
        if not hasattr(self, "rollout_replica_class"):
            self.rollout_replica_class = get_rollout_replica_class(
                self.rollout_config.name,
                disaggregation_enabled=self.rollout_config.disaggregation.enabled,
                deployment=getattr(self.rollout_config.disaggregation, "deployment", "replica"),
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

    @staticmethod
    def _plan_separated_pd_replicas(rollout_config) -> tuple[int, list[str]]:
        """Replica count and per-replica role of a separated PD pool, sized to the GPU budget.

        Every prefill/decode engine is one replica holding exactly ``role_tp`` GPUs, so
        the pool must provide exactly ``prefill_replicas * prefill_tp + decode_replicas *
        decode_tp`` GPUs.
        """
        disagg = rollout_config.disaggregation
        prefill_tp = rollout_config.tensor_model_parallel_size
        # Inline decode_tp default: OmegaConf/Ray serialization drops dataclass methods.
        decode_tp = (
            disagg.decode_tensor_model_parallel_size
            if disagg.decode_tensor_model_parallel_size is not None
            else prefill_tp
        )
        total_gpus = rollout_config.n_gpus_per_node * rollout_config.nnodes
        needed = disagg.prefill_replicas * prefill_tp + disagg.decode_replicas * decode_tp
        if needed != total_gpus:
            raise ValueError(
                f"separated PD needs exactly {needed} GPUs (prefill {disagg.prefill_replicas}x{prefill_tp} + "
                f"decode {disagg.decode_replicas}x{decode_tp}), but the pool config provides {total_gpus}"
            )
        roles = ["prefill"] * disagg.prefill_replicas + ["decode"] * disagg.decode_replicas
        return len(roles), roles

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
        try:
            self.global_load_balancer.add_servers(dict(zip(pool.server_addresses, pool.server_handles, strict=True)))
        except BaseException:
            # The balancer, typically a plugin, may have routed part of the servers before
            # raising. The balancer's error is the one the caller sees.
            try:
                self.global_load_balancer.remove_servers(pool.server_addresses)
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
            return (
                rollout_config.name,
                getattr(disaggregation, "enabled", False),
                getattr(disaggregation, "deployment", "replica"),
            )

        pool_engine = engine_of(pool_rollout_config)
        manager_engine = engine_of(manager_rollout_config)
        if pool_engine != manager_engine:
            raise ValueError(
                "The standalone pool config must launch the same kind of replica as its manager: it has "
                f"rollout.name={pool_engine[0]!r}, disaggregation.enabled={pool_engine[1]!r}, "
                f"disaggregation.deployment={pool_engine[2]!r}, but the manager "
                f"launches rollout.name={manager_engine[0]!r}, disaggregation.enabled={manager_engine[1]!r}, "
                f"disaggregation.deployment={manager_engine[2]!r}. "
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
            disagg = getattr(rollout_config, "disaggregation", None)
            if (
                disagg is not None
                and getattr(disagg, "enabled", False)
                and getattr(disagg, "deployment", "replica") == "separated"
            ):
                raise NotImplementedError(
                    "rollout.disaggregation.deployment='separated' has no hybrid pool: "
                    "its prefill/decode engines are standalone replicas on dedicated cards"
                )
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
            separated_roles: list[str] | None = None
            if separated_pd_enabled(rollout_config):
                num_replicas, separated_roles = self._plan_separated_pd_replicas(rollout_config)
            else:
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
            if separated_roles is None:
                replicas = [
                    self.rollout_replica_class(
                        replica_rank=rank,
                        config=rollout_config,
                        model_config=model_config,
                        gpus_per_node=rollout_config.n_gpus_per_node,
                    )
                    for rank in range(first_rank, first_rank + num_replicas)
                ]
            else:
                # One single-role engine per replica: prefill replicas first, then decode.
                replicas = [
                    self.rollout_replica_class(
                        replica_rank=first_rank + offset,
                        config=rollout_config,
                        model_config=model_config,
                        gpus_per_node=rollout_config.n_gpus_per_node,
                        role=role,
                    )
                    for offset, role in enumerate(separated_roles)
                ]
            self._reserved_ranks[self.STANDALONE_POOL] = range(first_rank, first_rank + num_replicas)

        try:
            for replica in replicas:
                await replica.prepare_standalone()
            if separated_roles is None:
                await self._launch_all([replica.launch_servers() for replica in replicas])
            else:
                # Launch one engine at a time: on Ascend the port reservation only probes
                # free ranges and releases them before the engine binds, so concurrent
                # launches on one node could otherwise pick overlapping port blocks.
                for replica in replicas:
                    await replica.launch_servers()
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
            routed = set(self.global_load_balancer.get_all_servers())
            missing = {
                address: handle
                for address, handle in zip(pool.server_addresses, pool.server_handles, strict=True)
                if address not in routed
            }
            if missing:
                self.global_load_balancer.add_servers(missing)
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
            self.global_load_balancer.remove_servers(pool.server_addresses)
            await asyncio.gather(*[replica.abort_all_requests(reject_request=True) for replica in pool.replicas])
            await finish_replicas_after_drain(pool.replicas, "sleep_engines")

    async def _call_pool(self, name: str, method: str, **kwargs) -> None:
        """Run an async replica method on every replica of a pool."""
        await asyncio.gather(*[getattr(replica, method)(**kwargs) for replica in self._pool(name).replicas])

    def _separated_pd_role_replicas(self, name: str):
        """``(prefill_replicas, decode_replicas)`` for a separated PD pool, else ``None``."""
        pool = self._pool(name)
        separated = [r for r in pool.replicas if hasattr(r, "get_pd_role_handles")]
        if not separated:
            return None
        if len(separated) != len(pool.replicas):
            raise RuntimeError("cannot mix separated PD replicas with ordinary replicas in one pool")
        prefill = [r for r in separated if r.get_pd_role_handles("prefill")]
        decode = [r for r in separated if r.get_pd_role_handles("decode")]
        if not prefill or not decode:
            raise RuntimeError("separated PD pool has an empty prefill or decode group")
        return prefill, decode

    async def sleep_pool(self, name: str) -> None:
        """Sleep the engines of a pool: free weight and KV cache device memory."""
        groups = self._separated_pd_role_replicas(name)
        if groups is not None:
            prefill, decode = groups
            await finish_replicas_after_drain(decode, "sleep_engines")
            await finish_replicas_after_drain(prefill, "sleep_engines")
            return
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
        groups = self._separated_pd_role_replicas(name)
        if groups is not None:
            prefill, decode = groups
            await finish_replicas_after_drain(decode, "release_kv_cache_engines")
            await finish_replicas_after_drain(prefill, "release_kv_cache_engines")
            return
        await finish_replicas_after_drain(self._pool(name).replicas, "release_kv_cache_engines")

    async def resume_kv_cache_pool(self, name: str) -> None:
        """Restore the KV cache memory of a pool after a weight sync."""
        groups = self._separated_pd_role_replicas(name)
        if groups is not None:
            prefill, decode = groups
            await asyncio.gather(*[replica.resume_kv_cache() for replica in prefill])
            await asyncio.gather(*[replica.resume_kv_cache() for replica in decode])
            return
        await self._call_pool(name, "resume_kv_cache")

    async def pause_pd_pool(self, name: str, timeout: Optional[float] = None) -> bool:
        """Pause a separated PD pool for a weight update (freeze P, drain P, quiesce D).

        Returns ``False`` for an ordinary (non-separated) pool so callers can keep
        their abort/resume path unchanged.
        """
        groups = self._separated_pd_role_replicas(name)
        if groups is None:
            return False
        prefill, decode = groups
        if timeout is None:
            timeout = float(getattr(prefill[0].config.disaggregation, "quiesce_timeout_s", 300.0))
        prefill_handles = [h for r in prefill for h in r.get_pd_role_handles("prefill")]
        decode_handles = [h for r in decode for h in r.get_pd_role_handles("decode")]
        await pause_pd_server_groups(prefill_handles, decode_handles, timeout)
        return True

    async def publish_pd_policy_version_pool(self, name: str, version: Optional[int]) -> bool:
        """Publish the weight version on a paused separated PD pool."""
        groups = self._separated_pd_role_replicas(name)
        if groups is None:
            return False
        prefill, decode = groups
        prefill_handles = [h for r in prefill for h in r.get_pd_role_handles("prefill")]
        decode_handles = [h for r in decode for h in r.get_pd_role_handles("decode")]
        await publish_pd_server_version(prefill_handles, decode_handles, version)
        return True

    async def continue_pd_pool(self, name: str) -> bool:
        """Reopen a paused separated PD pool (decode first, then prefill)."""
        groups = self._separated_pd_role_replicas(name)
        if groups is None:
            return False
        prefill, decode = groups
        prefill_handles = [h for r in prefill for h in r.get_pd_role_handles("prefill")]
        decode_handles = [h for r in decode for h in r.get_pd_role_handles("decode")]
        await continue_pd_server_groups(prefill_handles, decode_handles)
        return True

    async def get_pd_endpoints(self) -> dict[str, list[Any]]:
        """Separated PD endpoint groups across the manager's pools (empty when not separated)."""
        endpoints = [
            endpoint
            for pool in self._pools.values()
            for replica in pool.replicas
            if hasattr(replica, "get_pd_endpoints")
            for endpoint in replica.get_pd_endpoints()
        ]
        if not endpoints:
            return {}
        return {
            "prefill": [endpoint for endpoint in endpoints if endpoint.role == "prefill"],
            "decode": [endpoint for endpoint in endpoints if endpoint.role == "decode"],
        }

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
        return self.global_load_balancer.acquire_server(request_id, **extra)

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
        return self.global_load_balancer.add_servers(servers)

    async def remove_servers(self, server_ids: list[str]) -> None:
        """Bulk-remove servers from the embedded load balancer pool."""
        return self.global_load_balancer.remove_servers(server_ids)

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
