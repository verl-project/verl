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
"""Client-side transport and control plane for separated (cross-card) PD disaggregation.

With ``rollout.disaggregation.deployment="separated"`` every prefill/decode engine is
its own rollout replica on its own cards. One generation is orchestrated by the client
as two explicit hops: a prefill leg that materializes KV on the P engine and a decode
leg that pulls that KV on the D engine. Weight updates pause both server groups in a
fixed order (freeze P -> drain P while interrupting D -> quiesce D), publish the new
policy version while still paused, and only then reopen admission.
"""

import asyncio
import logging
import time
import zlib
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

__all__ = [
    "PDEndpoint",
    "PDGenerationPlan",
    "PDTransport",
    "build_pd_decode_kv_params",
    "continue_pd_server_groups",
    "pause_pd_server_groups",
    "pd_session_index_for_request",
    "publish_pd_server_version",
    "separated_pd_enabled",
]

_DEFAULT_REQUEST_TIMEOUT_S = 1800.0


def separated_pd_enabled(rollout_config) -> bool:
    """True when ``rollout.disaggregation`` opts into the separated deployment."""
    if rollout_config is None:
        return False
    disaggregation = getattr(rollout_config, "disaggregation", rollout_config)
    if not bool(getattr(disaggregation, "enabled", False)):
        return False
    return getattr(disaggregation, "deployment", "replica") == "separated"


def pd_session_index_for_request(request_id) -> int:
    """Stable session index for sticky P/D placement across the turns of one session."""
    return zlib.crc32(str(request_id).encode("utf-8")) & 0xFFFFFFFF


@dataclass(frozen=True)
class PDEndpoint:
    """One single-role engine exposed to the client transport."""

    address: str
    handle: Any = None
    tp_size: int = 1
    engine_id: Optional[str] = None
    side_channel_host: Optional[str] = None
    side_channel_port: Optional[int] = None
    kv_connector: Optional[str] = None
    role: Optional[str] = None


@dataclass(frozen=True)
class PDGenerationPlan:
    """The P/D endpoint pair one request (segment) is pinned to."""

    prefill: PDEndpoint
    decode: PDEndpoint


def _build_mooncake_decode_kv_params(
    prefill_kv_params: Optional[dict[str, Any]],
    *,
    remote_engine_id: str,
    remote_bootstrap_addr: str,
    transfer_id: str,
) -> dict[str, Any]:
    """Build decode-side Mooncake params from the completed prefill leg."""
    params = dict(prefill_kv_params or {})
    params.setdefault("remote_engine_id", remote_engine_id)
    params.setdefault("remote_bootstrap_addr", remote_bootstrap_addr)
    params.setdefault("transfer_id", transfer_id)

    # A prefill request that stops before producing transferable blocks (for example
    # because its first sampled token is EOS) returns no remote_block_ids. Advertising
    # a remote prefill then makes the Mooncake scheduler assert; fall back to decoding
    # the prompt locally on the decode engine instead.
    blocks = params.get("remote_block_ids") or ()
    if any(bool(block) if isinstance(block, list | tuple) else True for block in blocks):
        params["do_remote_prefill"] = True
        params["do_remote_decode"] = False
    else:
        logger.warning(
            "Mooncake prefill returned no remote blocks; decoding the prompt locally (engine_id=%s, transfer_id=%s)",
            remote_engine_id,
            transfer_id,
        )
        params["do_remote_prefill"] = False
        params["do_remote_decode"] = False
    return params


def build_pd_decode_kv_params(prefill_out, plan: PDGenerationPlan, connector: Optional[str], transfer_id: str) -> dict:
    """Assemble the decode leg's kv_transfer_params from the prefill leg's result."""
    prefill_kv_params = prefill_out.extra_fields.get("kv_transfer_params")
    endpoint = plan.prefill
    if connector == "MooncakeConnector":
        # GPU Mooncake: the D engine needs P's engine id and bootstrap endpoint.
        if not (endpoint.engine_id and endpoint.side_channel_host and endpoint.side_channel_port):
            raise RuntimeError("MooncakeConnector requires the prefill endpoint's engine id and side-channel address")
        return {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_engine_id": endpoint.engine_id,
            "remote_bootstrap_addr": f"http://{endpoint.side_channel_host}:{endpoint.side_channel_port}",
            "transfer_id": transfer_id,
        }
    if connector in ("MooncakeConnectorV1", "MooncakeConnectorV2"):
        engine_id = endpoint.engine_id or (prefill_kv_params or {}).get("remote_engine_id")
        bootstrap_addr = (prefill_kv_params or {}).get("remote_bootstrap_addr") or (
            f"http://{endpoint.side_channel_host}:{endpoint.side_channel_port}"
            if endpoint.side_channel_host and endpoint.side_channel_port
            else None
        )
        if not engine_id or not bootstrap_addr:
            raise RuntimeError(f"{connector} requires the prefill engine id and bootstrap address")
        return _build_mooncake_decode_kv_params(
            prefill_kv_params,
            remote_engine_id=engine_id,
            remote_bootstrap_addr=bootstrap_addr,
            transfer_id=transfer_id,
        )
    # NixlConnector and other connectors carry the handshake in the P response payload.
    if prefill_kv_params is None:
        raise RuntimeError(f"PD prefill leg returned no kv_transfer_params (connector={connector!r})")
    return dict(prefill_kv_params)


def _aborted_output(metrics: dict[str, Any], *, stale: bool, global_steps: Optional[int]):
    # TokenOutput is imported lazily: replica.py imports heavy rollout machinery, and
    # tests may build a PDTransport without ray installed.
    from verl.workers.rollout.replica import TokenOutput

    extra = dict(metrics)
    if global_steps is not None:
        extra["global_steps"] = global_steps
    if stale:
        extra["pd_stale"] = True
    return TokenOutput(
        token_ids=[],
        log_probs=None,
        routed_experts=None,
        stop_reason="aborted",
        extra_fields=extra,
    )


class PDTransport:
    """Run one generation as a client-orchestrated P -> D pair of engine calls."""

    def __init__(self, prefill: list[PDEndpoint], decode: list[PDEndpoint]):
        if not prefill or not decode:
            raise ValueError("PDTransport needs at least one prefill and one decode endpoint")
        self._prefill = list(prefill)
        self._decode = list(decode)

    def plan(self, session_index: int) -> PDGenerationPlan:
        """Sticky AReaL placement: one session always lands on the same P/D pair."""
        index = abs(int(session_index))
        return PDGenerationPlan(
            prefill=self._prefill[index % len(self._prefill)],
            decode=self._decode[index % len(self._decode)],
        )

    async def _send_leg(self, endpoint: PDEndpoint, request_id: str, **kwargs) -> Any:
        if endpoint.handle is None:
            raise RuntimeError(f"PD endpoint {endpoint.address!r} carries no server handle")

        async def _call():
            # A Ray ``.remote()`` call returns an awaitable ObjectRef, not a coroutine:
            # wrap it so ``ensure_future`` below owns a real task.
            return await endpoint.handle.generate.remote(
                request_id=request_id,
                **kwargs,
            )

        task = asyncio.ensure_future(_call())
        cancelled = False
        try:
            while True:
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    if task.cancelled():
                        raise
                    cancelled = True
                # The caller (or the segment timeout) gave up on this leg: abort only the
                # request this leg submitted, then let the engine result arrive before
                # re-raising, so the server's active-request bookkeeping unwinds cleanly.
                while not task.done():
                    await endpoint.handle.pd_interrupt_requests.remote([request_id])
                    await asyncio.wait([task], timeout=0.1)
                if cancelled:
                    raise asyncio.CancelledError
        finally:
            # The poll loop above only exits with the leg finished; cancel defensively
            # for the paths that raise out of the loop itself (e.g. a second cancel).
            if not task.done():
                task.cancel()

    async def generate(
        self,
        session_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        session_index: int,
        policy_version: int,
        timeout: float = _DEFAULT_REQUEST_TIMEOUT_S,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        priority: int = 0,
    ):
        plan = self.plan(session_index)
        segment_id = uuid4().hex
        transfer_id = uuid4().hex
        prefill_request_id = f"pd-p-{segment_id}"
        decode_request_id = f"pd-d-{segment_id}"

        pd_metrics: dict[str, Any] = {
            "pd_session_index": session_index,
            "pd_segment_id": segment_id,
            "pd_policy_version": int(policy_version) if policy_version is not None else None,
            "pd_prefill_addr": plan.prefill.address,
            "pd_decode_addr": plan.decode.address,
        }

        return await asyncio.wait_for(
            self._generate(
                plan,
                session_id,
                prompt_ids,
                sampling_params,
                policy_version,
                pd_metrics,
                segment_id,
                transfer_id,
                prefill_request_id,
                decode_request_id,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                priority=priority,
            ),
            timeout=timeout,
        )

    async def _generate(
        self,
        plan: PDGenerationPlan,
        session_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        policy_version: int,
        pd_metrics: dict[str, Any],
        segment_id: str,
        transfer_id: str,
        prefill_request_id: str,
        decode_request_id: str,
        *,
        image_data=None,
        video_data=None,
        audio_data=None,
        mm_processor_kwargs=None,
        priority: int = 0,
    ):
        # Prefill only materializes KV for the decode engine to pull: cap the leg at one
        # token and keep the engine from stopping early, then discard the token itself.
        prefill_sampling_params = dict(sampling_params)
        prefill_sampling_params.pop("max_tokens", None)
        prefill_sampling_params.pop("max_new_tokens", None)
        prefill_sampling_params["max_tokens"] = 1
        prefill_sampling_params["min_tokens"] = 1
        prefill_sampling_params["ignore_eos"] = True
        prefill_kv_params = {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": transfer_id}

        start = time.perf_counter()
        prefill_out = await self._send_leg(
            plan.prefill,
            prefill_request_id,
            prompt_ids=prompt_ids,
            sampling_params=prefill_sampling_params,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            priority=priority,
            kv_transfer_params=prefill_kv_params,
            session_id=session_id,
            expected_policy_version=policy_version,
        )
        pd_metrics["pd_prefill_http_ms"] = (time.perf_counter() - start) * 1000
        pd_metrics["pd_prefill_request_id"] = prefill_request_id
        pd_metrics["pd_prefill_stop_reason"] = getattr(prefill_out, "stop_reason", None)

        prefill_extra = getattr(prefill_out, "extra_fields", None) or {}
        if prefill_extra.get("pd_stale"):
            # The engine served an older policy version than we asked for: retrying on
            # the same pair is pointless, surface the stale marker to the driver.
            return _aborted_output(pd_metrics, stale=True, global_steps=prefill_extra.get("global_steps"))
        if getattr(prefill_out, "stop_reason", None) in ("aborted", "abort"):
            return _aborted_output(pd_metrics, stale=False, global_steps=prefill_extra.get("global_steps"))

        connector = plan.prefill.kv_connector or plan.decode.kv_connector
        decode_kv_params = build_pd_decode_kv_params(prefill_out, plan, connector, transfer_id)
        pd_metrics["pd_decode_request_id"] = decode_request_id
        for key in ("remote_request_id", "remote_engine_id", "transfer_id"):
            value = decode_kv_params.get(key)
            if isinstance(value, str) and value:
                pd_metrics[f"pd_kv_{key}"] = value

        start = time.perf_counter()
        decode_out = await self._send_leg(
            plan.decode,
            decode_request_id,
            prompt_ids=prompt_ids,
            sampling_params=dict(sampling_params),
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            mm_processor_kwargs=mm_processor_kwargs,
            priority=priority,
            kv_transfer_params=decode_kv_params,
            session_id=session_id,
            expected_policy_version=policy_version,
        )
        pd_metrics["pd_decode_http_ms"] = (time.perf_counter() - start) * 1000

        decode_out.extra_fields.update(pd_metrics)
        return decode_out


async def pause_pd_server_groups(prefill: list, decode: list, timeout: float, interrupt_interval: float = 0.1) -> None:
    """Pause both server groups in the safe order for a weight update.

    Freeze P first (admission closed, engines still running so in-flight KV exports
    finish), drain every P while repeatedly interrupting the D requests that could
    be blocking those exports, then quiesce D. Any failure leaves admission closed
    on purpose: the pool must not reopen on top of an uncertain engine state.
    """
    prefill = list(prefill)
    decode = list(decode)
    if not prefill or not decode:
        raise ValueError("pause_pd_server_groups needs both prefill and decode server handles")

    drain_tasks: list = []
    try:
        await asyncio.gather(*[handle.pd_freeze_generation.remote() for handle in prefill])
        drain_tasks = [asyncio.ensure_future(handle.pd_quiesce_generation.remote(timeout)) for handle in prefill]
        while not all(task.done() for task in drain_tasks):
            await asyncio.gather(*[handle.pd_interrupt_requests.remote(None) for handle in decode])
            await asyncio.sleep(interrupt_interval)
        await asyncio.gather(*drain_tasks)
        await asyncio.gather(*[handle.pd_quiesce_generation.remote(timeout) for handle in decode])
    except BaseException:
        for task in drain_tasks:
            if not task.done():
                task.cancel()
        # Defense in depth: freeze D too so a partially paused pool never reopens.
        for handle in decode:
            try:
                await handle.pd_freeze_generation.remote()
            except Exception:
                logger.exception("defensive decode freeze failed; leaving admission closed")
        raise


async def publish_pd_server_version(prefill: list, decode: list, version: Optional[int]) -> None:
    """Publish the new policy version on both groups; legal only while paused.

    ``version=None`` keeps each server's current version: an unversioned update
    (e.g. the initial weight load before rollout starts) happens while no segment
    is pinned, so there is nothing to re-pin.
    """
    prefill = list(prefill)
    decode = list(decode)
    if not prefill or not decode:
        raise ValueError("publish_pd_server_version needs both prefill and decode server handles")
    payload = None if version is None else int(version)
    await asyncio.gather(*[handle.pd_publish_policy_version.remote(payload) for handle in [*prefill, *decode]])


async def continue_pd_server_groups(prefill: list, decode: list) -> None:
    """Reopen admission and engine generation on both groups after a weight update."""
    prefill = list(prefill)
    decode = list(decode)
    if not prefill or not decode:
        raise ValueError("continue_pd_server_groups needs both prefill and decode server handles")
    # Decode first (engine resume + gate open), then prefill: a prefill gate opened
    # first could admit a request that immediately hands off to a still-closed decode.
    await asyncio.gather(*[handle.resume_generation.remote() for handle in decode])
    await asyncio.gather(*[handle.resume_generation.remote() for handle in prefill])
