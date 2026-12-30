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

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import ray
from omegaconf import DictConfig, OmegaConf

from verl.trainer.ppo.v1 import tq_schema
from verl.utils.aux_output import clip_aux_spans
from verl.workers.rollout.llm_server import LLMServerManager

if TYPE_CHECKING:
    from verl.experimental.agent_loop import AgentLoopOutput
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _validate_inference(inference: DictConfig, role: str) -> None:
    if inference.name != "vllm":
        raise ValueError(f"aux_output requires {role}.name='vllm'.")
    vllm_kwargs = OmegaConf.select(inference, "engine_kwargs.vllm") or {}
    if any(vllm_kwargs.get(key) is not None for key in ("aux_output_config", "aux-output-config")):
        raise ValueError(f"{role}.engine_kwargs.vllm.aux_output_config conflicts with aux_output")


def configure_aux_object_store(config: DictConfig) -> AuxTrainerState | None:
    """Configure vLLM writers and TransferQueue's aux_object_store in place, returning trainer state."""
    aux_output = config.aux_output
    # A storage preference alone must not start a writer or change what the model computes.
    rollout_uses_object_store = (
        aux_output.rollout.use_object_store and config.actor_rollout_ref.rollout.enable_rollout_routing_replay
    )
    teacher_fields = {}
    if aux_output.teacher.use_object_store and config.distillation.enabled:
        from verl.trainer.distillation.losses import get_distillation_loss_settings

        loss = config.distillation.distillation_loss
        if get_distillation_loss_settings(loss.loss_mode).use_topk:
            teacher_fields["return_topk_logprobs"] = loss.topk

    teacher_uses_object_store = bool(teacher_fields)
    enabled = rollout_uses_object_store or teacher_uses_object_store
    shared_store = {
        "object_store": aux_output.object_store,
        "object_store_extra_config": OmegaConf.to_container(aux_output.object_store_extra_config, resolve=True),
    }
    OmegaConf.update(
        config.transfer_queue,
        "aux_object_store",
        {**shared_store, "enable": enabled, "restore_key_prefix": None},
        merge=False,
        force_add=True,
    )
    if not enabled:
        return None

    # Fail before rollout starts. A missing API in a worker would cause every prompt to be retried.
    from transfer_queue import AUX_SLOT, AUX_TEACHER_SLOT, AuxRef, get_aux_store  # noqa: F401

    rollout = config.actor_rollout_ref.rollout
    namespace = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex
    writers: list[tuple[DictConfig, str, str, dict]] = []
    if rollout_uses_object_store:
        _validate_inference(rollout, "rollout")
        if rollout.external_kv_cache_invalidation != "salt":
            raise ValueError("aux_output.rollout.use_object_store=True requires external_kv_cache_invalidation='salt'")
        # Rollout already passes the routing replay flag to vLLM.
        writers.append((rollout, "rollout", f"verl-{namespace}", {}))

    # Check all teacher prefixes before changing any writer configuration.
    if teacher_uses_object_store:
        models = config.distillation.teacher_models
        seen_prefixes: set[str] = set()
        for name, teacher in models.items():
            # The default teacher is only a template in multi-teacher configurations.
            if len(models) > 1 and name == "teacher_model":
                continue
            key = "default" if len(models) == 1 else teacher.key
            _validate_inference(teacher.inference, f"teacher {key!r} inference")
            safe_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(key))
            prefix = f"verl-opd-{safe_key}-{namespace}"
            if prefix in seen_prefixes:
                raise ValueError(f"Duplicate AuxOutput object_key_prefix: {prefix}")
            seen_prefixes.add(prefix)
            writers.append((teacher.inference, "teacher", prefix, teacher_fields))

    OmegaConf.update(rollout, "prefix_cache_namespace", namespace, force_add=True)

    object_key_prefixes: list[str] = []
    for inference, role, prefix, fields in writers:
        writer = {**shared_store, "object_key_prefix": prefix, **fields}
        OmegaConf.update(inference, "aux_output_role", role, force_add=True)
        OmegaConf.update(inference, "engine_kwargs.vllm.aux_output_config", json.dumps(writer), force_add=True)
        object_key_prefixes.append(prefix)

    restore_prefix = f"{object_key_prefixes[0]}/{quote(f'{namespace}:ckpt:', safe='')}"
    config.transfer_queue.aux_object_store.restore_key_prefix = restore_prefix
    return AuxTrainerState(
        rollout_uses_object_store=rollout_uses_object_store,
        teacher_uses_object_store=teacher_uses_object_store,
        namespace=namespace,
        object_key_prefixes=object_key_prefixes,
        restore_key_prefix=restore_prefix,
    )


def pack_agent_aux_refs(field: dict[str, Any], output: AgentLoopOutput) -> None:
    """Pack the auxiliary spans belonging to this trajectory into TransferQueue references."""
    import transfer_queue as tq

    prompt_len = len(output.prompt_ids)
    seq_len = prompt_len + len(output.response_ids)
    if output.aux_objects is not None:
        spans = clip_aux_spans(output.aux_objects, seq_len)
        field[tq.AUX_SLOT] = tq.AuxRef.from_spans(spans, seq_len=seq_len)
    if output.teacher_aux_objects is not None:
        # Each response token is predicted by the preceding input row.
        spans = clip_aux_spans(output.teacher_aux_objects, end=seq_len - 1, start=max(prompt_len - 1, 0))
        field[tq.AUX_TEACHER_SLOT] = tq.AuxRef.from_spans(spans, seq_len=seq_len)


def reclaim_aux_prefixes(prefixes: list[str]) -> None:
    """Remove retired auxiliary-output prefixes from the configured external object store on rank 0."""
    import transfer_queue as tq

    store = tq.get_aux_store()
    for prefix in prefixes:
        store.remove_prefix(prefix)


class AuxTrainerState:
    """Track the versions still needed by live trajectories and checkpoint recovery."""

    def __init__(
        self,
        *,
        rollout_uses_object_store: bool,
        teacher_uses_object_store: bool,
        namespace: str,
        object_key_prefixes: list[str],
        restore_key_prefix: str,
    ):
        self.rollout_uses_object_store = rollout_uses_object_store
        self.teacher_uses_object_store = teacher_uses_object_store
        self.namespace = namespace
        self.object_key_prefixes = object_key_prefixes
        self.restore_key_prefix = restore_key_prefix
        self.next_clean_version = 0
        self.resume_step: int | None = None

    def on_load_checkpoint(self, global_steps: int) -> None:
        self.next_clean_version = global_steps
        self.resume_step = global_steps

    def _get_reclaim_watermark(self, trainer: PPOTrainer, partition_id: str) -> int | None:
        """Return the first version to retain, or None to skip reclamation for this step."""
        import transfer_queue as tq

        # After on_step_end, only asynchronous publication can still be one version behind.
        watermark = trainer.global_steps
        version_lag = 1
        if self.rollout_uses_object_store and trainer.trainer_mode == "separate_async":
            # Hybrid switching can refill the next step before the current weight update.
            if trainer.hybrid_rollout_config.enable_switch:
                version_lag += 1
            # Each publish waits for the previous commit, so at most one update is outstanding.
            if trainer.standalone_checkpoint_manager.backend_cls.support_publish_weights:
                watermark -= 1
                version_lag += 1

        if self.teacher_uses_object_store and trainer.trainer_mode != "sync":
            # Even an empty queue can be refilled at the current dispatch step until the next sample RPC.
            watermark = min(watermark, trainer.global_steps - 1)

        for tag in (tq.kv_list(partition_id) or {}).get(partition_id, {}).values():
            if tq_schema.is_session_tag(tag):
                continue
            if tq_schema.is_prompt_tag(tag) and tag.get("status") not in tq_schema.PROMPT_INFLIGHT_STATUSES:
                continue
            step = tag.get("global_steps")
            if step is None or (self.resume_step is not None and step <= self.resume_step):
                return None
            watermark = min(watermark, step - version_lag)
        return watermark

    def maybe_reclaim(self, trainer: PPOTrainer, partition_id: str = "train") -> None:
        watermark = self._get_reclaim_watermark(trainer, partition_id)
        if watermark is None:
            return

        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        prefixes = [self.restore_key_prefix] if self.resume_step is not None else []
        prefixes.extend(
            aux_salt_prefix(root, f"{self.namespace}:{version}")
            for root in self.object_key_prefixes
            for version in range(self.next_clean_version, watermark)
        )
        if not prefixes:
            return

        if trainer.trainer_mode == "sync":
            handles = []
            if self.rollout_uses_object_store and not trainer.config.actor_rollout_ref.rollout.free_cache_engine:
                targets = ray.get(
                    trainer.llm_server_manager.get_pool_weight_transfer_targets.remote(LLMServerManager.HYBRID_POOL)
                )
                handles.extend(targets.server_handles)
            if self.teacher_uses_object_store:
                for server_group in trainer.teacher_model_manager.server_handles.values():
                    handles.extend(server_group)
            if handles:
                ray.get([handle.flush_aux_output.remote() for handle in handles])

        trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, prefixes)
        self.resume_step = None
        self.next_clean_version = max(self.next_clean_version, watermark)

    def cleanup(self, trainer: PPOTrainer) -> None:
        """Drain rollout and active Aux teacher servers, then reclaim job-scoped auxiliary objects."""
        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        run_prefixes = [
            aux_salt_prefix(root, f"{self.namespace}:").removesuffix("/") for root in self.object_key_prefixes
        ]
        checkpoint_managers = []
        if trainer.trainer_mode == "separate_async" and trainer.standalone_checkpoint_manager is not None:
            checkpoint_managers.append(trainer.standalone_checkpoint_manager)
        if trainer.checkpoint_manager is not None:
            checkpoint_managers.append(trainer.checkpoint_manager)
        try:
            for manager in checkpoint_managers:
                manager.wait_for_weight_update()
            servers = ray.get(trainer.llm_server_manager.get_all_servers.remote())
            if servers:
                ray.get(trainer.llm_server_manager.remove_servers.remote(servers))
            for manager in checkpoint_managers:
                manager.abort_replicas(reject_request=True)
            if self.teacher_uses_object_store and trainer.teacher_model_manager is not None:
                trainer.teacher_model_manager.abort_replicas(reject_request=True, reset_prefix_cache=False)
            trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, run_prefixes)
        except Exception:
            logger.warning(
                "Failed to drain or reclaim remaining aux objects under prefixes %r during shutdown",
                run_prefixes,
                exc_info=True,
            )
