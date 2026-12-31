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
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import ray
from omegaconf import DictConfig, OmegaConf

from verl.trainer.ppo.v1 import tq_schema
from verl.utils.aux_output import ROLLOUT_AUX_SLOT, TEACHER_AUX_SLOT
from verl.workers.rollout.llm_server import LLMServerManager

if TYPE_CHECKING:
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Backend -> verl TensorDict column name -> object-store array name (extend with "sglang" when supported).
AUX_BACKEND_FIELDS: dict[str, dict[str, str]] = {
    "vllm": {
        "routed_experts": "routed_experts",
        "rollout_topk_ids": "topk_token_ids",
        "rollout_topk_log_probs": "topk_logprobs",
        "teacher_ids": "topk_token_ids",
        "teacher_logprobs": "topk_logprobs",
    },
}


def _validate_inference(inference: DictConfig, role: str) -> dict[str, str]:
    backend_fields = AUX_BACKEND_FIELDS.get(inference.name)
    if backend_fields is None:
        supported = ", ".join(repr(name) for name in AUX_BACKEND_FIELDS)
        raise ValueError(f"aux_output requires {role}.name in ({supported}), got {inference.name!r}.")
    if inference.name == "vllm":
        vllm_kwargs = OmegaConf.select(inference, "engine_kwargs.vllm") or {}
        if any(vllm_kwargs.get(key) is not None for key in ("aux_output_config", "aux-output-config")):
            raise ValueError(f"{role}.engine_kwargs.vllm.aux_output_config conflicts with aux_output")
    return backend_fields


def configure_aux_object_store(config: DictConfig) -> AuxTrainerState | None:
    """Configure external AuxOutput writers and TransferQueue's aux_object_store in place."""
    aux_output = config.aux_output
    rollout = config.actor_rollout_ref.rollout
    # A storage preference alone must not start a writer or change what the model computes.
    rollout_columns: list[str] = []
    rollout_fields: dict[str, Any] = {}
    if aux_output.rollout.use_object_store:
        if rollout.enable_rollout_routing_replay:
            rollout_columns.append("routed_experts")
        if rollout.topk_log_probs:
            rollout_fields["return_topk_logprobs"] = rollout.topk_log_probs
            rollout_columns.extend(("rollout_topk_ids", "rollout_topk_log_probs"))

    teacher_columns: list[str] = []
    teacher_fields: dict[str, Any] = {}
    if aux_output.teacher.use_object_store and config.distillation.enabled:
        from verl.trainer.distillation.losses import get_distillation_loss_settings

        loss = config.distillation.distillation_loss
        if get_distillation_loss_settings(loss.loss_mode).use_topk:
            teacher_fields["return_topk_logprobs"] = loss.topk
            teacher_columns.extend(("teacher_ids", "teacher_logprobs"))

    rollout_uses_object_store = bool(rollout_columns)
    teacher_uses_object_store = bool(teacher_columns)
    enabled = rollout_uses_object_store or teacher_uses_object_store
    shared_store = {
        "object_store": aux_output.object_store,
        "object_store_extra_config": OmegaConf.to_container(aux_output.object_store_extra_config, resolve=True),
    }
    OmegaConf.update(
        config.transfer_queue,
        "aux_object_store",
        {**shared_store, "enable": enabled, "restore_key_prefix": None, "slots": {}},
        merge=False,
        force_add=True,
    )
    if not enabled:
        return None

    import transfer_queue as tq

    missing_apis = {"AuxRef", "get_aux_store", "resolve_aux_fields"}.difference(vars(tq))
    if missing_apis:
        raise RuntimeError(f"aux_output requires TransferQueue support for {', '.join(sorted(missing_apis))}.")

    namespace = rollout.get("prefix_cache_namespace") or uuid.uuid4().hex
    slots: dict[str, dict[str, str]] = {}
    writers: list[tuple[DictConfig, str, dict[str, Any]]] = []
    if rollout_uses_object_store:
        backend_fields = _validate_inference(rollout, "rollout")
        if rollout.external_kv_cache_invalidation != "salt":
            raise ValueError("aux_output.rollout.use_object_store=True requires external_kv_cache_invalidation='salt'")
        slots[ROLLOUT_AUX_SLOT] = {column: backend_fields[column] for column in rollout_columns}
        # Rollout already passes the routing replay flag to vLLM.
        writers.append((rollout, f"verl-{namespace}", rollout_fields))

    if teacher_uses_object_store:
        models = config.distillation.teacher_models
        for name, teacher in models.items():
            # The default teacher is only a template in multi-teacher configurations.
            if len(models) > 1 and name == "teacher_model":
                continue
            key = "default" if len(models) == 1 else teacher.key
            backend_fields = _validate_inference(teacher.inference, f"teacher {key!r} inference")
            slots[TEACHER_AUX_SLOT] = {column: backend_fields[column] for column in teacher_columns}
            OmegaConf.update(teacher.inference, "prefix_cache_namespace", namespace, force_add=True)
            prefix = f"verl-opd-{quote(str(key), safe='')}-{namespace}"
            writers.append((teacher.inference, prefix, teacher_fields))

    OmegaConf.update(rollout, "prefix_cache_namespace", namespace, force_add=True)

    object_key_prefixes: list[str] = []
    for inference, prefix, fields in writers:
        writer = {**shared_store, "object_key_prefix": prefix, **fields}
        OmegaConf.update(inference, "enable_aux_object_store", True, force_add=True)
        OmegaConf.update(inference, "engine_kwargs.vllm.aux_output_config", json.dumps(writer), force_add=True)
        object_key_prefixes.append(prefix)

    restore_prefix = f"{object_key_prefixes[0]}/{quote(f'{namespace}:ckpt:', safe='')}"
    config.transfer_queue.aux_object_store.slots = slots
    config.transfer_queue.aux_object_store.restore_key_prefix = restore_prefix
    return AuxTrainerState(
        rollout_uses_object_store=rollout_uses_object_store,
        teacher_uses_object_store=teacher_uses_object_store,
        namespace=namespace,
        object_key_prefixes=object_key_prefixes,
        restore_key_prefix=restore_prefix,
    )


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

        for tag in tq.kv_list(partition_id).get(partition_id, {}).values():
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
        if trainer.trainer_mode == "separate_async":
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
            if self.teacher_uses_object_store:
                trainer.teacher_model_manager.abort_replicas(reject_request=True, reset_prefix_cache=False)
            trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, run_prefixes)
        except Exception:
            logger.warning(
                "Failed to drain or reclaim remaining aux objects under prefixes %r during shutdown",
                run_prefixes,
                exc_info=True,
            )
