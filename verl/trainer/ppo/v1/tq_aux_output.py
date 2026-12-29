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
from omegaconf import DictConfig, OmegaConf, open_dict

from verl.trainer.ppo.v1 import tq_schema
from verl.utils.aux_output import clip_aux_spans
from verl.workers.config import RolloutConfig
from verl.workers.rollout.llm_server import LLMServerManager

if TYPE_CHECKING:
    from verl.experimental.agent_loop import AgentLoopOutput
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _validate_inference(inference: DictConfig, role: str) -> None:
    enable_prefix_caching = inference.get("enable_prefix_caching", RolloutConfig.enable_prefix_caching)
    if inference.name != "vllm" or not enable_prefix_caching:
        raise ValueError(
            f"transfer_queue.aux_output requires {role}.name='vllm' and {role}.enable_prefix_caching=True."
        )
    vllm_kwargs = OmegaConf.select(inference, "engine_kwargs.vllm") or {}
    if any(vllm_kwargs.get(key) is not None for key in ("aux_output_config", "aux-output-config")):
        raise ValueError(f"{role}.engine_kwargs.vllm.aux_output_config conflicts with transfer_queue.aux_output")


def configure_aux_object_store(config: DictConfig) -> DictConfig:
    """Configure vLLM writers and return the native TransferQueue reader config."""
    tq_config = config.transfer_queue.copy()
    with open_dict(tq_config):
        tq_config.pop("aux_output")

    aux_output = config.transfer_queue.aux_output
    use_rollout_refs = aux_output.enable_routed_experts_aux_refs
    use_teacher_refs = bool(aux_output.enable_teacher_topk_aux_refs and config.distillation.enabled)
    aux_output.enable_teacher_topk_aux_refs = use_teacher_refs
    if not use_rollout_refs and not use_teacher_refs:
        return tq_config

    # Fail before rollout starts. A missing API in a worker would cause every prompt to be retried.
    from transfer_queue import AUX_SLOT, AUX_TEACHER_SLOT, AuxRef, get_aux_store  # noqa: F401

    namespace = uuid.uuid4().hex
    writers: list[tuple[DictConfig, str, str, int | None]] = []
    rollout = None
    if use_rollout_refs:
        rollout = config.actor_rollout_ref.rollout
        _validate_inference(rollout, "rollout")
        if not rollout.enable_rollout_routing_replay or rollout.external_kv_cache_invalidation != "salt":
            raise ValueError(
                "transfer_queue.aux_output.enable_routed_experts_aux_refs=True requires "
                "enable_rollout_routing_replay=True and external_kv_cache_invalidation='salt'"
            )
        namespace = rollout.get("prefix_cache_namespace") or namespace
        writers.append((rollout, "rollout", f"verl-{namespace}", None))

    # Check all teacher prefixes before changing any writer configuration.
    if use_teacher_refs:
        from verl.trainer.distillation.losses import get_distillation_loss_settings

        loss = config.distillation.distillation_loss
        if not get_distillation_loss_settings(loss.loss_mode).use_topk or loss.topk is None:
            raise ValueError("enable_teacher_topk_aux_refs=True requires a top-k distillation loss_mode and topk.")
        topk = int(loss.topk)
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
            writers.append((teacher.inference, "teacher", prefix, topk))

    object_store = aux_output.object_store
    extra_config = OmegaConf.to_container(aux_output.extra_config, resolve=True)
    if rollout is not None:
        OmegaConf.update(rollout, "prefix_cache_namespace", namespace, force_add=True)

    object_key_prefixes: list[str] = []
    for inference, role, prefix, return_topk_logprobs in writers:
        writer: dict[str, object] = {"object_store": object_store, "object_key_prefix": prefix}
        if extra_config:
            writer["object_store_extra_config"] = extra_config
        if return_topk_logprobs is not None:
            writer["return_topk_logprobs"] = return_topk_logprobs
        OmegaConf.update(inference, "aux_output_role", role, force_add=True)
        OmegaConf.update(inference, "engine_kwargs.vllm.aux_output_config", json.dumps(writer), force_add=True)
        object_key_prefixes.append(prefix)

    restore_prefix = f"{object_key_prefixes[0]}/{quote(f'{namespace}:ckpt:', safe='')}"
    store = {"object_store": object_store, "extra_config": extra_config, "restore_key_prefix": restore_prefix}
    OmegaConf.update(tq_config, "aux_object_store", store, force_add=True)
    aux_output.aux_ref_namespace = namespace
    aux_output.aux_ref_object_key_prefixes = object_key_prefixes
    aux_output.aux_ref_restore_key_prefix = restore_prefix
    return tq_config


def pack_agent_aux_refs(
    field: dict[str, Any], output: AgentLoopOutput, aux_output: DictConfig, *, uid: str, session_id: int, validate: bool
) -> None:
    """Pack the auxiliary spans belonging to this trajectory into TransferQueue references."""
    if validate or not (aux_output.enable_routed_experts_aux_refs or aux_output.enable_teacher_topk_aux_refs):
        return

    import transfer_queue as tq

    prompt_len = len(output.prompt_ids)
    seq_len = prompt_len + len(output.response_ids)
    if aux_output.enable_routed_experts_aux_refs:
        assert output.aux_objects, f"Missing {tq.AUX_SLOT} in session {uid}_{session_id}"
        spans = clip_aux_spans(output.aux_objects, seq_len)
        field[tq.AUX_SLOT] = tq.AuxRef.from_spans(spans, seq_len=seq_len)
    if aux_output.enable_teacher_topk_aux_refs and output.teacher_aux_objects is not None:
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

    def __init__(self, config: DictConfig):
        self.config = config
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
        if trainer.trainer_mode == "separate_async":
            # Hybrid switching can refill the next step before the current weight update.
            if trainer.hybrid_rollout_config.enable_switch:
                version_lag += 1
            # Each publish waits for the previous commit, so at most one update is outstanding.
            if trainer.standalone_checkpoint_manager.backend_cls.support_publish_weights:
                watermark -= 1
                version_lag += 1

        if self.config.enable_teacher_topk_aux_refs and trainer.trainer_mode != "sync":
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

        prefixes = [self.config.aux_ref_restore_key_prefix] if self.resume_step is not None else []
        prefixes.extend(
            aux_salt_prefix(root, f"{self.config.aux_ref_namespace}:{version}")
            for root in self.config.aux_ref_object_key_prefixes
            for version in range(self.next_clean_version, watermark)
        )
        if not prefixes:
            return

        if trainer.trainer_mode == "sync":
            handles = []
            if (
                self.config.enable_routed_experts_aux_refs
                and not trainer.config.actor_rollout_ref.rollout.free_cache_engine
            ):
                targets = ray.get(
                    trainer.llm_server_manager.get_pool_weight_transfer_targets.remote(LLMServerManager.HYBRID_POOL)
                )
                handles.extend(targets.server_handles)
            if self.config.enable_teacher_topk_aux_refs:
                for server_group in trainer.teacher_model_manager.server_handles.values():
                    handles.extend(server_group)
            if handles:
                ray.get([handle.flush_aux_output.remote() for handle in handles])

        trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, prefixes)
        self.resume_step = None
        self.next_clean_version = max(self.next_clean_version, watermark)

    def cleanup(self, trainer: PPOTrainer) -> None:
        """Drain rollout and active Aux teacher servers, then reclaim job-scoped auxiliary objects."""
        # Cleanup also runs if trainer initialization failed partway through.
        if trainer.actor_rollout_wg is None:
            return
        from vllm.distributed.aux_output_connector.object_store import aux_salt_prefix

        run_prefixes = [
            aux_salt_prefix(root, f"{self.config.aux_ref_namespace}:").removesuffix("/")
            for root in self.config.aux_ref_object_key_prefixes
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
            if self.config.enable_teacher_topk_aux_refs and trainer.teacher_model_manager is not None:
                trainer.teacher_model_manager.abort_replicas(reject_request=True, reset_prefix_cache=False)
            trainer.actor_rollout_wg.execute_func_rank_zero(reclaim_aux_prefixes, run_prefixes)
        except Exception:
            logger.warning(
                "Failed to drain or reclaim remaining aux objects under prefixes %r during shutdown",
                run_prefixes,
                exc_info=True,
            )
