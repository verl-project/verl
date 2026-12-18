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
"""StreamingDataloader Ray actors for V1 PPO (sync and async modes).

Each V1 training job runs one CPU Ray actor that owns:
1. The training dataloader (`StatefulDataLoader` or custom dataloader) and its checkpoint cursor.
2. Prompt dispatch to `AgentLoopManagerTQ`.
3. The TransferQueue replay control plane (metadata polling, DAPO/off-policy eviction, batch materialization).

Modes:
- ``sync`` (:class:`StreamingDataloader`): dispatches prompts on demand inside ``sample()``, polls directly
  until a batch is ready (plus optional DAPO / failed-group replacements), and leaves nothing in flight.
- ``colocate_async`` / ``separate_async`` (:class:`StreamingDataloaderAsync`): runs a background asyncio
  coordinator that maintains an in-flight session watermark, serves non-consuming ``count_sampleable`` /
  ``wait_sampleable`` RPCs, and checkpoints / recovers in-flight prompts via TransferQueue.
"""

import asyncio
import logging
import math
import os
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import ray
import torch
import transfer_queue as tq
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData, NonTensorStack
from torchdata.stateful_dataloader import StatefulDataLoader
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ
from verl.trainer.utils.skip import SkipManager
from verl.utils.dataset.dataloader import (
    DataLoaderExhausted,
    close_dataloaders,
    create_custom_dataloader,
    validate_custom_batch,
)
from verl.utils.dataset.dataloader import (
    resolve_gen_batch_size as resolve_custom_gen_batch_size,
)
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.misc.import_utils import load_class_from_fqn, load_extern_type
from verl.utils.tensor import tensordict_utils as tu

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

VERL_REPLAY_BUFFER_DEBUG_INTERVAL_SECONDS = int(os.getenv("VERL_REPLAY_BUFFER_DEBUG_INTERVAL_SECONDS", "60"))

DAPO_FILTERED_REWARD_COUNTS_KEY = "_dapo_filtered_reward_counts"
FILTER_GROUPS_REWARD_METRIC = "reward"
_STREAMING_STATE_FILENAME = "streaming_dataloader_state.pt"


# --------------------------------------------------------------------------- #
# Module helpers
# --------------------------------------------------------------------------- #


def _parse_rollout_n(raw: Any) -> int:
    """Validate and normalize a single per-prompt ``__rollout_n__`` value to a positive int."""
    val = raw.data if isinstance(raw, NonTensorData) else raw
    return tq_schema.validate_rollout_n(val)


def _extract_batch_rollout_ns(batch: Any) -> list[int] | None:
    """Extract and validate per-prompt ``__rollout_n__`` values from ``batch``, or return ``None`` if absent."""
    if not hasattr(batch, "keys") or "__rollout_n__" not in batch:
        return None
    batch_len = len(batch)
    values = batch.get("__rollout_n__")
    if isinstance(values, NonTensorData):
        return [_parse_rollout_n(values.data)] * batch_len
    if isinstance(values, torch.Tensor | np.ndarray):
        if values.ndim > 1 and len(values) == batch_len and all(d == 1 for d in values.shape[1:]):
            values = values.reshape(batch_len)
        if values.ndim != 1:
            raise ValueError(
                f"__rollout_n__ array/tensor must be 1D or have one element per row, got shape {tuple(values.shape)}"
            )
        if len(values) != batch_len:
            raise ValueError(f"__rollout_n__ length ({len(values)}) does not match batch size ({batch_len})")
        return [_parse_rollout_n(values[i]) for i in range(batch_len)]
    if isinstance(values, NonTensorStack | list | tuple):
        if len(values) != batch_len:
            raise ValueError(f"__rollout_n__ length ({len(values)}) does not match batch size ({batch_len})")
        return [_parse_rollout_n(values[i]) for i in range(batch_len)]
    return [_parse_rollout_n(values)] * batch_len


def _normalize_prompt_chunks(chunk: Any, *, source: str) -> list[TensorDict]:
    """Validate a prompt chunk and split multi-row chunks into single-prompt chunks."""
    if not hasattr(chunk, "keys"):
        raise TypeError(f"{source} must be a TensorDict or mapping, got {type(chunk).__name__}")
    batch_len = len(chunk)
    if batch_len <= 0:
        raise ValueError(f"{source} must be non-empty.")
    _extract_batch_rollout_ns(chunk)
    if batch_len == 1:
        return [chunk]
    return [tu.index_select_tensor_dict(chunk, [i]) for i in range(batch_len)]


def _accumulate_eviction_metrics(acc: dict, new: dict) -> None:
    """Merge one poll iteration's eviction metrics into ``acc`` in place."""
    stale_key = next((k for k in new if k.endswith("/off_policy/evicted_samples")), None)
    prev_stale = acc.get(stale_key, 0) if stale_key else 0
    new_stale = new[stale_key] if stale_key else 0

    for key, value in new.items():
        if key.endswith("/evicted_samples_staleness/mean"):
            denom = prev_stale + new_stale
            acc[key] = (acc.get(key, 0.0) * prev_stale + value * new_stale) / denom if denom else value
        elif key.endswith("/evicted_samples_staleness/max"):
            acc[key] = max(acc.get(key, value), value)
        elif key.endswith("/evicted_samples_staleness/min"):
            acc[key] = min(acc.get(key, value), value)
        elif key == DAPO_FILTERED_REWARD_COUNTS_KEY:
            merged = Counter(acc.get(key, {}))
            merged.update(value)
            acc[key] = dict(merged)
        else:
            acc[key] = acc.get(key, 0) + value


# --------------------------------------------------------------------------- #
# Sync dataloader actor
# --------------------------------------------------------------------------- #


class StreamingDataloader:
    """Sync rollout data actor: on-demand prompt dispatch, direct polling, and TransferQueue replay.

    Custom sync samplers (`trainer.v1.sampler.custom_sampler`) subclass this class and may override
    ``_terminal_eviction_reasons`` and ``_select_prompt_uids``.
    """

    # Whether train prompt fields are stored under their prompt keys (enabled by async for checkpoint recovery).
    _persist_prompt_fields = False
    input_exhausted: bool = False

    def __init__(
        self,
        *,
        config,
        tokenizer,
        processor,
        llm_client=None,
        teacher_client=None,
        reward_loop_worker_handles=None,
        filter_groups_metric: str | None = None,
    ):
        tq.init()
        SkipManager.init(config)
        self.config = config
        self.trainer_mode = config.trainer.v1.trainer_mode
        self.global_steps = 0
        self.train_dataset_size: int | None = None
        self.steps_per_epoch: int | None = None

        self._build_train_dataloader(tokenizer, processor)

        self.agent_loop_manager = None
        if llm_client is not None:
            self.init_agent_loop_manager(
                llm_client=llm_client,
                teacher_client=teacher_client,
                reward_loop_worker_handles=reward_loop_worker_handles,
            )

        sampler_cfg = config.trainer.v1.sampler
        self._init_replay_state(
            max_off_policy_threshold=sampler_cfg.max_off_policy_threshold,
            max_off_policy_strategy=sampler_cfg.max_off_policy_strategy,
            sampler_kwargs=sampler_cfg.sampler_kwargs,
            filter_groups_metric=filter_groups_metric,
            poll_interval=sampler_cfg.poll_interval,
        )
        self._init_refill_policy()

    def _build_train_dataloader(self, tokenizer, processor) -> None:
        config = self.config
        if config.data.get("custom_dataloader") is not None:
            self.gen_batch_size = resolve_custom_gen_batch_size(config, self.trainer_mode)
            self.train_dataloader = create_custom_dataloader(
                config.data,
                split="train",
                batch_size=self.gen_batch_size,
                tokenizer=tokenizer,
                processor=processor,
                collate_fn=collate_fn,
            )
            if config.trainer.total_training_steps is None:
                try:
                    num_batches = len(self.train_dataloader)
                except TypeError as error:
                    loader, self.train_dataloader = self.train_dataloader, None
                    close_dataloaders(loader)
                    raise ValueError("Unsized custom dataloaders require trainer.total_training_steps.") from error
                self.steps_per_epoch = num_batches * self.gen_batch_size // config.data.train_batch_size
                if self.steps_per_epoch <= 0:
                    loader, self.train_dataloader = self.train_dataloader, None
                    close_dataloaders(loader)
                    raise ValueError("Custom training dataloader must provide at least one full training batch.")
        else:
            self.gen_batch_size = resolve_gen_batch_size(config)
            train_dataset = create_rl_dataset(
                config.data.train_files,
                config.data,
                tokenizer,
                processor,
                is_train=True,
                max_samples=config.data.get("train_max_samples", -1),
            )
            self.train_dataset_size = len(train_dataset)
            self.steps_per_epoch = self.train_dataset_size // config.data.train_batch_size
            self.train_dataloader = StatefulDataLoader(
                dataset=train_dataset,
                batch_size=self.gen_batch_size,
                num_workers=config.data["dataloader_num_workers"],
                drop_last=True,
                collate_fn=collate_fn,
                sampler=create_rl_sampler(config.data, train_dataset),
            )
        self.train_dataloader_it = None

    def _init_replay_state(
        self,
        *,
        max_off_policy_threshold: int | None,
        max_off_policy_strategy: str,
        sampler_kwargs,
        poll_interval: float,
        filter_groups_metric: str | None = None,
    ) -> None:
        self.max_off_policy_threshold = max_off_policy_threshold
        self.max_off_policy_strategy = max_off_policy_strategy
        self.sampler_kwargs = sampler_kwargs
        self.filter_groups_metric = filter_groups_metric
        self.input_exhausted = False

        poll_interval = float(poll_interval)
        if not (math.isfinite(poll_interval) and poll_interval > 0):
            raise ValueError(
                f"trainer.v1.sampler.poll_interval must be a finite number of seconds > 0, got {poll_interval}"
            )
        self.poll_interval = poll_interval

        if self.max_off_policy_threshold is not None:
            assert isinstance(self.max_off_policy_threshold, int) and self.max_off_policy_threshold > 0, (
                f"Invalid max off policy threshold: {self.max_off_policy_threshold}, "
                "must be an integer greater than 0, or null to disable off-policy version control"
            )
        else:
            logger.info(
                "[StreamingDataloader] off-policy version control disabled (max_off_policy_threshold is null): "
                "no samples will be dropped or awaited for staleness"
            )
        assert self.max_off_policy_strategy in ["drop", "wait"], (
            f"Invalid max off policy strategy: {self.max_off_policy_strategy}, must be one of ['drop', 'wait']"
        )

        # Latest TransferQueue metadata snapshot (populated by _sync_metadata_from_transfer_queue).
        self.partitions: dict[str, dict[str, dict]] = defaultdict(dict)  # partition_id -> {traj_key: tag}
        self.pending_keys: dict[str, set] = defaultdict(set)
        self.running_keys: dict[str, set] = defaultdict(set)
        self.finished_keys: dict[str, set] = defaultdict(set)
        self.failure_keys: dict[str, set] = defaultdict(set)
        self.running_session_keys: dict[str, set[str]] = defaultdict(set)
        self.finished_session_keys: dict[str, set[str]] = defaultdict(set)
        self.failure_session_keys: dict[str, set[str]] = defaultdict(set)
        self.prompt_global_steps: dict[str, dict[str, int]] = defaultdict(dict)
        self.prompt_rollout_n: dict[str, dict[str, int]] = defaultdict(dict)
        # Finished groups are immutable, so DAPO zero-variance classification is cached across polls.
        self._dapo_classification_cache: dict[str, dict[str, float | None]] = defaultdict(dict)
        self._last_debug_time = time.time()

    def _init_refill_policy(self) -> None:
        sampler_cfg = self.config.trainer.v1.sampler
        filter_groups = self.config.algorithm.get("filter_groups", None)
        self.train_batch_size = self.config.data.train_batch_size
        self.sync_refill_failed_groups = bool(sampler_cfg.get("sync_refill_failed_groups", False))
        self.max_inflight_gen_batches = (
            filter_groups.get("max_inflight_gen_batches", 1) if self.filter_groups_metric is not None else 1
        )
        if self.filter_groups_metric is not None:
            if not isinstance(self.max_inflight_gen_batches, int) or self.max_inflight_gen_batches <= 0:
                raise ValueError("max_inflight_gen_batches must be a positive integer")

    # ------------------------------------------------------------------ #
    # Lifecycle & Trainer RPCs
    # ------------------------------------------------------------------ #

    def get_train_dataloader_info(self) -> dict[str, int | None]:
        """Return training dataset size and steps per epoch resolved by this actor."""
        return {"train_dataset_size": self.train_dataset_size, "steps_per_epoch": self.steps_per_epoch}

    def init_agent_loop_manager(
        self,
        *,
        llm_client,
        teacher_client=None,
        reward_loop_worker_handles=None,
    ) -> dict[str, int | None]:
        """Attach rollout, teacher, and reward clients after trainer/engine initialization."""
        manager_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        manager_cls = load_class_from_fqn(manager_fqn, "AgentLoopManager") if manager_fqn else AgentLoopManagerTQ
        self.agent_loop_manager = manager_cls.create(
            config=self.config,
            llm_client=llm_client,
            teacher_client=teacher_client,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )
        return self.get_train_dataloader_info()

    def shutdown(self) -> None:
        """Stop StatefulDataLoader worker processes or close a custom dataloader."""
        iterator, self.train_dataloader_it = getattr(self, "train_dataloader_it", None), None
        shutdown_workers = getattr(iterator, "_shutdown_workers", None)
        if shutdown_workers is not None:
            shutdown_workers()
        if self._is_custom_dataloader():
            loader, self.train_dataloader = getattr(self, "train_dataloader", None), None
            close_dataloaders(loader)

    @SkipManager.annotate_tq(role="rollout_tq", phase="sample")
    async def sample(
        self,
        global_steps: int,
        batch_size: int,
        partition_id: str = "train",
        prompts: TensorDict | None = None,
    ) -> tuple[Any, dict, int]:
        """Consume ``batch_size`` prompt groups, returning ``(batch, eviction_metrics, len(batch))``.

        ``prompts`` are dispatched before waiting, e.g. for a validation batch.
        """
        return await self._execute_sample(global_steps, batch_size, partition_id, prompts)

    async def _execute_sample(
        self,
        global_steps: int,
        batch_size: int,
        partition_id: str,
        prompts: TensorDict | None,
    ) -> tuple[KVBatchMeta, dict, int]:
        """Sync sampling: dispatch prompts on demand, poll until ready, and leave nothing in flight."""
        self.global_steps = global_steps
        SkipManager.set_step(global_steps)
        if prompts is not None:
            self._submit_batch_to_rollout(prompts, partition_id)
        elif partition_id == "train":
            self._refill_exact(batch_size)

        dapo_enabled = partition_id != "val" and self.filter_groups_metric is not None
        acc_metrics: dict = {}
        refill_credit = 0
        draining = False

        while True:
            sampleable_keys, metrics, dapo_count, failed_count = self._poll_and_evict(global_steps, partition_id)
            if metrics:
                _accumulate_eviction_metrics(acc_metrics, metrics)
            has_enough = len(sampleable_keys) >= batch_size
            inflight_count = len(self.pending_keys[partition_id]) + len(self.running_keys[partition_id])

            if not dapo_enabled and failed_count > 0 and not has_enough:
                self._refill_exact(failed_count)
                continue

            if dapo_enabled:
                if has_enough:
                    # Stop speculative dispatch, then drain remaining requests under this policy version.
                    draining = True
                    refill_credit = 0
                elif not draining:
                    refill_credit += 2 * dapo_count + failed_count

                if not draining and refill_credit > 0:
                    dispatch = self._compute_dapo_dispatch(refill_credit, inflight_count)
                    if dispatch > 0:
                        self._refill_exact(dispatch)
                        refill_credit -= dispatch
                        continue

            if has_enough and (not dapo_enabled or inflight_count == 0):
                break

            self._maybe_log_progress(partition_id)
            await asyncio.sleep(self.poll_interval)

        selected_uids, partition_snapshot, _ = self._select_prompt_uids(partition_id, sampleable_keys, batch_size)
        if dapo_enabled:
            surplus_uids = sampleable_keys - set(selected_uids)
            if surplus_uids:
                self._clear_groups(partition_id, surplus_uids)
                prefix = "training" if partition_id == "train" else "validation"
                key = f"{prefix}/filter_groups/discarded_surplus_samples"
                acc_metrics[key] = acc_metrics.get(key, 0) + len(surplus_uids)

        selected_set = set(selected_uids)
        if partition_id != "val" and not any(tq_schema.uid_of(key) in selected_set for key in partition_snapshot):
            message = "Sync sampling selected terminal groups with no materializable trajectories."
            if not self.sync_refill_failed_groups:
                message += " Enable trainer.v1.sampler.sync_refill_failed_groups to replace failed groups."
            raise RuntimeError(message)

        batch = self._materialize_batch(partition_id, selected_uids, partition_snapshot)
        return batch, acc_metrics, len(batch)

    def _compute_dapo_dispatch(self, refill_credit: int, inflight_count: int) -> int:
        max_inflight = self.max_inflight_gen_batches * self.train_batch_size
        available = max(0, max_inflight - inflight_count)
        # Round up so credit < gen_batch_size still dispatches when nothing is in flight.
        desired = math.ceil(refill_credit / self.gen_batch_size) * self.gen_batch_size
        return min(desired, available - available % self.gen_batch_size)

    # ------------------------------------------------------------------ #
    # Checkpointing (Save / Load)
    # ------------------------------------------------------------------ #

    def _is_custom_dataloader(self) -> bool:
        return bool(getattr(self, "config", None) is not None and self.config.data.get("custom_dataloader") is not None)

    def _save_dataloader_state(self, local_global_step_folder: str) -> bool:
        checkpoint_dir = os.path.abspath(local_global_step_folder)
        os.makedirs(checkpoint_dir, exist_ok=True)
        dataloader_path = os.path.join(checkpoint_dir, "data.pt")
        if not self._is_custom_dataloader() or callable(getattr(self.train_dataloader, "state_dict", None)):
            dataloader_state = self.train_dataloader.state_dict()
            if self._is_custom_dataloader() and not isinstance(dataloader_state, dict):
                raise TypeError("Custom dataloader state_dict() must return a dictionary.")
            torch.save(dataloader_state, dataloader_path)
            return True
        if os.path.exists(dataloader_path):
            os.remove(dataloader_path)
        logger.info("Saving model checkpoint without dataloader state; full training resume is unsupported.")
        return False

    def _load_dataloader_state(self, local_global_step_folder: str, *, require_file: bool) -> None:
        dataloader_path = os.path.join(os.path.abspath(local_global_step_folder), "data.pt")
        if self._is_custom_dataloader() and not callable(getattr(self.train_dataloader, "load_state_dict", None)):
            raise ValueError(
                "Cannot resume training: the custom dataloader does not support checkpoint restoration. "
                "Start a new run with trainer.resume_mode=disable; saved model weights remain usable."
            )
        if os.path.exists(dataloader_path):
            dataloader_state = torch.load(dataloader_path, weights_only=False)
            if self._is_custom_dataloader() and not isinstance(dataloader_state, dict):
                raise TypeError("Custom dataloader checkpoint must contain a state dictionary.")
            self.train_dataloader.load_state_dict(dataloader_state)
        elif self._is_custom_dataloader():
            raise FileNotFoundError(f"Cannot resume custom dataloader: missing {dataloader_path}")
        elif require_file:
            raise RuntimeError(f"StreamingDataloader restore requires {dataloader_path}")
        else:
            logger.warning("No dataloader checkpoint found at %s", dataloader_path)

    def save_checkpoint(self, local_global_step_folder: str, global_steps: int) -> None:
        """Persist the dataloader cursor."""
        del global_steps
        self._save_dataloader_state(local_global_step_folder)

    def load_checkpoint(self, local_global_step_folder: str | None, global_steps: int) -> dict:
        """Restore the dataloader cursor."""
        self.global_steps = global_steps
        SkipManager.set_step(global_steps)
        if local_global_step_folder is not None:
            self._load_dataloader_state(local_global_step_folder, require_file=False)
        self.train_dataloader_it = None
        self.input_exhausted = False
        if hasattr(self, "_dapo_classification_cache"):
            self._dapo_classification_cache.clear()
        return {}

    # ------------------------------------------------------------------ #
    # Prompt source & rollout dispatch
    # ------------------------------------------------------------------ #

    def _fetch_one_gen_batch(self) -> TensorDict:
        custom_loader = self._is_custom_dataloader()
        if custom_loader and self.input_exhausted:
            raise DataLoaderExhausted
        try:
            if self.train_dataloader_it is None:
                self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)
        except StopIteration:
            if custom_loader:
                self.input_exhausted = True
                logger.info("Custom training source exhausted; the loader owns repetition.")
                raise DataLoaderExhausted from None
            self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)
        if custom_loader:
            validate_custom_batch(batch_dict, split="train", batch_size=self.gen_batch_size)
        batch_dict["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object)
        return tu.get_tensordict(batch_dict)

    def _fetch_train_chunks(self, num_prompts: int) -> list[TensorDict]:
        if num_prompts <= 0 or num_prompts % self.gen_batch_size != 0:
            raise ValueError(
                f"num_prompts ({num_prompts}) must be a positive multiple of gen_batch_size ({self.gen_batch_size})"
            )
        chunks = []
        for _ in range(num_prompts // self.gen_batch_size):
            try:
                chunks.append(self._fetch_one_gen_batch())
            except DataLoaderExhausted:
                if self.trainer_mode == "sync":
                    if chunks:
                        logger.info(
                            "Discarding %s prompts from an incomplete synchronous training batch.",
                            len(chunks) * self.gen_batch_size,
                        )
                    raise
                if not chunks:
                    raise
                # Async refill may consume the source tail; submit it before draining.
                break
        return chunks

    def _next_train_batch(self, num_prompts: int) -> TensorDict:
        return self._coalesce_train_chunks(self._fetch_train_chunks(num_prompts))

    def _coalesce_train_chunks_with_rollout_ns(
        self, chunks: list[TensorDict]
    ) -> tuple[TensorDict, list[int | None] | None]:
        """Combine fetched prompt chunks into one dispatch batch and track explicit per-prompt ``rollout_n`` values.

        Returns ``(batch, explicit_rollout_ns)``. ``explicit_rollout_ns`` is ``None`` unless the coalesced batch mixes
        chunks that specified ``__rollout_n__`` with chunks that omitted it, in which case ``batch["__rollout_n__"]``
        carries the resolved defaults for dispatch while ``explicit_rollout_ns`` preserves ``None`` for omitted rows so
        TransferQueue prompt tags keep the legacy (no ``rollout_n`` key) schema.
        """
        explicit_rollout_ns: list[int | None] | None = None
        if len(chunks) == 1:
            batch = chunks[0]
        else:
            has_rollout_n = any(hasattr(chunk, "keys") and "__rollout_n__" in chunk for chunk in chunks)
            if has_rollout_n:
                default_n: int | None = None
                all_rollout_ns: list[int] = []
                explicit_per_row: list[int | None] = []
                has_omitted = False
                stripped_chunks: list[TensorDict] = []
                for chunk in chunks:
                    chunk_ns = _extract_batch_rollout_ns(chunk)
                    if chunk_ns is None:
                        if default_n is None:
                            raw_default_n = getattr(self, "default_rollout_n", None)
                            if raw_default_n is None:
                                raw_default_n = self.config.actor_rollout_ref.rollout.n
                            default_n = tq_schema.validate_rollout_n(raw_default_n)
                        has_omitted = True
                        all_rollout_ns.extend([default_n] * len(chunk))
                        explicit_per_row.extend([None] * len(chunk))
                        stripped_chunks.append(chunk)
                    else:
                        all_rollout_ns.extend(chunk_ns)
                        explicit_per_row.extend(chunk_ns)
                        stripped_chunks.append(chunk.select(*[k for k in chunk.keys() if k != "__rollout_n__"]))
                batch = tu.concat_tensordict(stripped_chunks)
                tu.assign_non_tensor_stack(batch, "__rollout_n__", all_rollout_ns)
                if has_omitted:
                    explicit_rollout_ns = explicit_per_row
            else:
                batch = tu.concat_tensordict(chunks)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        return batch, explicit_rollout_ns

    def _coalesce_train_chunks(self, chunks: list[TensorDict]) -> TensorDict:
        """Combine fetched prompt chunks into one dispatch batch, preserving per-prompt ``__rollout_n__``."""
        batch, _ = self._coalesce_train_chunks_with_rollout_ns(chunks)
        return batch

    def _submit_batch_to_rollout(
        self,
        batch: TensorDict,
        partition_id: str,
        *,
        explicit_rollout_ns: list[int | None] | None = None,
    ) -> int:
        if self.agent_loop_manager is None:
            raise RuntimeError("AgentLoopManager is not initialized; call init_agent_loop_manager() first.")
        if explicit_rollout_ns is None:
            self._register_prompts(batch, partition_id)
        else:
            self._register_prompts(batch, partition_id, explicit_rollout_ns=explicit_rollout_ns)
        self.agent_loop_manager.generate_sequences(batch)
        return len(batch)

    def _refill_exact(self, num_prompts: int) -> int:
        if num_prompts <= 0:
            return 0
        batch, explicit_rollout_ns = self._coalesce_train_chunks_with_rollout_ns(self._fetch_train_chunks(num_prompts))
        if explicit_rollout_ns is None:
            return self._submit_batch_to_rollout(batch, "train")
        return self._submit_batch_to_rollout(batch, "train", explicit_rollout_ns=explicit_rollout_ns)

    # ------------------------------------------------------------------ #
    # TransferQueue control plane
    # ------------------------------------------------------------------ #

    def _prompt_status_sets(self) -> tuple[dict[str, set], ...]:
        return (self.pending_keys, self.running_keys, self.finished_keys, self.failure_keys)

    def _session_status_sets(self) -> tuple[dict[str, set[str]], ...]:
        return (self.running_session_keys, self.finished_session_keys, self.failure_session_keys)

    def _maybe_log_progress(self, partition_id: str) -> None:
        now = time.time()
        if now - self._last_debug_time > VERL_REPLAY_BUFFER_DEBUG_INTERVAL_SECONDS:
            logger.info(
                f"pending: {len(self.pending_keys[partition_id])}, "
                f"running: {len(self.running_keys[partition_id])}, "
                f"finished: {len(self.finished_keys[partition_id])}, "
                f"failure: {len(self.failure_keys[partition_id])}"
            )
            self._last_debug_time = now

    def _register_prompts(
        self,
        batch: TensorDict,
        partition_id: str,
        *,
        explicit_rollout_ns: list[int | None] | None = None,
    ) -> None:
        """Register freshly sampled prompts as pending groups before they are dispatched to rollout."""
        keys = list(batch["uid"])
        rollout_ns: list[int | None] | None
        if explicit_rollout_ns is not None:
            if len(explicit_rollout_ns) != len(keys):
                raise ValueError(
                    f"explicit_rollout_ns length ({len(explicit_rollout_ns)}) does not match batch size ({len(keys)})"
                )
            rollout_ns = [None if n is None else _parse_rollout_n(n) for n in explicit_rollout_ns]
        else:
            rollout_ns = _extract_batch_rollout_ns(batch)
        if rollout_ns is not None:
            tags = [tq_schema.prompt_tag(tq_schema.PROMPT_PENDING, self.global_steps, rollout_n=n) for n in rollout_ns]
            prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
            if prompt_rollout_n is not None:
                for uid, n in zip(keys, rollout_ns, strict=True):
                    if n is not None:
                        prompt_rollout_n[partition_id][uid] = n
        else:
            tags = [tq_schema.prompt_tag(tq_schema.PROMPT_PENDING, self.global_steps) for _ in keys]
        if partition_id == "train" and self._persist_prompt_fields:
            fields = batch.select(
                *[k for k in batch.keys() if k != "__rollout_n__" and not isinstance(batch.get(k), NonTensorData)]
            )
            tq.kv_batch_put(keys=keys, partition_id=partition_id, tags=tags, fields=fields)
        else:
            tq.kv_batch_put(keys=keys, partition_id=partition_id, tags=tags)

    def _sync_metadata_from_transfer_queue(self) -> None:
        """Refresh prompt, session, and trajectory metadata from TransferQueue."""
        self.partitions.clear()
        self.prompt_global_steps.clear()
        prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
        if prompt_rollout_n is not None:
            prompt_rollout_n.clear()
        for status_keys in (*self._prompt_status_sets(), *self._session_status_sets()):
            status_keys.clear()

        data = tq.kv_list()
        if data is None:
            return

        prompt_buckets = {
            tq_schema.PROMPT_PENDING: self.pending_keys,
            tq_schema.PROMPT_RUNNING: self.running_keys,
            tq_schema.PROMPT_FINISHED: self.finished_keys,
            tq_schema.PROMPT_FAILURE: self.failure_keys,
        }
        session_buckets = {
            tq_schema.SESSION_RUNNING: self.running_session_keys,
            tq_schema.SESSION_FINISHED: self.finished_session_keys,
            tq_schema.SESSION_FAILURE: self.failure_session_keys,
        }
        for partition_id, items in data.items():
            partition = self.partitions[partition_id]
            for key, tag in items.items():
                if tq_schema.is_prompt_tag(tag):
                    self.prompt_global_steps[partition_id][key] = tag["global_steps"]
                    if prompt_rollout_n is not None and tag.get("rollout_n") is not None:
                        prompt_rollout_n[partition_id][key] = tq_schema.validate_rollout_n(tag["rollout_n"])
                    if tag["status"] not in prompt_buckets:
                        raise ValueError(f"Unknown status: {tag['status']}")
                    prompt_buckets[tag["status"]][partition_id].add(key)
                elif tq_schema.is_session_tag(tag):
                    if tag["status"] not in session_buckets:
                        raise ValueError(f"Unknown session status: {tag['status']}")
                    session_buckets[tag["status"]][partition_id].add(key)
                else:
                    partition.setdefault(key, {}).update(tag)

    def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
        """Remove prompt groups (and their sessions/trajectories) from TransferQueue and local snapshot."""
        if not uids:
            return

        trajectory_keys = {k for k in self.partitions[partition_id] if tq_schema.uid_of(k) in uids}
        session_keys = {
            k
            for status_keys in self._session_status_sets()
            for k in status_keys[partition_id]
            if tq_schema.uid_of(k) in uids
        }
        tq.kv_clear(partition_id=partition_id, keys=[*uids, *trajectory_keys, *session_keys])

        for key in trajectory_keys:
            del self.partitions[partition_id][key]
        for status_keys in self._prompt_status_sets():
            status_keys[partition_id].difference_update(uids)
        for status_keys in self._session_status_sets():
            status_keys[partition_id].difference_update(session_keys)
        prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
        for uid in uids:
            self.prompt_global_steps[partition_id].pop(uid, None)
            if prompt_rollout_n is not None:
                prompt_rollout_n[partition_id].pop(uid, None)
            self._dapo_classification_cache[partition_id].pop(uid, None)

    def _dapo_candidate_uids(self, partition_id: str) -> set[str]:
        """Return terminal prompt groups eligible for DAPO filtering."""
        failure_uids = self.failure_keys[partition_id]
        if not failure_uids:
            return self.finished_keys[partition_id]
        materializable_uids = {tq_schema.uid_of(k) for k in self.partitions[partition_id]}
        return self.finished_keys[partition_id] | (failure_uids & materializable_uids)

    def _dapo_filtered_keys(self, partition_id: str) -> tuple[set[str], Counter]:
        """Return terminal groups whose DAPO metric has zero variance across trajectories."""
        if partition_id == "val" or self.filter_groups_metric is None:
            return set(), Counter()

        candidate_uids = self._dapo_candidate_uids(partition_id)
        cache = self._dapo_classification_cache[partition_id]
        for uid in cache.keys() - candidate_uids:
            del cache[uid]

        new_uids = candidate_uids - cache.keys()
        traj_keys = [k for k in self.partitions[partition_id] if tq_schema.uid_of(k) in new_uids]
        use_reward = self.filter_groups_metric == FILTER_GROUPS_REWARD_METRIC
        metrics_by_uid: dict[str, list[float]] = defaultdict(list)
        missing_uids = new_uids - {tq_schema.uid_of(k) for k in traj_keys}

        if traj_keys:
            field = "rm_scores" if use_reward else "extra_fields"
            metric_data = list(tq.kv_batch_get(keys=traj_keys, partition_id=partition_id, select_fields=[field])[field])
            for key, value in zip(traj_keys, metric_data, strict=True):
                uid = tq_schema.uid_of(key)
                if use_reward:
                    metrics_by_uid[uid].append(float(value.sum().item()))
                else:
                    extra = getattr(value, "data", value)
                    info = extra.get("reward_extra_info", {}) if isinstance(extra, dict) else {}
                    if self.filter_groups_metric not in info:
                        missing_uids.add(uid)
                    else:
                        metrics_by_uid[uid].append(float(info[self.filter_groups_metric]))

        if missing_uids:
            raise RuntimeError(
                f"Finished groups are missing DAPO metric {self.filter_groups_metric!r}: {sorted(missing_uids)[:5]}"
            )

        failure_uids = self.failure_keys[partition_id]
        for uid in new_uids:
            values = metrics_by_uid[uid]
            # Check exact equality instead of np.std == 0: partial failures create non-power-of-2
            # group sizes where float64 mean subtraction drifts from 0 (e.g. std([0.1] * 3) != 0).
            is_constant = math.isfinite(values[0]) and all(v == values[0] for v in values[1:])
            has_zero_signal = (len(values) > 1 or uid in failure_uids) and is_constant
            cache[uid] = float(values[0]) if has_zero_signal else None

        filtered = {uid: reward for uid, reward in cache.items() if reward is not None}
        return set(filtered), Counter(filtered.values())

    def _terminal_eviction_reasons(
        self, global_steps: int, partition_id: str
    ) -> tuple[set[str], set[str], set[str], Counter]:
        """Return ``(stale_uids, dapo_uids, failed_uids, dapo_counts)`` for terminal groups to evict."""
        del global_steps
        if partition_id == "val":
            return set(), set(), set(), Counter()

        dapo_uids, dapo_counts = self._dapo_filtered_keys(partition_id)
        failed_uids = set()
        if self.sync_refill_failed_groups:
            materializable_uids = {tq_schema.uid_of(k) for k in self.partitions[partition_id]}
            failed_uids = self.failure_keys[partition_id] - materializable_uids
        return set(), dapo_uids, failed_uids, dapo_counts

    def _evict_terminal_groups(
        self,
        global_steps: int,
        partition_id: str,
        eviction_reasons: tuple[set[str], set[str], set[str], Counter],
    ) -> tuple[set[str], int, int, dict]:
        """Evict terminal groups selected by any active policy exactly once."""
        stale_uids, dapo_uids, failed_uids, dapo_counts = eviction_reasons
        evicted_uids = stale_uids | dapo_uids | failed_uids
        if not evicted_uids:
            return set(), 0, 0, {}

        prefix = "training" if partition_id == "train" else "validation"
        metrics: dict = {}
        if stale_uids:
            prompt_steps = self.prompt_global_steps[partition_id]
            spans = np.array([global_steps - prompt_steps[uid] + 1 for uid in stale_uids], dtype=float)
            metrics.update(
                {
                    f"{prefix}/off_policy/evicted_samples": len(stale_uids),
                    f"{prefix}/off_policy/evicted_samples_staleness/mean": spans.mean(),
                    f"{prefix}/off_policy/evicted_samples_staleness/max": spans.max(),
                    f"{prefix}/off_policy/evicted_samples_staleness/min": spans.min(),
                }
            )
        if dapo_uids:
            metrics[f"{prefix}/filter_groups/evicted_samples"] = len(dapo_uids)
            metrics[DAPO_FILTERED_REWARD_COUNTS_KEY] = dict(dapo_counts)
        if failed_uids:
            metrics[f"{prefix}/rollout_failure/evicted_samples"] = len(failed_uids)

        self._clear_groups(partition_id, evicted_uids)
        return evicted_uids, len(stale_uids), len(dapo_uids), metrics

    def _poll_and_evict(self, global_steps: int, partition_id: str) -> tuple[set[str], dict, int, int]:
        """Refresh TQ metadata, evict terminal groups, and return ``(sampleable, metrics, dapo_cnt, failed_cnt)``."""
        self._sync_metadata_from_transfer_queue()
        reasons = self._terminal_eviction_reasons(global_steps, partition_id)
        stale_uids, dapo_uids, failed_uids, _ = reasons
        sampleable_keys = (self.finished_keys[partition_id] | self.failure_keys[partition_id]) - (
            stale_uids | dapo_uids | failed_uids
        )
        _, _, dapo_count, metrics = self._evict_terminal_groups(global_steps, partition_id, reasons)
        return sampleable_keys, metrics, dapo_count, len(failed_uids)

    def _select_prompt_uids(
        self, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> tuple[list[str], dict[str, dict], dict[str, int]]:
        prompt_steps = dict(self.prompt_global_steps[partition_id])
        partition_snapshot = dict(self.partitions[partition_id])
        ordered = sorted(sampleable_keys, key=lambda key: prompt_steps[key])
        return ordered[:batch_size], partition_snapshot, prompt_steps

    def _materialize_batch(
        self, partition_id: str, selected_prompt_uids: list[str], partition_snapshot: dict[str, dict]
    ) -> KVBatchMeta:
        selected = set(selected_prompt_uids)
        # Trajectory keys are cleared by the trainer after training; prompt & session markers are cleared here.
        session_keys = [
            k
            for status_keys in self._session_status_sets()
            for k in status_keys[partition_id]
            if tq_schema.uid_of(k) in selected
        ]
        tq.kv_clear(partition_id=partition_id, keys=[*selected_prompt_uids, *session_keys])
        for status_keys in self._prompt_status_sets():
            status_keys[partition_id].difference_update(selected)
        for status_keys in self._session_status_sets():
            status_keys[partition_id].difference_update(session_keys)
        prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
        if prompt_rollout_n is not None:
            for uid in selected:
                prompt_rollout_n[partition_id].pop(uid, None)

        keys, tags = [], []
        for key, tag in partition_snapshot.items():
            if tq_schema.uid_of(key) in selected:
                keys.append(key)
                tags.append(tag)
        return KVBatchMeta(partition_id=partition_id, keys=keys, tags=tags)


# --------------------------------------------------------------------------- #
# Async dataloader actor
# --------------------------------------------------------------------------- #


class _RequestKind(Enum):
    SAMPLE = "sample"  # Consume ``batch_size`` groups.
    COUNT = "count"  # Report sampleable count without consuming.
    WAIT = "wait"  # Block until ``target_count`` groups are sampleable without consuming.


@dataclass
class _SampleRequest:
    kind: _RequestKind
    global_steps: int
    partition_id: str
    future: asyncio.Future
    batch_size: int = 0
    target_count: int = 0


class StreamingDataloaderAsync(StreamingDataloader):
    """Async rollout data actor: background coordinator maintaining a session watermark + TQ recovery.

    Custom async subclasses may additionally override ``poll_once`` and ``materialize_sampleable``.
    """

    _persist_prompt_fields = True
    _coordinator_exit_delay_s: float = 0.05

    def _init_replay_state(self, **kwargs) -> None:
        super()._init_replay_state(**kwargs)
        # Validation may start the coordinator before load_checkpoint establishes train state.
        self._train_state_ready = False
        self._validation_active = False
        self._staged_prompts: deque[TensorDict] = deque()
        self._pending_metrics: dict = {}
        self._pending_sample: _SampleRequest | None = None
        self._wakeup = asyncio.Event()
        self._coordinator_task: asyncio.Task | None = None
        self._coordinator_error: BaseException | None = None
        self._coordinator_exit_handle: asyncio.TimerHandle | None = None

    def _init_refill_policy(self) -> None:
        if self.max_off_policy_strategy == "wait" and self.max_off_policy_threshold == 1:
            raise ValueError(
                "max_off_policy_strategy=wait requires max_off_policy_threshold >= 2 in async trainers; "
                "use the drop strategy or the sync trainer for strictly on-policy sampling"
            )
        mode_cfg = self.config.trainer.v1.get(self.trainer_mode, {})
        train_batch_size = self.config.data.train_batch_size
        watermark_batches = float(mode_cfg.get("watermark_batches", 2))
        if watermark_batches <= 0:
            raise ValueError(f"watermark_batches must be positive, got {watermark_batches}")

        self.default_rollout_n = int(self.config.actor_rollout_ref.rollout.n)
        if self.default_rollout_n <= 0:
            raise ValueError(f"actor_rollout_ref.rollout.n must be positive, got {self.default_rollout_n}")
        self.watermark_sessions = round(watermark_batches * train_batch_size * self.default_rollout_n)
        if self.watermark_sessions < self.default_rollout_n:
            raise ValueError(
                f"watermark_batches={watermark_batches} resolves to {self.watermark_sessions} in-flight sessions, "
                f"which is fewer than one prompt group (rollout.n={self.default_rollout_n}); increase it for "
                f"train_batch_size={train_batch_size}"
            )

        # Only separate_async runs rollout concurrently with training and needs an outstanding-group cap.
        if self.trainer_mode != "separate_async":
            self.max_outstanding_groups = None
            return
        max_outstanding = mode_cfg.get("max_outstanding_batches", 4)
        if max_outstanding is None:
            self.max_outstanding_groups = None
            return
        max_outstanding = float(max_outstanding)
        if max_outstanding < watermark_batches:
            raise ValueError(
                f"max_outstanding_batches ({max_outstanding}) must be >= watermark_batches "
                f"({watermark_batches}), otherwise the in-flight watermark is never reached"
            )
        if max_outstanding < 1:
            raise ValueError("max_outstanding_batches must be >= 1 to allow a full training batch to become ready")
        self.max_outstanding_groups = round(max_outstanding * train_batch_size)
        if self.max_off_policy_threshold is not None and max_outstanding + 1 > self.max_off_policy_threshold:
            logger.warning(
                f"max_outstanding_batches={max_outstanding} lets steady-state staleness reach "
                f"max_off_policy_threshold={self.max_off_policy_threshold} when rollout outpaces training; "
                "expect off-policy drops or waits"
            )

    # ------------------------------------------------------------------ #
    # Trainer RPCs & Checkpointing
    # ------------------------------------------------------------------ #

    async def _execute_sample(
        self,
        global_steps: int,
        batch_size: int,
        partition_id: str,
        prompts: TensorDict | None,
    ) -> tuple[Any, dict, int]:
        return await self._submit_request(
            _RequestKind.SAMPLE, global_steps, partition_id, batch_size=batch_size, prompts=prompts
        )

    async def count_sampleable(self, global_steps: int) -> int:
        """Return how many train groups are sampleable after this pass's evictions, consuming none."""
        _, _, count = await self._submit_request(_RequestKind.COUNT, global_steps, "train")
        return count

    async def wait_sampleable(self, global_steps: int, target_count: int) -> dict:
        """Block until ``target_count`` train groups are sampleable, consuming none."""
        _, metrics, _ = await self._submit_request(_RequestKind.WAIT, global_steps, "train", target_count=target_count)
        return metrics

    def shutdown(self) -> None:
        exit_handle = getattr(self, "_coordinator_exit_handle", None)
        if exit_handle is not None:
            self._coordinator_exit_handle = None
            exit_handle.cancel()
        coordinator_task = getattr(self, "_coordinator_task", None)
        self._coordinator_task = None
        if coordinator_task is not None and not coordinator_task.done():
            coordinator_task.cancel()
        request = getattr(self, "_pending_sample", None)
        if request is not None:
            self._pending_sample = None
            if not request.future.done():
                request.future.cancel()
        super().shutdown()

    def state_dict(self) -> dict[str, Any]:
        """Return serializable async lookahead state (staged prompts not yet registered in TransferQueue)."""
        staged = getattr(self, "_staged_prompts", ())
        return {"staged_prompts": list(staged)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore async lookahead state saved by :meth:`state_dict`."""
        if not isinstance(state, dict):
            raise TypeError("StreamingDataloaderAsync state must be a dictionary.")
        staged_items = state.get("staged_prompts", [])
        if not isinstance(staged_items, list | tuple | deque):
            raise TypeError("staged_prompts must be a sequence.")
        restored_staged: deque[TensorDict] = deque()
        for item in staged_items:
            restored_staged.extend(_normalize_prompt_chunks(item, source="staged prompt"))
        self._staged_prompts = restored_staged

    def save_checkpoint(self, local_global_step_folder: str, global_steps: int) -> None:
        checkpoint_dir = os.path.abspath(local_global_step_folder)
        state_path = os.path.join(checkpoint_dir, _STREAMING_STATE_FILENAME)
        if not self._save_dataloader_state(local_global_step_folder):
            if os.path.exists(state_path):
                os.remove(state_path)
            return
        tq.save_checkpoint(
            os.path.join(checkpoint_dir, "transfer_queue"),
            metadata={"global_steps": global_steps},
        )
        state = self.state_dict()
        if state["staged_prompts"]:
            torch.save(state, state_path)
        elif os.path.exists(state_path):
            os.remove(state_path)

    def load_checkpoint(self, local_global_step_folder: str | None, global_steps: int) -> dict:
        self._train_state_ready = False
        self.global_steps = global_steps
        SkipManager.set_step(global_steps)
        self._staged_prompts = deque()
        if hasattr(self, "prompt_rollout_n"):
            self.prompt_rollout_n.clear()
        if local_global_step_folder is not None:
            checkpoint_dir = os.path.abspath(local_global_step_folder)
            self._load_dataloader_state(local_global_step_folder, require_file=True)
            tq_path = os.path.join(checkpoint_dir, "transfer_queue")
            if os.path.exists(tq_path):
                tq.load_checkpoint(tq_path)
            else:
                logger.warning(
                    f"Skipping TransferQueue restore because {tq_path} does not exist; "
                    "in-flight rollout state will not be recovered"
                )
            state_path = os.path.join(checkpoint_dir, _STREAMING_STATE_FILENAME)
            if os.path.exists(state_path):
                self.load_state_dict(torch.load(state_path, weights_only=False))
        self.train_dataloader_it = None
        self.input_exhausted = False
        if hasattr(self, "_dapo_classification_cache"):
            self._dapo_classification_cache.clear()
        if hasattr(self, "_pending_metrics"):
            self._pending_metrics.clear()

        skip = SkipManager.skip_instances.get("rollout_tq")
        replay_cached_prefix = False
        if skip is not None and skip.is_enabled():
            replay_cached_prefix = skip.configure_async_run(global_steps) == "replay"
            if replay_cached_prefix and ((tq.kv_list(partition_id="train") or {}).get("train") or self._staged_prompts):
                raise ValueError(
                    "Async skip.rollout_tq replay requires an empty train TransferQueue and no staged prompts "
                    "at the current training start; checkpointed outstanding groups cannot be matched to cached steps"
                )

        reissued = 0 if replay_cached_prefix else self._reissue_inflight_prompts()
        self._train_state_ready = True
        self._validation_active = False
        self._ensure_coordinator()
        self._wakeup.set()
        return {"streaming_dataloader/reissued_groups": float(reissued)}

    # ------------------------------------------------------------------ #
    # Background coordinator
    # ------------------------------------------------------------------ #

    async def _submit_request(
        self,
        kind: _RequestKind,
        global_steps: int,
        partition_id: str,
        *,
        batch_size: int = 0,
        target_count: int = 0,
        prompts: TensorDict | None = None,
    ) -> tuple[Any, dict, int]:
        self._ensure_coordinator()
        if self._pending_sample is not None:
            raise RuntimeError("Concurrent sample requests are not supported")
        self.global_steps = global_steps
        SkipManager.set_step(global_steps)
        self._validation_active = partition_id == "val"
        if prompts is not None:
            self._submit_batch_to_rollout(prompts, partition_id)

        future = asyncio.get_running_loop().create_future()
        self._pending_sample = _SampleRequest(
            kind=kind,
            global_steps=global_steps,
            partition_id=partition_id,
            future=future,
            batch_size=batch_size,
            target_count=target_count,
        )
        self._wakeup.set()
        return await future

    def _ensure_coordinator(self) -> None:
        coordinator_error = getattr(self, "_coordinator_error", None)
        if coordinator_error is not None:
            raise coordinator_error
        if self._coordinator_task is None or self._coordinator_task.done():
            self._wakeup = asyncio.Event()
            self._coordinator_task = asyncio.create_task(
                self._coordinator_loop(), name="streaming-dataloader-coordinator"
            )
            self._coordinator_task.add_done_callback(self._on_coordinator_done)

    def _exit_actor_after_coordinator_error(self) -> None:
        self._coordinator_exit_handle = None
        ray.actor.exit_actor()

    def _on_coordinator_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception() or RuntimeError("Streaming dataloader coordinator exited unexpectedly")
        self._coordinator_error = error
        request, self._pending_sample = self._pending_sample, None
        logger.critical(
            "Streaming dataloader coordinator failed; terminating the actor",
            exc_info=(type(error), error, error.__traceback__),
        )
        if request is not None and not request.future.done():
            request.future.set_exception(error)
            # Defer exit briefly so the awaiting RPC can serialize the real exception back to the trainer.
            delay = float(getattr(self, "_coordinator_exit_delay_s", 0.05))
            loop = asyncio.get_running_loop()
            self._coordinator_exit_handle = (
                loop.call_later(delay, self._exit_actor_after_coordinator_error)
                if delay > 0
                else loop.call_soon(self._exit_actor_after_coordinator_error)
            )
        else:
            self._exit_actor_after_coordinator_error()

    async def _coordinator_loop(self) -> None:
        while True:
            self._wakeup.clear()
            self._coordinator_step()
            try:
                await asyncio.wait_for(self._wakeup.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                pass

    def _coordinator_step(self) -> None:
        request = self._pending_sample
        if request is not None:
            self._serve_request(request)
            if not self._train_state_ready or request.partition_id != "train":
                return
        elif self._train_state_ready and not self._validation_active:
            _, metrics, _ = self.poll_once(self.global_steps, "train", 0)
            _accumulate_eviction_metrics(self._pending_metrics, metrics)
        else:
            return
        self._refill_to_watermark()

    def _finish_request(self, request: _SampleRequest, *, result=None, error: BaseException | None = None) -> None:
        self._pending_sample = None
        if not request.future.done():
            if error is not None:
                request.future.set_exception(error)
            else:
                request.future.set_result(result)

    def _serve_request(self, request: _SampleRequest) -> None:
        target = {
            _RequestKind.SAMPLE: request.batch_size,
            _RequestKind.WAIT: request.target_count,
            _RequestKind.COUNT: 0,
        }[request.kind]
        sampleable, metrics, ready = self.poll_once(request.global_steps, request.partition_id, target)
        if request.partition_id == "train":
            _accumulate_eviction_metrics(self._pending_metrics, metrics)

        if request.kind is not _RequestKind.COUNT and not ready:
            if (
                request.partition_id == "train"
                and self.input_exhausted
                and not getattr(self, "_staged_prompts", None)
                and not (self.pending_keys["train"] or self.running_keys["train"])
            ):
                logger.info(
                    "Custom training source drained; discarding %s remaining prompt groups (%s required).",
                    len(sampleable),
                    target,
                )
                self._clear_groups("train", sampleable)
                self._finish_request(request, error=DataLoaderExhausted())
            return

        try:
            if request.kind is _RequestKind.SAMPLE:
                batch = self.materialize_sampleable(
                    request.global_steps, request.partition_id, sampleable, request.batch_size
                )
                count = len(batch)
            else:
                batch, count = None, len(sampleable)

            if request.kind is _RequestKind.COUNT:
                # Counts carry no metrics; keep accrued evictions for the next sample/wait request.
                out_metrics = {}
            elif request.partition_id == "train":
                out_metrics = dict(self._pending_metrics)
                self._pending_metrics.clear()
            else:
                out_metrics = metrics
        except BaseException as error:
            self._finish_request(request, error=error)
            return

        self._finish_request(request, result=(batch, out_metrics, count))

    # ------------------------------------------------------------------ #
    # Async sampling hooks & watermark refill
    # ------------------------------------------------------------------ #

    def poll_once(self, global_steps: int, partition_id: str, target_count: int) -> tuple[set[str], dict, bool]:
        """Run one non-blocking metadata, eviction, and readiness pass."""
        sampleable_keys, metrics, _, _ = self._poll_and_evict(global_steps, partition_id)
        ready = self._has_enough_samples(global_steps, partition_id, target_count, sampleable_keys)
        return sampleable_keys, metrics, ready

    def materialize_sampleable(
        self, global_steps: int, partition_id: str, sampleable_keys: set[str], batch_size: int
    ) -> KVBatchMeta:
        """Materialize a batch from the sampleable set produced by the latest poll."""
        selected_uids, partition_snapshot, prompt_steps = self._select_prompt_uids(
            partition_id, sampleable_keys, batch_size
        )
        if (
            partition_id != "val"
            and self.max_off_policy_threshold is not None
            and self.max_off_policy_strategy == "drop"
        ):
            spans = [global_steps - prompt_steps[uid] + 1 for uid in selected_uids]
            assert all(span <= self.max_off_policy_threshold for span in spans), (
                f"drop strategy selected stale prompts: spans={spans}, threshold={self.max_off_policy_threshold}"
            )
        return self._materialize_batch(partition_id, selected_uids, partition_snapshot)

    def _stale_terminal_keys(self, global_steps: int, partition_id: str) -> set[str]:
        if partition_id == "val" or self.max_off_policy_threshold is None or self.max_off_policy_strategy != "drop":
            return set()
        prompt_steps = self.prompt_global_steps[partition_id]
        return {
            uid
            for uid in self.finished_keys[partition_id]
            if global_steps - prompt_steps[uid] + 1 > self.max_off_policy_threshold
        }

    def _dapo_candidate_uids(self, partition_id: str) -> set[str]:
        return self.finished_keys[partition_id]

    def _terminal_eviction_reasons(
        self, global_steps: int, partition_id: str
    ) -> tuple[set[str], set[str], set[str], Counter]:
        if partition_id == "val":
            return set(), set(), set(), Counter()
        stale_uids = self._stale_terminal_keys(global_steps, partition_id)
        dapo_uids, dapo_counts = self._dapo_filtered_keys(partition_id)
        return stale_uids, dapo_uids, set(self.failure_keys[partition_id]), dapo_counts

    def _has_enough_samples(
        self, global_steps: int, partition_id: str, batch_size: int, sampleable_keys: set[str]
    ) -> bool:
        if self.max_off_policy_threshold is not None and self.max_off_policy_strategy == "wait":
            for key in self.pending_keys[partition_id] | self.running_keys[partition_id]:
                if (global_steps - self.prompt_global_steps[partition_id][key] + 1) >= self.max_off_policy_threshold:
                    return False
        return len(sampleable_keys) >= batch_size

    def _prompt_rollout_n_for_chunk(self, chunk: TensorDict) -> int:
        """Return total rollout sessions required by a fetched prompt chunk."""
        rollout_ns = _extract_batch_rollout_ns(chunk)
        if rollout_ns is None:
            return self.default_rollout_n * len(chunk)
        return sum(rollout_ns)

    def _refill_to_watermark(self) -> int:
        staged = getattr(self, "_staged_prompts", None)
        if staged is None:
            staged = self._staged_prompts = deque()
        if self.input_exhausted and not staged:
            return 0
        skip = SkipManager.skip_instances.get("rollout_tq")
        if skip is not None and skip.is_enabled() and skip.is_async_replay_step(self.global_steps):
            return 0

        unfinished = self.unfinished_session_count("train", self.default_rollout_n)
        free_slots = max(0, self.watermark_sessions - unfinished)
        max_groups: int | None = None
        if self.max_outstanding_groups is not None:
            max_groups = max(0, self.max_outstanding_groups - self.outstanding_group_count("train"))
            if max_groups == 0:
                return 0

        admitted: list[TensorDict] = []
        admitted_sessions = 0
        admitted_groups = 0
        while True:
            if max_groups is not None and admitted_groups >= max_groups:
                break
            remaining_slots = free_slots - admitted_sessions
            pipeline_idle = (unfinished + admitted_sessions) == 0
            if remaining_slots <= 0 and not pipeline_idle:
                break

            if staged:
                candidate = staged.popleft()
                pieces = _normalize_prompt_chunks(candidate, source="staged prompt")
                for piece in reversed(pieces[1:]):
                    staged.appendleft(piece)
                candidate = pieces[0]
            else:
                if self.input_exhausted:
                    break
                try:
                    fetched = self._fetch_one_gen_batch()
                except DataLoaderExhausted:
                    if getattr(self, "_wakeup", None) is not None:
                        self._wakeup.set()
                    break
                pieces = _normalize_prompt_chunks(fetched, source="fetched training batch")
                for piece in reversed(pieces[1:]):
                    staged.appendleft(piece)
                candidate = pieces[0]

            prompt_n = self._prompt_rollout_n_for_chunk(candidate)
            if prompt_n <= remaining_slots or pipeline_idle:
                admitted.append(candidate)
                admitted_sessions += prompt_n
                admitted_groups += len(candidate)
            else:
                staged.appendleft(candidate)
                break

        if not admitted:
            return 0
        batch, explicit_rollout_ns = self._coalesce_train_chunks_with_rollout_ns(admitted)
        if explicit_rollout_ns is None:
            submitted = self._submit_batch_to_rollout(batch, "train")
        else:
            submitted = self._submit_batch_to_rollout(batch, "train", explicit_rollout_ns=explicit_rollout_ns)
        if self.input_exhausted and getattr(self, "_wakeup", None) is not None:
            self._wakeup.set()
        return submitted

    def outstanding_group_count(self, partition_id: str) -> int:
        """Count prompt groups dispatched but not yet consumed (in flight + terminal)."""
        return sum(len(status_keys[partition_id]) for status_keys in self._prompt_status_sets())

    def _prompt_target_rollout_n(self, partition_id: str, uid: str, default_rollout_n: int) -> int:
        """Return the target rollout_n for ``uid``, falling back to ``default_rollout_n``."""
        prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
        if prompt_rollout_n is not None and partition_id in prompt_rollout_n and uid in prompt_rollout_n[partition_id]:
            return prompt_rollout_n[partition_id][uid]
        return default_rollout_n

    def unfinished_session_count(self, partition_id: str, default_rollout_n: int | None = None) -> int:
        """Count session slots still occupied by pending or running prompt groups."""
        if default_rollout_n is None:
            default_rollout_n = self.default_rollout_n
        if default_rollout_n <= 0:
            raise RuntimeError(f"Invalid rollout_n={default_rollout_n}")
        terminal_sessions = self.finished_session_keys[partition_id] | self.failure_session_keys[partition_id]
        completed_by_uid = Counter(tq_schema.uid_of(key) for key in terminal_sessions)

        total = 0
        for uid in self.pending_keys[partition_id] | self.running_keys[partition_id]:
            rollout_n = self._prompt_target_rollout_n(partition_id, uid, default_rollout_n)
            if rollout_n <= 0:
                raise RuntimeError(f"Invalid rollout_n={rollout_n} for prompt {uid}")
            completed = completed_by_uid[uid]
            if completed > rollout_n:
                raise RuntimeError(
                    f"Prompt {uid} has inconsistent session progress: rollout_n={rollout_n}, completed={completed}"
                )
            total += rollout_n - completed
        return total

    # ------------------------------------------------------------------ #
    # In-flight checkpoint recovery
    # ------------------------------------------------------------------ #

    def _reissue_inflight_prompts(self, partition_id: str = "train") -> int:
        """Pack completed sessions at the tail and re-dispatch only missing sessions."""
        items = (tq.kv_list(partition_id) or {}).get(partition_id, {})
        default_n = self.default_rollout_n
        inflight_uids = [
            key
            for key, tag in items.items()
            if tq_schema.is_prompt_tag(tag) and tag.get("status") in tq_schema.PROMPT_INFLIGHT_STATUSES
        ]
        if not inflight_uids:
            return 0

        completed_by_uid: dict[str, set[int]] = {uid: set() for uid in inflight_uids}
        children_by_uid: dict[str, list[str]] = {uid: [] for uid in inflight_uids}
        for key, tag in items.items():
            uid = tq_schema.uid_of(key)
            if uid in children_by_uid and not tq_schema.is_prompt_tag(tag):
                children_by_uid[uid].append(key)
                if tq_schema.is_session_tag(tag) and tag.get("status") == tq_schema.SESSION_FINISHED:
                    completed_by_uid[uid].add(int(key.rsplit("_", 1)[1]))

        rollout_n_by_uid: dict[str, int] = {}
        missing_by_uid: dict[str, int] = {}
        for uid, completed in completed_by_uid.items():
            tag = items[uid]
            target_n = tq_schema.prompt_rollout_n(tag, default=default_n)
            limit_desc = (
                f"actor_rollout_ref.rollout.n={target_n}"
                if tag.get("rollout_n") is None
                else f"prompt rollout_n={target_n}"
            )
            if len(completed) > target_n:
                raise ValueError(
                    f"Prompt {uid} has {len(completed)} completed sessions in checkpoint, exceeding {limit_desc}"
                )
            rollout_n_by_uid[uid] = target_n
            missing_by_uid[uid] = target_n - len(completed)

        reissued_uids = [uid for uid in inflight_uids if missing_by_uid[uid]]
        for uid in reissued_uids:
            self._pack_finished_sessions(
                partition_id,
                uid,
                sorted(completed_by_uid[uid]),
                rollout_n_by_uid[uid],
                children_by_uid[uid],
                items,
            )

        tags = []
        prompt_rollout_n = getattr(self, "prompt_rollout_n", None)
        for uid in inflight_uids:
            tag = dict(items[uid])
            tag["status"] = tq_schema.PROMPT_PENDING if missing_by_uid[uid] else tq_schema.PROMPT_FINISHED
            # Keep original group age when retaining trajectories; restamp fully restarted groups.
            if not completed_by_uid[uid]:
                tag["global_steps"] = self.global_steps
            tags.append(tag)
            if prompt_rollout_n is not None and tag.get("rollout_n") is not None:
                prompt_rollout_n[partition_id][uid] = rollout_n_by_uid[uid]
        tq.kv_batch_put(keys=inflight_uids, partition_id=partition_id, tags=tags)

        if reissued_uids:
            batch = tq.kv_batch_get(keys=reissued_uids, partition_id=partition_id)
            tu.assign_non_tensor_stack(batch, "__rollout_n__", [missing_by_uid[uid] for uid in reissued_uids])
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            self.agent_loop_manager.generate_sequences(batch)
        return len(reissued_uids)

    @staticmethod
    def _pack_finished_sessions(partition_id, uid, completed_ids, rollout_n, child_keys, items) -> None:
        """Move retained sessions to ``[rollout_n - len(completed_ids), rollout_n)`` to free ``[0, missing)``."""
        missing_count = rollout_n - len(completed_ids)
        remap = {old: missing_count + i for i, old in enumerate(completed_ids)}
        session_keys: list[str] = []
        session_tags: list[dict] = []
        retained_trajectories: list[tuple[str, str, int, dict]] = []

        for key in child_keys:
            parsed = tq_schema.parse_trajectory_key(key)
            sid = parsed[1] if parsed is not None else int(key.rsplit("_", 1)[1])
            if sid not in remap:
                continue
            new_sid = remap[sid]
            tag = dict(items[key])
            if tq_schema.is_session_tag(tag):
                session_keys.append(tq_schema.session_key(uid, new_sid))
                session_tags.append(dict(tag, session_id=new_sid))
            else:
                if "session_id" in tag:
                    tag["session_id"] = new_sid
                retained_trajectories.append((key, tq_schema.trajectory_key(uid, new_sid, parsed[2]), new_sid, tag))

        # Group retained trajectories by their ready field set before batched reads:
        # kv_batch_get returns only fields shared by every key in the request.
        trajectory_puts: list[tuple[list[str], TensorDict | None, list[dict]]] = []
        if retained_trajectories:
            ready_fields_by_key = tq.kv_exists(
                keys=[old_key for old_key, _, _, _ in retained_trajectories],
                partition_id=partition_id,
            )
            groups_by_fields: dict[tuple[str, ...], list[tuple[str, str, int, dict]]] = defaultdict(list)
            for entry in retained_trajectories:
                field_names = tuple(ready_fields_by_key.get(entry[0], ()))
                groups_by_fields[field_names].append(entry)

            for field_names, entries in groups_by_fields.items():
                old_keys = [old_key for old_key, _, _, _ in entries]
                new_keys = [new_key for _, new_key, _, _ in entries]
                new_sids = [new_sid for _, _, new_sid, _ in entries]
                group_tags = [tag for _, _, _, tag in entries]
                fields: TensorDict | None = None
                if field_names:
                    fields = tq.kv_batch_get(
                        keys=old_keys,
                        partition_id=partition_id,
                        select_fields=list(field_names),
                    )
                    if "session_id" in fields:
                        value = fields["session_id"]
                        if isinstance(value, torch.Tensor):
                            if value.is_nested:
                                fields["session_id"] = torch.nested.as_nested_tensor(
                                    [
                                        torch.full_like(t, new_sid)
                                        for t, new_sid in zip(value.unbind(0), new_sids, strict=True)
                                    ],
                                    layout=value.layout,
                                )
                            else:
                                sid_tensor = torch.tensor(new_sids, dtype=value.dtype, device=value.device)
                                fields["session_id"] = (
                                    sid_tensor.reshape(-1, *([1] * (value.dim() - 1))).expand_as(value).clone()
                                )
                        else:
                            tu.assign_non_tensor_stack(fields, "session_id", new_sids)
                trajectory_puts.append((new_keys, fields, group_tags))

        if child_keys:
            tq.kv_clear(keys=child_keys, partition_id=partition_id)
        if session_keys:
            tq.kv_batch_put(keys=session_keys, partition_id=partition_id, tags=session_tags)
        for new_keys, fields, group_tags in trajectory_puts:
            if fields is not None:
                tq.kv_batch_put(keys=new_keys, partition_id=partition_id, fields=fields, tags=group_tags)
            else:
                tq.kv_batch_put(keys=new_keys, partition_id=partition_id, tags=group_tags)


# --------------------------------------------------------------------------- #
# Config & actor factories
# --------------------------------------------------------------------------- #


def resolve_gen_batch_size(config) -> int:
    """Resolve ``data.gen_batch_size`` (prompts per train dataloader fetch)."""
    configured = config.data.get("gen_batch_size", None)
    train_batch_size = config.data.train_batch_size
    filter_groups = config.algorithm.get("filter_groups", None)
    dapo_enabled = bool(filter_groups is not None and filter_groups.get("enable", False))
    sync_refill_failed = bool(config.trainer.v1.sampler.get("sync_refill_failed_groups", False))
    if config.trainer.v1.trainer_mode != "sync" or dapo_enabled or sync_refill_failed:
        if configured not in (None, 1):
            logger.warning(f"data.gen_batch_size={configured} is overridden to 1.")
        return 1
    if configured is None:
        return int(train_batch_size)
    if configured not in (1, train_batch_size):
        raise ValueError(
            f"Sync trainers require data.gen_batch_size to be 1 or train_batch_size ({train_batch_size}), "
            f"got {configured}"
        )
    return int(configured)


def resolve_streaming_dataloader_cls(config) -> type[StreamingDataloader]:
    """Return the dataloader class for the trainer mode, honoring ``trainer.v1.sampler.custom_sampler``."""
    is_sync = config.trainer.v1.trainer_mode == "sync"
    base_cls = StreamingDataloader if is_sync else StreamingDataloaderAsync
    custom_sampler = config.trainer.v1.sampler.get("custom_sampler", None)
    if custom_sampler is None or not (custom_sampler.get("path") and custom_sampler.get("name")):
        return base_cls
    cls = load_extern_type(custom_sampler.path, custom_sampler.name)
    mismatched_mode = is_sync and isinstance(cls, type) and issubclass(cls, StreamingDataloaderAsync)
    if not (isinstance(cls, type) and issubclass(cls, base_cls)) or mismatched_mode:
        raise TypeError(
            f"custom_sampler {custom_sampler.name!r} must subclass {base_cls.__name__} "
            f"for trainer_mode={config.trainer.v1.trainer_mode!r}"
        )
    return cls


StreamingDataloaderActor = ray.remote(max_concurrency=1)(StreamingDataloader)
StreamingDataloaderAsyncActor = ray.remote(max_concurrency=1)(StreamingDataloaderAsync)


def create_streaming_dataloader_actor_cls(config):
    """Wrap the resolved dataloader class as a single-concurrency Ray actor."""
    cls = resolve_streaming_dataloader_cls(config)
    if cls is StreamingDataloader:
        return StreamingDataloaderActor
    if cls is StreamingDataloaderAsync:
        return StreamingDataloaderAsyncActor
    return ray.remote(max_concurrency=1)(cls)
