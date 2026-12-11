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
import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from omegaconf import OmegaConf

from verl.trainer.utils.skip.base_skip import BaseSkip, SkipAction, register_skip

if TYPE_CHECKING:
    from transfer_queue import KVBatchMeta


@register_skip("rollout_tq")
class RolloutTqSkip(BaseSkip):
    """Rollout skip for V1 TransferQueue-based trainer (``skip.rollout_tq``).

    Unlike V0's decorator pattern, V1's split architecture (submit prompts to TQ,
    then sample trajectories) uses the streaming dataloader sampling boundary:
    - Phase one (no cache): the sample decorator calls ``prepare_data`` after sampling a batch
    - Phase two (cache exists): the sample decorator calls ``load_v1_sample`` instead of live sampling

    When ``parameter_sync_step > 1`` (separate async), one global step performs multiple
    ``sample`` calls.  Each mini-batch is saved to a separate inner sub-directory
    ``{step}/{inner_idx}/`` so the full step is captured; on load all inner dirs are
    merged.  For ``parameter_sync_step == 1`` (sync / colocate async) the directory
    structure is (``{step}/{0}/tq_batch.pt``).
    """

    support_actions = [SkipAction.CACHE, SkipAction.REPEAT]
    meta_name = "meta.json"

    print_mark = "[RolloutTqSkip()] "
    tq_batch_name = "tq_batch.pt"

    def __init__(self, local_config, global_config):
        super().__init__(local_config, global_config)
        # prepare experiment info
        self.exp_name = global_config.trainer.get("experiment_name", "default_experiment_name")
        self.project_name = global_config.trainer.get("project_name", "default_project_name")
        self.n = int(OmegaConf.select(global_config, "actor_rollout_ref.rollout.n", default=0))
        gen_batch_size = OmegaConf.select(global_config, "data.gen_batch_size")
        if gen_batch_size is None:
            gen_batch_size = OmegaConf.select(global_config, "data.train_batch_size", default=0)
        self.gbs = int(gen_batch_size)
        self.response_length = OmegaConf.select(global_config, "data.max_response_length", default=0)
        self.prompt_length = OmegaConf.select(global_config, "data.max_prompt_length", default=0)

        self.parameter_sync_step = int(
            OmegaConf.select(
                global_config,
                f"trainer.v1.{global_config.trainer.v1.trainer_mode}.parameter_sync_step",
                default=1,
            )
        )
        self._load_request_step: int | None = None
        self._next_load_inner_idx = 0
        self._async_run_mode: str | None = None
        self._async_replay_end: int | None = None

    def _get_project_dump_dir(self) -> Path:
        dumped_dir = Path(self.dump_dir).expanduser().resolve()
        sub_dir = (
            f"{self.exp_name}_{self.project_name}"
            + f"/GBS{self.gbs}_N{self.n}_in{self.prompt_length}_out{self.response_length}"
        )
        dumped_dir = dumped_dir.joinpath(sub_dir).absolute()
        return dumped_dir

    def _get_step_dump_dir(self, step) -> Path:
        return self._get_project_dump_dir().joinpath(f"{step}").absolute()

    def _get_v1_inner_dir(self, step: int, inner_idx: int) -> Path:
        """Return the dump directory for one mini-batch within a step."""
        return self._get_step_dump_dir(step) / str(inner_idx)

    def _check_valid_v1_step(self, step: int) -> bool:
        """Check whether ALL inner dirs for *step* exist (complete cache)."""
        return all(
            self._check_valid_v1_step_path(self._get_v1_inner_dir(step, i)) for i in range(self.parameter_sync_step)
        )

    def _find_first_missing_inner(self, step: int) -> int:
        """Return the first inner index whose dir does not yet exist."""
        for i in range(self.parameter_sync_step):
            if not self._check_valid_v1_step_path(self._get_v1_inner_dir(step, i)):
                return i
        return -1  # all present

    def _check_valid_v1_step_path(self, path: Path) -> bool:
        """Check whether a V1-format cached batch (``tq_batch.pt``) exists at *path*."""
        if not path.is_dir():
            return False
        return (path / self.tq_batch_name).is_file() and (path / self.meta_name).is_file()

    def _get_available_steps_v1(self) -> list[int]:
        """Return sorted list of steps that have V1-format cached data."""
        result: list[int] = []
        project_dir = self._get_project_dump_dir()
        if not project_dir.is_dir():
            return result
        for child in project_dir.iterdir():
            if not child.is_dir():
                continue
            try:
                step = int(child.name)
            except ValueError:
                continue
            if not self._check_valid_v1_step(step):
                continue
            result.append(step)
        return sorted(result)

    def _resolve_load_step_v1(self, step: int) -> int:
        """Return the actual step to load from for V1 path, or -1 if none available.

        - ``cache``: exact step match
        - ``repeat``: closest available step (prefer smaller, then larger)
        """
        if self._check_valid_v1_step(step):
            return step
        if self.action == SkipAction.REPEAT:
            available = self._get_available_steps_v1()
            if not available:
                return -1
            smaller = [s for s in available if s < step]
            if smaller:
                return smaller[-1]
            larger = [s for s in available if s > step]
            if larger:
                return larger[0]
        return -1

    def has_v1_cache(self, step: int) -> bool:
        """V1 phase check: whether cached TQ batch data exists for *step*.

        Returns True -> phase two (load from disk).
        Returns False -> phase one (normal rollout + save).
        """
        return self._resolve_load_step_v1(step) != -1

    def configure_async_run(self, start_step: int) -> str:
        """Choose one fail-closed cache mode for an async run.

        Streaming prefetch makes sparse cache hits ambiguous: prompts consumed from the
        dataloader are not tied to the trainer step that eventually samples them. Async
        cache steps must therefore be a contiguous prefix from ``start_step``, and that
        prefix must be either fully cached (replay) or entirely uncached (capture).
        """
        steps = sorted({step for step in self.steps if step >= start_step})
        if not steps:
            self._async_run_mode = "disabled"
            self._async_replay_end = None
            return self._async_run_mode

        expected = list(range(start_step, steps[-1] + 1))
        if steps != expected:
            raise ValueError(
                "Async skip.rollout_tq steps must be a contiguous prefix from the current training step "
                f"{start_step}, got {steps}"
            )

        partially_cached = any(self._has_any_v1_cache(step) and not self._check_valid_v1_step(step) for step in steps)
        cache_hits = [self.has_v1_cache(step) for step in steps]
        if partially_cached or (any(cache_hits) and not all(cache_hits)):
            raise ValueError(
                "Async skip.rollout_tq requires its contiguous step prefix to be either fully cached "
                "or entirely uncached; partial caches and cache gaps are unsupported"
            )

        self._async_run_mode = "replay" if all(cache_hits) else "capture"
        self._async_replay_end = steps[-1] if self._async_run_mode == "replay" else None
        return self._async_run_mode

    def _has_any_v1_cache(self, step: int) -> bool:
        return any(
            self._check_valid_v1_step_path(self._get_v1_inner_dir(step, inner_idx))
            for inner_idx in range(self.parameter_sync_step)
        )

    def should_load_v1_sample(self, step: int, trainer_mode: str) -> bool:
        if step not in self.steps:
            return False
        if trainer_mode == "sync":
            return self.has_v1_cache(step)
        if self._async_run_mode is None:
            raise RuntimeError("Async skip.rollout_tq must be configured before sampling")
        return (
            self._async_run_mode == "replay" and self._async_replay_end is not None and step <= self._async_replay_end
        )

    def is_async_replay_step(self, step: int) -> bool:
        return (
            self._async_run_mode == "replay"
            and self._async_replay_end is not None
            and step in self.steps
            and step <= self._async_replay_end
        )

    def meet_precondition(self, step: int, *args, **kwargs) -> bool:
        """Phase two: whether cached data exists and should be loaded/injected."""
        return self.has_v1_cache(step)

    def should_save(self, step: int, partition_id: str = "train") -> bool:
        """Phase one: whether the sampled batch should be saved to disk."""
        return partition_id == "train" and not self.has_v1_cache(step)

    def maybe_load_and_inject(self, step: int, new_prompt_uids: list[str], partition_id: str = "train") -> bool:
        """Phase two: load cached data and inject into TransferQueue if cache exists.

        Convenience wrapper that combines ``meet_precondition`` + ``load_dump_data``.
        Returns ``True`` if cached data was injected (caller should skip real rollout),
        ``False`` otherwise.

        Args:
            step: Current training step.
            new_prompt_uids: Freshly generated uids for the current batch.
            partition_id: TQ partition (``"train"`` or ``"val"``).
        """
        if not self.meet_precondition(step):
            print(
                f"{self.print_mark}\033[33mNo cached data found for step {step}. "
                f"The trainer will generate and dump the data.\033[0m",
                flush=True,
            )
            return False
        self.load_dump_data(
            step=step,
            new_prompt_uids=new_prompt_uids,
            global_steps=step,
            partition_id=partition_id,
        )
        return True

    def prepare_data(self, step: int, batch, global_steps: int) -> None:
        """Phase one: read batch from TransferQueue and save to disk.

        When ``parameter_sync_step > 1``, each ``sample`` call saves its mini-batch
        to ``{step}/{inner_idx}/``.  The first missing inner index is used so that
        repeated calls within the same step fill successive sub-directories.

        Args:
            step: Current training step (used as dump directory name).
            batch: :class:`transfer_queue.KVBatchMeta` sampled by the V1 dataloader.
            global_steps: Current ``global_steps`` for metadata.
        """
        import transfer_queue as tq

        # Determine which inner index to save to (-1 means all present, shouldn't happen)
        inner_idx = self._find_first_missing_inner(step)
        if inner_idx == -1:
            return
        save_dir = self._get_v1_inner_dir(step, inner_idx)
        save_dir.mkdir(parents=True, exist_ok=True)

        # Read all trajectory fields from TQ
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id)

        save_payload = {
            "tensordict": data,
            "tags": batch.tags,
            "keys": list(batch.keys),
            "global_steps": global_steps,
        }
        torch.save(save_payload, save_dir / self.tq_batch_name)

        meta_path = save_dir / self.meta_name
        meta_path.write_text(json.dumps({"global_steps": global_steps, "num_trajectories": len(batch.keys)}))
        print(
            f"{self.print_mark}\033[33mDump TQ batch at step {step} "
            f"({len(batch.keys)} trajectories) to {save_dir}\033[0m",
            flush=True,
        )

    def load_v1_sample(
        self,
        step: int,
        new_prompt_uids: list[str],
        global_steps: int,
        partition_id: str = "train",
    ) -> "KVBatchMeta":
        """Load exactly one cached inner batch for one actor ``sample`` call."""
        if self._load_request_step != step:
            self._load_request_step = step
            self._next_load_inner_idx = 0
        if self._next_load_inner_idx >= self.parameter_sync_step:
            raise RuntimeError(
                f"{self.print_mark}Received more than {self.parameter_sync_step} sample calls for cached step {step}"
            )

        inner_idx = self._next_load_inner_idx
        result = self.load_dump_data(
            step=step,
            new_prompt_uids=new_prompt_uids,
            global_steps=global_steps,
            partition_id=partition_id,
            inner_indices=[inner_idx],
            mark_prompts_finished=False,
        )
        self._next_load_inner_idx += 1
        return result

    def load_dump_data(
        self,
        step: int,
        new_prompt_uids: list[str],
        global_steps: int,
        partition_id: str = "train",
        *,
        inner_indices: list[int] | None = None,
        mark_prompts_finished: bool = True,
    ) -> "KVBatchMeta":
        """Phase two: load cached data from disk and inject into TransferQueue.

        Maps saved trajectories to new prompt uids in order.  Every cached row of a
        mapped group is replayed exactly once with its original
        ``{session_id, index}`` identity: agentic sessions that emitted several rows
        keep all of them, and the session's final output stays the row with the
        largest index.  Rows are never relabelled, dropped, duplicated, or fabricated
        to satisfy ``rollout.n``; a group whose sessions failed simply replays fewer
        rows.  The TensorDict ``uid`` field is rewritten to the new prompt uid so
        key-based and field-based GRPO grouping agree.

        Args:
            step: Current training step.
            new_prompt_uids: Freshly generated uids for the current batch.
            global_steps: Current trainer step. Cached model-version tags are shifted
                by the difference between this step and the loaded cache step.
            partition_id: TQ partition (``"train"`` or ``"val"``).
        """
        import transfer_queue as tq
        from transfer_queue import KVBatchMeta

        from verl.trainer.ppo.v1 import tq_schema

        load_step = self._resolve_load_step_v1(step)
        if load_step == -1:
            raise FileNotFoundError(
                f"{self.print_mark}No dump data found for step {step} under {self._get_project_dump_dir()}"
            )

        # Load all inner dirs by default; direct actor replay loads one per sample call.
        if inner_indices is None:
            inner_indices = list(range(self.parameter_sync_step))
        old_keys: list = []
        old_tags: list = []
        data_list: list = []
        for inner_idx in inner_indices:
            inner_dir = self._get_v1_inner_dir(load_step, inner_idx)
            payload = torch.load(inner_dir / self.tq_batch_name, weights_only=False)
            data_list.append(payload["tensordict"])
            old_keys.extend(payload["keys"])
            old_tags.extend(payload["tags"])

        if len(data_list) > 1:
            from verl.utils.tensor.tensordict_utils import concat_tensordict

            data = concat_tensordict(data_list)
        else:
            data = data_list[0]

        # Group saved trajectories by parent uid.  V1 sampling does NOT guarantee
        # keys are sorted by uid prefix, so parse every key and group explicitly.
        # The key contract is shared with ``compute_advantage_for_multi_trajectories``.
        parsed_rows: list[tuple[str, int, int]] = []
        uid_to_indices: dict[str, list[int]] = {}
        for idx, key in enumerate(old_keys):
            try:
                parsed = tq_schema.parse_trajectory_key(key)
            except ValueError as e:
                raise ValueError(f"Non-numeric session_id/index in trajectory key: {key!r}") from e
            if parsed is None:
                raise ValueError(
                    f"Unexpected trajectory key format: {key!r}, expected '{{uid}}_{{session_id}}_{{index}}'"
                )
            parsed_rows.append(parsed)
            uid_to_indices.setdefault(parsed[0], []).append(idx)
        # Deterministic replay order within each group: by original (session_id, index).
        groups = [
            sorted(indices, key=lambda i: (parsed_rows[i][1], parsed_rows[i][2])) for indices in uid_to_indices.values()
        ]

        if not groups:
            raise RuntimeError(
                f"{self.print_mark}No trajectory groups found in cached data ({len(old_keys)} keys) at step {load_step}"
            )

        num_cached_groups = len(groups)
        num_prompts = len(new_prompt_uids)
        if num_cached_groups < num_prompts:
            print(
                f"{self.print_mark}\033[33mCached {num_cached_groups} prompt groups but need {num_prompts} "
                f"prompts; will cycle through available groups to fill\033[0m",
                flush=True,
            )
        elif num_cached_groups > num_prompts:
            print(
                f"{self.print_mark}\033[33mCached {num_cached_groups} prompt groups but only need {num_prompts} "
                f"prompts; using first {num_prompts} groups\033[0m",
                flush=True,
            )

        # Build new keys/tags: map each new uid to a cached group.
        # If cached groups < new prompts, cycle through groups (modulo).
        new_keys = []
        new_tags = []
        new_row_uids: list[str] = []
        traj_indices: list[int] = []
        version_offset = global_steps - load_step
        for prompt_idx, new_uid in enumerate(new_prompt_uids):
            group = groups[prompt_idx % num_cached_groups]
            for traj_idx in group:
                _, session_id, index = parsed_rows[traj_idx]
                traj_indices.append(traj_idx)
                new_keys.append(tq_schema.trajectory_key(new_uid, session_id, index))
                new_row_uids.append(new_uid)
                tag = dict(old_tags[traj_idx])
                tag["global_steps"] = global_steps
                for version_key in ("min_global_steps", "max_global_steps"):
                    tag[version_key] += version_offset
                tag.pop("is_prompt", None)
                new_tags.append(tag)

        # NestedTensor (jagged prompts/responses) does not support indexing or slicing
        # on dim=0.  Use index_select_tensor_dict which unbinds, selects, and rebuilds.
        from verl.utils.tensor.tensordict_utils import index_select_tensor_dict

        new_fields = index_select_tensor_dict(data, traj_indices)

        # Keep the TensorDict ``uid`` field consistent with the new TQ keys: GRPO
        # baselines group by ``data.non_tensor_batch["uid"]`` while
        # ``compute_advantage_for_multi_trajectories`` parses the TQ key, so both
        # grouping paths must agree on the new uid.
        if "uid" in new_fields:
            from tensordict import NonTensorData, NonTensorStack

            new_fields["uid"] = NonTensorStack.from_list([NonTensorData(uid) for uid in new_row_uids])

        # Write trajectory data to TQ
        tq.kv_batch_put(
            keys=new_keys,
            fields=new_fields,
            tags=new_tags,
            partition_id=partition_id,
        )

        if mark_prompts_finished:
            # Normal sampling needs prompt markers; direct cache return does not.
            prompt_tags = [tq_schema.prompt_tag(tq_schema.PROMPT_FINISHED, global_steps)] * len(new_prompt_uids)
            tq.kv_batch_put(
                keys=new_prompt_uids,
                partition_id=partition_id,
                tags=prompt_tags,
            )

        print(
            f"{self.print_mark}\033[33mInjected {len(new_keys)} cached trajectories "
            f"from step {load_step} ({len(new_prompt_uids)} prompts) "
            f"into TQ partition '{partition_id}' at current step {step}\033[0m",
            flush=True,
        )
        return KVBatchMeta(partition_id=partition_id, keys=new_keys, tags=new_tags)
