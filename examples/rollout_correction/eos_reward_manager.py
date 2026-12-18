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
"""Custom NaiveRewardManager enforcing native-EOS completion for 32K math RL recipes.

Loaded via ``reward.reward_manager.source=importlib`` alongside ``reward.preset=math_dapo``:
- Resolves all effective native EOS token IDs from both ``tokenizer.eos_token_id`` and the
  model's ``generation_config.json`` (e.g., Qwen3's ``<|endoftext|>`` and ``<|im_end|>``).
- Inspects ``valid_response_ids[-1]`` directly in ``run_single`` *before* ``skip_special_tokens=True``
  detokenization strips special tokens, catching ``max_tokens`` truncation, ``max_model_len``
  truncation, and agent-loop length slicing in O(1) without decoding truncated 32K responses.
- Assigns ``reward.reward_kwargs.missing_eos_reward`` (default ``-1.0`` for ``[-1, +1]``
  ``math_dapo``; set ``0.0`` for binary verifiers or ``null`` to disable) to unfinished rollouts.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.utils.misc.fs import copy_to_local
from verl.utils.tensor.model import get_generation_config


def _collect_int_ids(raw: Any, out: set[int]) -> None:
    """Append valid non-boolean integer token IDs from an int or sequence into ``out``."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        out.add(raw)
    elif isinstance(raw, list | tuple | set):
        for item in raw:
            if isinstance(item, int) and not isinstance(item, bool):
                out.add(item)


def resolve_eos_token_ids(config: Any, tokenizer: Any, *, fetch_remote: bool = True) -> frozenset[int]:
    """Collect effective native EOS token IDs from ``tokenizer`` and ``generation_config``."""
    eos_ids: set[int] = set()
    _collect_int_ids(getattr(tokenizer, "eos_token_id", None), eos_ids)

    candidates: list[str] = []
    for raw_path in (
        getattr(tokenizer, "name_or_path", None),
        OmegaConf.select(config, "actor_rollout_ref.model.path", default=None) if config is not None else None,
    ):
        if isinstance(raw_path, str) and raw_path and raw_path not in candidates:
            candidates.append(raw_path)

    trust_remote_code = bool(
        OmegaConf.select(config, "actor_rollout_ref.model.trust_remote_code", default=False)
        if config is not None
        else False
    )
    for path in candidates:
        if os.path.isdir(path):
            for filename in ("generation_config.json", "config.json"):
                cfg_file = os.path.join(path, filename)
                if os.path.isfile(cfg_file):
                    try:
                        with open(cfg_file, encoding="utf-8") as f:
                            _collect_int_ids(json.load(f).get("eos_token_id"), eos_ids)
                    except (OSError, ValueError, AttributeError):
                        pass
        elif fetch_remote:
            try:
                gen_cfg = get_generation_config(copy_to_local(path), trust_remote_code=trust_remote_code)
                if gen_cfg is not None:
                    _collect_int_ids(getattr(gen_cfg, "eos_token_id", None), eos_ids)
            except Exception:
                pass
    return frozenset(eos_ids)


class EOSNaiveRewardManager(NaiveRewardManager):
    """``NaiveRewardManager`` subclass that penalizes responses not terminating on a native EOS token."""

    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(
            config=config,
            tokenizer=tokenizer,
            compute_score=compute_score,
            reward_router_address=reward_router_address,
            reward_model_tokenizer=reward_model_tokenizer,
        )
        reward_kwargs = (
            config.reward.get("reward_kwargs") if config is not None and "reward" in config else None
        ) or {}
        raw_missing_eos = reward_kwargs.get("missing_eos_reward", -1.0)
        self.missing_eos_reward: float | None = None if raw_missing_eos is None else float(raw_missing_eos)

        ignore_eos = bool(
            OmegaConf.select(config, "actor_rollout_ref.rollout.ignore_eos", default=False)
            if config is not None
            else False
        )
        if self.missing_eos_reward is not None and ignore_eos:
            raise ValueError("missing_eos_reward requires actor_rollout_ref.rollout.ignore_eos=False")

        self.eos_token_ids = resolve_eos_token_ids(config, tokenizer, fetch_remote=self.missing_eos_reward is not None)
        if self.missing_eos_reward is not None and not self.eos_token_ids:
            raise ValueError(
                "EOSNaiveRewardManager could not resolve any native eos_token_id from tokenizer or generation_config."
            )

    async def run_single(self, data: DataProto) -> dict[str, Any]:
        """Score one trajectory, short-circuiting unfinished (non-EOS) responses when configured."""
        last = data[-1:]
        data_item = last[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = (
            int(data_item.batch["attention_mask"][-response_length:].sum()) if response_length else 0
        )
        valid_response_ids = response_ids[:valid_response_length]

        ended_with_eos = bool(valid_response_ids.numel() > 0 and int(valid_response_ids[-1]) in self.eos_token_ids)
        if self.missing_eos_reward is not None and not ended_with_eos:
            score = float(self.missing_eos_reward)
            return {
                "reward_score": score,
                "reward_extra_info": {
                    "score": score,
                    "acc": False,
                    "pred": "[INVALID]",
                },
            }

        # Isolate extra_info per sample before delegating so concurrent rollouts never share mutations.
        isolated_extra = dict(data_item.non_tensor_batch.get("extra_info") or {})
        isolated_extra["ended_with_eos"] = ended_with_eos
        extra_arr = np.empty(1, dtype=object)
        extra_arr[0] = isolated_extra
        isolated = DataProto(
            batch=last.batch,
            non_tensor_batch={**last.non_tensor_batch, "extra_info": extra_arr},
            meta_info=last.meta_info,
        )
        result = await super().run_single(isolated)
        if self.missing_eos_reward is not None:
            extra_out = result["reward_extra_info"]
            extra_out.setdefault("score", float(result["reward_score"]))
            extra_out.setdefault("acc", bool(result["reward_score"] > 0))
            extra_out.setdefault("pred", "")
        return result


def _resolve_validation_jsonl(target_path: str | Path) -> tuple[Path, Path | None]:
    """Resolve a validation JSONL file (and default ``summary.json`` path when given a directory)."""
    path = Path(target_path)
    if path.is_file():
        return path, None
    if not path.is_dir():
        raise FileNotFoundError(f"Validation output path does not exist: {path}")

    candidates = sorted(path.glob("*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No validation *.jsonl files found under directory: {path}")

    numeric = [(int(p.stem), p) for p in candidates if p.stem.isdigit()]
    chosen = max(numeric, key=lambda item: item[0])[1] if numeric else candidates[-1]
    return chosen, path / "summary.json"


def _parse_session_key(raw_uid: str, fallback_idx: int) -> tuple[str, int, int]:
    """Parse ``{problem_uid}_{session_id}_{turn_idx}`` trajectory keys emitted by V1 ``PPOTrainer``."""
    parts = raw_uid.rsplit("_", 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0], int(parts[1]), int(parts[2])
    return raw_uid, fallback_idx, 0


def _majority_vote_accuracy(rows: list[dict[str, Any]]) -> float:
    """Compute exact whole-cohort majority-vote accuracy with uniform tie-breaking across modal predictions."""
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        groups[row["pred"]].append(int(row["acc"]))
    largest = max(len(vals) for vals in groups.values())
    winners = [sum(vals) / len(vals) for vals in groups.values() if len(vals) == largest]
    return sum(winners) / len(winners)


def summarize_validation_jsonl(
    target_path: str | Path,
    *,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Compute exact whole-cohort ``Mean@n``, ``Pass@n``, and ``Maj@n`` from a dumped validation JSONL.

    Unlike ``process_validation_metrics`` (which logs per-``data_source`` bootstrap estimates with replacement),
    this helper evaluates the exact empirical ``n``-sample cohort per problem across the entire benchmark file
    written by ``trainer.validation_data_dir``.
    """
    jsonl_path, default_out = _resolve_validation_jsonl(target_path)
    out_path = Path(output_json) if output_json is not None else default_out

    # Deduplicate multi-turn trajectories by keeping the highest turn index per (problem_uid, session_id).
    session_records: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    problem_order: list[str] = []
    seen_problems: set[str] = set()

    with jsonl_path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            raw_uid = str(record.get("uid", f"problem_{idx}"))
            problem_uid, session_id, turn_idx = _parse_session_key(raw_uid, idx)
            if problem_uid not in seen_problems:
                seen_problems.add(problem_uid)
                problem_order.append(problem_uid)

            raw_acc = record.get("acc")
            acc = bool(raw_acc) if raw_acc is not None else bool(float(record.get("score", 0.0)) > 0.0)
            raw_pred = record.get("pred")
            pred = "[INVALID]" if raw_pred is None else str(raw_pred)

            key = (problem_uid, session_id)
            prev = session_records.get(key)
            if prev is None or turn_idx >= prev[0]:
                session_records[key] = (turn_idx, {"acc": acc, "pred": pred})

    if not problem_order:
        raise ValueError(f"Validation JSONL is empty: {jsonl_path}")

    by_problem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (problem_uid, _session_id), (_turn_idx, payload) in sorted(session_records.items(), key=lambda item: item[0]):
        by_problem[problem_uid].append(payload)

    counts = {uid: len(by_problem[uid]) for uid in problem_order}
    unique_counts = sorted(set(counts.values()))
    if len(unique_counts) != 1 or unique_counts[0] <= 0:
        raise ValueError(
            f"Expected a uniform positive number of responses per problem in {jsonl_path}, got counts={unique_counts}"
        )

    n = unique_counts[0]
    num_problems = len(problem_order)
    mean_sum = 0.0
    pass_sum = 0.0
    maj_sum = 0.0
    for uid in problem_order:
        rows = by_problem[uid]
        mean_sum += sum(int(r["acc"]) for r in rows) / n
        pass_sum += float(any(r["acc"] for r in rows))
        maj_sum += _majority_vote_accuracy(rows)

    mean_val = mean_sum / num_problems
    pass_val = pass_sum / num_problems
    maj_val = maj_sum / num_problems
    summary: dict[str, Any] = {
        "source_jsonl": str(jsonl_path),
        "num_problems": num_problems,
        "num_responses": num_problems * n,
        "n": n,
        "mean": mean_val,
        f"pass@{n}": pass_val,
        f"maj@{n}": maj_val,
        "mean_pct": round(mean_val * 100.0, 4),
        f"pass@{n}_pct": round(pass_val * 100.0, 4),
        f"maj@{n}_pct": round(maj_val * 100.0, 4),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint to summarize whole-cohort offline evaluation metrics from ``validation_data_dir``."""
    parser = argparse.ArgumentParser(description="Summarize exact Mean@n / Pass@n / Maj@n from validation JSONL.")
    parser.add_argument(
        "--summarize-eval",
        required=True,
        help="Path to a validation_data_dir directory or a specific <step>.jsonl file.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write summary JSON (defaults to <dir>/summary.json when given a directory).",
    )
    args = parser.parse_args()
    summary = summarize_validation_jsonl(args.summarize_eval, output_json=args.output_json)
    n = summary["n"]
    print(
        f"[offline_eval] file={summary['source_jsonl']} "
        f"problems={summary['num_problems']} responses={summary['num_responses']} (n={n}) | "
        f"Mean@{n}={summary['mean'] * 100.0:.2f}% | "
        f"Pass@{n}={summary[f'pass@{n}'] * 100.0:.2f}% | "
        f"Maj@{n}={summary[f'maj@{n}'] * 100.0:.2f}%"
    )


if __name__ == "__main__":
    main()
