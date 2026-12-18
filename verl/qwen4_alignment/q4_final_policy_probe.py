"""Score held-out prompts on the last published policy without another update."""

import json
import os
from pathlib import Path

import numpy as np
import transfer_queue as tq

from verl.utils.tensor import tensordict_utils as tu


def score_final_policy(trainer):
    version = trainer.total_training_steps
    probe_step = version + 1
    if trainer.global_steps != probe_step:
        raise RuntimeError("The training loop did not reach its last weight publication")

    rollout = trainer.config.actor_rollout_ref.rollout
    sampling = ("temperature", "top_p", "top_k")
    if (
        not rollout.calculate_log_probs
        or rollout.val_kwargs.n != 1
        or any(rollout[k] != rollout.val_kwargs[k] for k in sampling)
        or trainer.config.algorithm.rollout_correction.bypass_mode
    ):
        raise ValueError("The probe requires one response and the same independent scoring settings as training")

    views = next(iter(trainer.val_dataloader))
    count = trainer.config.data.train_batch_size
    if len(views["raw_prompt"]) < count:
        raise ValueError("The held-out batch has fewer prompts than the fixed probe requires")
    views["uid"] = np.array([f"q4-final-policy-{i}" for i in range(len(views["raw_prompt"]))], dtype=object)
    prompts = tu.get_tensordict(views)[:count]
    tu.assign_non_tensor_data(prompts, "validate", True)
    tu.assign_non_tensor_data(prompts, "global_steps", probe_step)

    trainer.on_sample_begin()
    batch, _, _ = trainer._sample_replay(
        global_steps=probe_step,
        partition_id="val",
        batch_size=count,
        prompts=prompts,
    )
    trainer.on_sample_end()
    try:
        if len(batch) != count:
            raise ValueError("The probe did not complete every held-out request")
        versions = [(tag.get("min_global_steps"), tag.get("max_global_steps")) for tag in batch.tags]
        if versions != [(version, version)] * count:
            raise ValueError(f"Probe trajectories used a different policy version: {versions}")

        batch = trainer._balance_batch(batch, metrics={})
        batch.extra_info["temperature"] = rollout.temperature
        trainer._compute_old_log_prob(batch, metrics={})
    finally:
        tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)

    root = Path(os.environ["Q4_EXACT_EVIDENCE"])
    evidence = dict(policy_version=version, score_step=probe_step, responses=count, rollout_versions=versions)
    (root / "final-policy-probe.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Q4_FINAL_POLICY_PROBE version={version} score_step={probe_step} responses={count}", flush=True)
