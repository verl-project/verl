# TRIAGE

Last updated: 12/15/2026.

[TRIAGE](https://arxiv.org/abs/2610.07043) helps stabilize PPO training when the learner
and the rollout policy assign different probabilities to sampled tokens. We observed this
with NVFP4 rollouts on Qwen3-30B-A3B-Base.

## Usage

Add these overrides to a GRPO command.

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=triage \
actor_rollout_ref.rollout.calculate_log_probs=True
```

For bypass PPO-clip, also set `algorithm.rollout_correction.bypass_mode=True` and keep
`loss_mode=triage`. The PPO ratio uses the rollout policy directly, so Gate applies
without an extra importance weight. Bypass requires `loss_type=ppo_clip` and
`rollout_rs=null` under `algorithm.rollout_correction`.

Our Qwen3-30B-A3B runs used `actor_rollout_ref.actor.loss_agg_mode=token-mean`
and token-level truncated importance sampling (`algorithm.rollout_correction.rollout_is=token`,
`algorithm.rollout_correction.rollout_is_threshold=2.0`). The thresholds below are the defaults
under `actor_rollout_ref.actor.policy_loss.triage`. Other models and training setups may need different values.

## How it works

The gap is the current learner log probability minus the rollout log probability for the same token.
Segments start at the first valid response token. Masked positions keep their place but do not
contribute to segment means.

- **Gate** examines 64-token segments with negative mean advantage. If the mean gap is below
  `-0.15` or `-0.45`, the corresponding weight is `0.3` or `0.1`. One token with a gap below
  `-1.5` gives a weight of `0.55`, and two or more give `0.1`. Gate applies the smaller weight
  only to tokens with a negative gap. It then rescales the weights to average one per response
  before combining them with any importance weights. Gradients do not flow through Gate.
- **Repair** brings the learner closer to the rollout policy in 128-token segments with positive
  mean advantage and a mean gap below `-0.03`. A one-sided pseudo-Huber penalty on the segment
  mean gives every valid token in that segment the same correction. The penalty is averaged over
  all nonempty Repair segments in the optimizer update across data-parallel ranks. Its coefficient
  defaults to `0.015`. Setting `repair_coef=0` skips both Repair and the segment count reduction.
