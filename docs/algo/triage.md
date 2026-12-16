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

### Qwen3-30B-A3B with NVFP4 routed experts in all 48 layers

Follow the [NVFP4 setup](https://github.com/verl-project/verl/tree/main/examples/real_nvfp4)
and export `MODEL_PATH`, `TRAIN_FILE`, `TEST_FILE` and a fresh `EXP_NAME`. The launcher normally
keeps the first two and last four layers in BF16. Run this command from the repository root
to use NVFP4 for their routed experts as well, during both Megatron training and vLLM rollout.

```bash
PRECISION_MODE=real_nvfp4 bash examples/real_nvfp4/run_qwen3_30b_megatron.sh \
  actor_rollout_ref.actor.policy_loss.loss_mode=triage \
  actor_rollout_ref.actor.megatron.override_transformer_config.first_last_layers_bf16=False \
  actor_rollout_ref.rollout.quantization.ignore=[] \
  reward.custom_reward_function.path=examples/rewards/custome_reward_fn/strict_math_dapo.py
```

Our training and validation prompts request an `Answer:` line. The optional scorer extracts the
last `Answer:` match and gives no credit for a standalone `\boxed{...}`. Omit the reward override
to use verl's default scoring. TRIAGE works with either scorer.

The launcher uses token-mean loss and token-level truncated importance sampling capped at 2.
The thresholds below are the defaults under `actor_rollout_ref.actor.policy_loss.triage`.
Other models and training setups may need different values.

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
