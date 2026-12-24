# REPO-R

Last updated: 12/07/2026.

[REPO-R](https://arxiv.org/abs/2603.11682) uses sampled-token log probabilities
to rescale advantages before PPO clipping. The fixed-coefficient variant
follows Appendix D.2. For an advantage `A`, the new advantage is
`A * max(0, 1 - zeta * sign(A) * logp)`, where `logp` is the current
policy's sampled-token log probability with gradients detached.

Enable it on a GRPO run with these Hydra overrides.

```bash
algorithm.adv_estimator=grpo \
actor_rollout_ref.actor.policy_loss.loss_mode=repo_r \
actor_rollout_ref.actor.policy_loss.repo_r_zeta=0.01
```

Set `repo_r_zeta=0.0` to recover the vanilla PPO loss for an ablation.
The coefficient is fixed and can range from `-0.05` to `0.05`. The actor
keeps its existing PPO clipping, rollout weights, and loss aggregation.
REPO-R requires rollout correction bypass mode to be disabled.
