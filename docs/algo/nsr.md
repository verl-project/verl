# Near-boundary Stochastic Rescue

Last updated: 12/05/2026.

Near-boundary Stochastic Rescue (NSR) modifies clipping-based policy losses to recover useful gradients that fall just outside the clipping boundary. It supports both token-level `vanilla`/DAPO clipping and sequence-level GSPO clipping.

For an out-of-bound importance ratio $r$, NSR samples $z \sim \mathcal{U}(1-\delta, 1+\delta)$. It uses $rz$ only when the perturbed ratio re-enters the advantage-dependent trust region. Otherwise, the existing clipped objective is unchanged. In-bound ratios are never perturbed.

Reference: [Clipping Bottleneck: Stabilizing RLVR via Stochastic Recovery of Near-Boundary Signals](https://arxiv.org/abs/2605.22703).

## Configuration

Set `actor_rollout_ref.actor.policy_loss.nsr_delta` to enable NSR. Its default value is `null`, which preserves the existing policy loss without sampling additional randomness.

For token-level `vanilla`/DAPO clipping, the paper uses:

```yaml
actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: vanilla
      nsr_delta: 0.1
    clip_ratio_low: 0.2
    clip_ratio_high: 0.28
    loss_agg_mode: token-mean
```

For sequence-level GSPO clipping, the paper uses a narrower rescue window:

```yaml
actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: gspo
      nsr_delta: 0.001
    clip_ratio_low: 3e-4
    clip_ratio_high: 4e-4
    loss_agg_mode: seq-mean-token-mean
```

For GSPO, $z$ is sampled per token, as in the official implementation, so a sequence ratio just outside the boundary can be rescued on some of its tokens and not others.

NSR reports `actor/nsr_rescuefrac`, the fraction of valid tokens rescued.

See `examples/nsr_trainer/run_qwen3_8b_fsdp.sh` for a runnable token-level example.
