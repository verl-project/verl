# Near-boundary Stochastic Rescue

NSR stochastically rescues policy updates that fall just outside the active clipping boundary. It is an optional modifier for the existing `vanilla`/DAPO and GSPO policy losses.

Reference: [Clipping Bottleneck: Stabilizing RLVR via Stochastic Recovery of Near-Boundary Signals](https://arxiv.org/abs/2605.22703).

## Canonical Script

| Script                    | Infer | Train | Platform |
|---------------------------|-------|-------|----------|
| `run_qwen3_8b_fsdp.sh`    | vLLM  | FSDP  | NVIDIA   |

## Token-level NSR flags

- `actor_rollout_ref.actor.policy_loss.loss_mode=vanilla`
- `actor_rollout_ref.actor.policy_loss.nsr_delta=0.1`
- `actor_rollout_ref.actor.clip_ratio_low=0.2`
- `actor_rollout_ref.actor.clip_ratio_high=0.28`

For sequence-level GSPO, use the existing GSPO recipe with `actor_rollout_ref.actor.policy_loss.nsr_delta=0.001`.
