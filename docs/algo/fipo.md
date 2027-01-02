# FIPO

Last updated: 04/20/2026.

[FIPO (Future-KL Influenced Policy Optimization)](https://arxiv.org/abs/2603.19835) weights
each PPO token loss by how much the policy changed at that token and later in the response.
The weight is detached, so later tokens can change the size of an earlier update without
receiving gradients from it.

## Usage

Add these overrides to a PPO or GRPO command. The first line enables FIPO. The remaining
lines show how to set the half-life and clipping radius to their defaults.

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=fipo \
actor_rollout_ref.actor.policy_loss.fipo.decay_rate=32.0 \
actor_rollout_ref.actor.policy_loss.fipo.clip_range=0.2
```

## How it works

Let $\delta_t$ be the signed log-ratio of the current policy to the old policy, clamped
to $[-20, 20]$ as in PPO, and let $r_t = \exp(\delta_t)$. For a response of length $L$,
FIPO computes the discounted Future-KL

$$
F_t = \sum_{k=t}^{L-1} \gamma^{k-t} m_k \delta_k,
\qquad \gamma = 2^{-1 / \text{decay_rate}}.
$$

The participation mask $m_k$ excludes padding and, by default, tokens with
ratios above `clip_ratio_c`. Set `dual_clip_participation_mask=false` to include those
high-ratio tokens. Masked positions still count toward distance. With the default
half-life, a token 32 positions ahead contributes half its log-ratio.

Starting at $F_L=0$, the implementation evaluates $F_t=m_t\delta_t+\gamma F_{t+1}$
in blocks of `chunk_size` tokens (default 128). Each block adds the discounted value
from the next block to its own triangular weighted sum. This exact recurrence takes
$O(L)$ time for fixed block size and never truncates the discount at a block boundary.

- **Influence.** Clamp $F_t$ to $[-20,20]$ (`max_future_kl`) before exponentiation
  to guard against overflow. The upper bound is one plus `clip_range`. By default,
  `clip_high_only=true` bounds the weight to $[1,1.2]$. Set it to `false` to allow attenuation down to
  $\max(0,1-\text{clip_range})$. Set `clip_range=null` to skip range clipping
  or `clip_range=0` for unit weights.
- **Safety.** If the advantage is negative and $r_t$ exceeds `safety_threshold`
  (default 2), clamp the weight to $[0.8,1]$. The lower bound is `safety_min_weight`.
  Set `safety_threshold=null` to disable this step.

FIPO multiplies the final weight by any rollout importance weight and applies it
to the usual PPO-clip and Dual-Clip loss before reduction.

## Metrics

These metrics average over valid response tokens across the update when a global
token count is available.

- `actor/fipo_future_kl_mean` measures signed Future-KL before clamping.
- `actor/fipo_influence_weight_mean` measures the final weight before rollout correction.
- `actor/fipo_safety_keep_ratio` is the fraction that did not trigger the safety clamp.
- `actor/fipo_clipfrac` is the fraction outside the influence clipping range before safety.
