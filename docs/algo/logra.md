# LoGRA for VeOmni actors

Last updated: 12/16/2026.

[LoGRA](https://arxiv.org/abs/2610.06647) reduces the storage needed for gradients and
optimizer state by accumulating low-rank sketches during backward. The actor updates
its original weight shards. The GRPO loss, trainable parameter set, and rollout weight
synchronization stay unchanged.

## Usage

Start with a working dense VeOmni GRPO recipe (`model_engine=veomni`). Add these
overrides to select LoGRA for the actor:

```bash
actor_rollout_ref.actor.optim.optimizer=logra \
actor_rollout_ref.actor.optim.logra.rank=128
```

AdamW is the default. The only supported `optim.logra.update_rule` is `rowadam`.
To select specific projections, set, for example,
`'actor_rollout_ref.actor.optim.logra.target_modules=[q_proj,k_proj,v_proj,o_proj]'`.
Each entry must match an eligible module by full name or dotted suffix.

By default, LoGRA selects trainable, unshared `torch.nn.Linear` weights with both
dimensions larger than the sketch rank, excluding `lm_head` and `visual` submodules.
Other trainable parameters, including biases, embeddings, and norms, use AdamW.
Rank zero logs the parameter assignment. A selection that matches no eligible weights
raises an error.

## Update rule

For a linear layer with input X and output gradient D, the forward pass saves
the projected input. The backward pass accumulates `S += D.T @ (X @ A.T)` in
FP32, where A has shape `[rank, in_features]` and entries `±1/sqrt(rank)`.
It computes input and bias gradients as usual and skips the full weight gradient.

Each layer uses the same projection on all ranks and across all micro-batches
within an update. Sketches are averaged once across the sharding group. Gradient
clipping uses the joint L2 norm of the dense gradients and the reconstructed
approximations `S @ A`. The implementation computes the squared Frobenius norm of
each approximation using two small Gram matrices. A non-finite norm skips both
the RowAdam and AdamW updates.

[RowAdam](https://arxiv.org/html/2610.06647v3#A2) keeps a bias-corrected second
moment per output row (decay 0.95) without first-moment momentum. It rescales the
preconditioned sketch to preserve its Frobenius norm. Each active layer refreshes
its projection after the update and retains the row statistics and update counter.
The configured learning rate and decoupled weight decay apply to the original
weights. The optimizer's `betas` apply to the dense AdamW parameters only.

This integration uses verl's existing loss normalization and scheduler. It omits
the reference recipe's predicted-KL controller and target update budget. Compare
memory, update time, and held-out quality separately when choosing a rank and
learning rate.

## Scope and validation

- Use one FSDP2 sharding group, FP32 parameter storage and reductions, BF16
  compute (`mixed_precision=true`), and `gated_mlp_implementation=eager`.
- LoRA, MoE, sequence parallelism, and offload are unsupported. The only optimizer
  override is `fused`. To disable fused AdamW, set
  `+actor_rollout_ref.actor.optim.override_optimizer_config.fused=false`.
  Keep the model's other kernel settings compatible with packed inputs. For example,
  Qwen3.5 hybrid attention requires variable-length convolution and gated delta-rule
  kernels for packed training.
- Save and restore at optimizer step boundaries with the same topology, seed,
  trainable parameters, target modules, and rank. The optimizer checkpoint includes
  projections, row statistics, counters, and dense AdamW state.
- The sketches and projections are replicated. Their storage and communication
  costs grow with rank. No low-rank transfer protocol is required.

Run the CPU tests from the repository root:

```bash
python -m pytest -q tests/workers/engine/test_veomni_logra_on_cpu.py tests/workers/test_veomni_optimizer_build_on_cpu.py
```

To run the two-rank FSDP2 tests on two CUDA devices:

```bash
LOGRA_TEST_DEVICE=cuda python -m pytest -q tests/workers/engine/test_veomni_logra_on_cpu.py -k two_rank
```
