# Nesterov Policy Optimization (NPO)

[[Paper](https://arxiv.org/abs/2612.41057)] [[Docs](../../docs/algo/npo.md)] [[Official Reproduction & Logs](https://github.com/callsys/NPO)]

End-to-end asynchronous off-policy RL recipe for **Nesterov Policy Optimization (NPO)** on `Qwen/Qwen3.6-35B-A3B` with DAPO-Math → AIME 2024–2026.

## Quick Start

```bash
bash examples/npo_trainer/run_qwen3_6_35b_a3b_fsdp2.sh
```

> **Note:** For the paper's full baseline comparison suite (including the general-text perplexity monitor and simulated W4A16 rollout ablation), see [`callsys/NPO` (`verl-npo` branch)](https://github.com/callsys/NPO/tree/verl-npo).
