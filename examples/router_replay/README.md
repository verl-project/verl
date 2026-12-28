# Router Replay

Router Replay is an advanced routing replay functionality within the Verl framework designed for Mixture of Experts (MoE) models. It enables deterministic training by recording and replaying routing decisions, ensuring consistent model behavior across training runs.


## Key Features

### Multiple Operating Modes
- **`disabled`**: Router replay functionality is completely disabled
- **`R2`**: Standard router replay mode for recording and replaying routing decisions
- **`R3`**: Rollout-specific router replay mode optimized for reinforcement learning workflows

### Core Capabilities
- **Seamless Integration**: Works with reinforcement learning pipelines including PPO
- **Distributed Training Support**: Compatible with multi-GPU and multi-node training environments
- **Flexible Configuration**: Easy to configure via YAML files or command-line parameters

## Configuration

### RouterReplayConfig Parameters

```yaml
router_replay:
  mode: "disabled"  # Available options: disabled, R2, R3
  record_file: null  # Path for recording routing decisions
  replay_file: null   # Path for replaying recorded decisions
```

## Quick Start Guide

The config path differs by engine: `actor.megatron.router_replay.mode` for the
Megatron engine, `actor.veomni.router_replay.mode` for the VeOmni engine.
Examples below use `<engine>` as a placeholder — substitute `megatron` or
`veomni`.

### Enabling R2 Mode

#### Configuration File Method
Add the following to your training configuration:

```yaml
actor:
  <engine>:
    router_replay:
      mode: "R2"
```

#### Command Line Method
Enable R2 mode via command-line parameters:

```bash
actor_rollout_ref.actor.<engine>.router_replay.mode="R2"
```

### Enabling R3 Mode

#### Configuration File Method
Configure both actor and rollout settings:

```yaml
actor:
  <engine>:
    router_replay:
      mode: "R3"

rollout:
  enable_rollout_routing_replay: True
```

#### Command Line Method
Enable R3 mode via command-line parameters:

```bash
actor_rollout_ref.actor.<engine>.router_replay.mode="R3"
actor_rollout_ref.rollout.enable_rollout_routing_replay=True
```

R3 requires the rollout backend to return the selected expert IDs for each token.
See the [vLLM implementation](https://github.com/vllm-project/vllm/pull/28284),
its [follow-up fix](https://github.com/vllm-project/vllm/pull/33013) and the
[SGLang implementation](https://github.com/sgl-project/sglang/commit/bed301a5acaa9577c9aa706468bdf242f6a43051).

#### Requirements (vLLM backend)

When `enable_rollout_routing_replay=True`, verl checks whether vLLM's
`AsyncEngineArgs` accepts `enable_return_routed_experts`. Startup fails if the
argument is missing.

For hybrid-attention MoE models such as Qwen3.5, use the vLLM version pinned in
[pyproject.toml](../../pyproject.toml) or a build with the capture buffer sizing
fix for multiple KV-cache groups. Builds older than vLLM 0.22.0 can expose the
argument and still allocate too little space for routed expert IDs. The startup
check cannot detect that issue.

