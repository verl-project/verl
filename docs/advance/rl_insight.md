# Use RL-Insight to Monitor Training

Last updated: 12/1/2026.

[RL-Insight](https://github.com/verl-project/rl-insight) provides online observability for RL training. In verl, it can receive trainer scalar metrics, async rollout engine metrics, TransferQueue metrics, and rollout state traces, then show them in Grafana dashboards managed by the RL-Insight server.

## When to Use

Use RL-Insight when you want one monitor view for:

- trainer metrics such as rewards, losses, and throughput
- async vLLM or SGLang rollout server metrics
- TransferQueue metrics when TransferQueue is enabled
- RL state timelines around rollout generation
- CPU, memory, network, disk, and NVIDIA GPU or Ascend NPU hardware metrics

## Step 1: Install and Start RL-Insight

Install RL-Insight >= 0.4.0 in the server and training environments. Prefer the latest source version:

```bash
pip install "git+https://github.com/verl-project/rl-insight.git"
```

Or install a released package:

```bash
pip install "rl-insight>=0.4.0"
```

### Install monitor services

`rl-insight server install` downloads Prometheus, Tempo, and Grafana into `~/.rl-insight/services`. The machine that runs this command needs network access to **GitHub release assets** and **`dl.grafana.com`**.

If that machine can reach those hosts:

```bash
rl-insight server install
rl-insight server start
```

If it cannot (common in air-gapped or restricted clusters), download the archives on a networked machine first, copy them to the RL-Insight host, then install from a local directory that contains all three archives. `/path/to/archives` below is only an example path — use any directory you choose, as long as the three packages are placed together in that directory.

Default download URLs for `linux-amd64` (installer versions):

| Service | Version | Download URL |
| --- | --- | --- |
| Prometheus | `2.54.1` | https://github.com/prometheus/prometheus/releases/download/v2.54.1/prometheus-2.54.1.linux-amd64.tar.gz |
| Tempo | `2.6.1` | https://github.com/grafana/tempo/releases/download/v2.6.1/tempo_2.6.1_linux_amd64.tar.gz |
| Grafana | `13.0.0` | https://dl.grafana.com/oss/release/grafana-13.0.0.linux-amd64.tar.gz |

For `linux-arm64`, replace `amd64` with `arm64` in the filenames and URLs (Tempo uses `linux_arm64` in the archive name). Filenames must match exactly.

```bash
rl-insight server install --local-archive /path/to/archives
rl-insight server start
```

`rl-insight server start` prints the detected server IP, Grafana URL, and related endpoints. Use that printed IP in the steps below. By default, RL-Insight uses:

| Service | Default port | Purpose |
| --- | --- | --- |
| RL-Insight server | `18080` | Receives metrics and trace registrations |
| Prometheus | `9090` | Stores and queries metrics |
| OTLP HTTP traces | `4318` | Receives vLLM request spans |
| Tempo | `3200` | Stores traces |
| Grafana | `3000` | Shows dashboards |

Use `rl-insight server start --detach` to keep the services running in the background, and `rl-insight server stop` to stop them.

## Step 2: Enable RL-Insight in verl

Set the RL-Insight server address before submitting the training job. `<server-ip>` must be the IP of the machine where you ran `rl-insight server start` (the address printed by that command), and it must be reachable from the training processes:

```bash
export RL_INSIGHT_SERVER_URL="http://<server-ip>:18080"
```

For a multi-node Ray cluster, add the variable to the runtime environment file submitted with the verl job, typically `verl/trainer/runtime_env.yaml`. This propagates the RL-Insight server address to workers on every node:

```yaml
env_vars:
  RL_INSIGHT_SERVER_URL: "http://<server-ip>:18080"
```

If your launch script passes another file through `ray job submit --runtime-env`, add the variable to that file instead.

Add `rl_insight` to `trainer.logger`. verl sets `VERL_RL_INSIGHT_ENABLE=1` and passes the project and experiment names to RL-Insight when creating the training logger. Workers send state traces directly through the SDK.

```bash
python3 -m verl.trainer.main_ppo \
    trainer.logger='["console","rl_insight"]' \
    trainer.project_name=verl \
    trainer.experiment_name=ppo_rl_insight \
    ...
```

Trainer scalar metrics are reported to RL-Insight automatically through the logger backend.

With the default Ray monitor backend, RL-Insight appends an execution suffix to the experiment name, such as `ppo_rl_insight-20261130-032141-67741a72`, so overlapping runs that share the same name remain distinguishable. Keep setting only the base name in `trainer.experiment_name`; the dashboard lists the full suffixed name.

## Step 3: Monitor Rollout and TransferQueue Metrics

For rollout engine metrics and TransferQueue metrics, keep rollout stats enabled and expose the TransferQueue metrics endpoint:

```bash
python3 -m verl.trainer.main_ppo \
    trainer.logger='["console","rl_insight"]' \
    actor_rollout_ref.rollout.disable_log_stats=False \
    transfer_queue.metrics.enabled=True \
    ...
```

When rollout replicas or TransferQueue metrics endpoints start, verl registers them with RL-Insight. The generation path is also wrapped with RL-Insight state traces for vLLM and SGLang rollout workers.

For vLLM prefill/decode disaggregation (PD), startup registers every prefill and decode engine on both GPU and Ascend; no supplementary P/D registration script is needed for new runs. Each target has `pd_role` (`prefill` or `decode`) and `pd_index` labels. For example, replica 0 with one prefill and two decode engines has `replica` labels `0-prefill`, `0-decode0`, and `0-decode1`. These labels preserve the existing Ascend naming and also distinguish GPU P/D engines. Non-PD replicas keep their original single target and numeric replica label.

These are monitoring targets: generation requests still enter through prefill. The standalone Prometheus integration also receives all P/D target addresses, but only RL-Insight registration receives these additional role labels. Keep the stats and RL-Insight settings above enabled, and ensure that the monitoring server can reach every engine's HTTP port. This registers engine metrics; GPU/NPU hardware metrics are enabled separately in Step 5.

With [multi-prefill PD](vllm_multi_pd.md), each P also receives its own label, such as `0-prefill0` and `0-prefill1`. The existing `0-prefill` label is retained for a one-P group. Monitor all P/D targets; the generation router receives only P entries.

## Step 4: Export vLLM Request Traces (Optional)

Set `actor_rollout_ref.rollout.trace.enable_otel=True` to export each vLLM inference request as a span:

```bash
python3 -m verl.trainer.main_ppo \
    trainer.logger='["console","rl_insight"]' \
    actor_rollout_ref.rollout.trace.enable_otel=True \
    ...
```

Request spans appear in the **vLLM request traces** row of the `verl_trainer_v1_with_vllm_engine` dashboard. Because the engine cannot see the Run's execution-suffixed experiment name, scope the query with the dashboard time range and the **Replica** variable. **Replica** defaults to replica 0; select **All** to query every replica. The spans contain request metadata only, with no prompt or response text. A custom `actor_rollout_ref.rollout.engine_kwargs.vllm.otlp_traces_endpoint` is ignored: request spans always use the RL-Insight OTLP endpoint so they appear in the managed dashboard. Ensure the OTLP port (default `4318`) is reachable from the training nodes. Trace export never blocks rollout.

## Step 5: Add Hardware Metrics (Optional)

Hardware monitoring is disabled by default. RL-Insight ships a built-in monitor for CPU, memory, network, disk, NVIDIA GPU, and Ascend NPU metrics, so no separate exporter deployment is required. Enable it with either method below.

**Option 1: enable it in the verl launch command**

Add `+trainer.rl_insight.hardware.enable=True` to the existing training command. The `rl_insight` logger reads this setting, so no manual `rl_insight.init()` call is needed:

```bash
python3 -m verl.trainer.main_ppo \
    trainer.logger='["console","rl_insight"]' \
    +trainer.rl_insight.hardware.enable=True \
    ...
```

**Option 2: enable it through the `RL_INSIGHT_CONFIG` file**

Write the `hardware` section to a YAML file and set `RL_INSIGHT_CONFIG` before starting training. The `rl_insight` logger reads this file during initialization:

```yaml
hardware:
  enable: true
  interval_seconds: 10
  collectors: [host, device]
```

```bash
export RL_INSIGHT_CONFIG=/absolute/path/to/rl-insight-hardware.yaml
```

For multi-node jobs, keep the YAML at the same path on every node, for example by forwarding it through `ray_kwargs.ray_init.runtime_env.env_vars.RL_INSIGHT_CONFIG`.

The default collectors are `host` (CPU, memory, network, and disk) and `device` (NVIDIA GPU or Ascend NPU). Add `ray_actor_process` to also report per-worker CPU and RSS in the Ray job. NVIDIA GPU collection requires `pip install "rl-insight[nvidia]"`, and Ascend collection requires `npu-smi` on `PATH`. Missing vendor tools only skip the corresponding device metrics. See the [RL-Insight Hardware Monitoring guide](https://github.com/verl-project/rl-insight/blob/main/docs/advanced_features/hardware/index.md) for collector options and exported metrics.

## View Dashboards

1. Check the terminal output of `rl-insight server start` and open the printed Grafana URL. By default it is `http://<server-ip>:3000`, where `<server-ip>` is the RL-Insight host.
2. Log in with the default credentials:
   - username: `admin`
   - password: `admin`
3. In the left navigation, open **Dashboards**, then open the **verl** folder.
4. Select the dashboard that matches your run, for example:
   - `verl_trainer_v1_with_vllm_engine` for vLLM rollout
   - `verl_trainer_v1_with_sglang_engine` for SGLang rollout
5. Select the run with the **training: Project** and **training: Experiment Name** variables. The experiment list shows the execution-suffixed name of each run; changing the selection does not adjust the dashboard time range.
6. Set the time range to a recent window such as **Last 5 minutes** / **Last 15 minutes** while training is still running.

Training scalar panels plot values against `global_step`, so compare runs by training step rather than by scrape time. To list the runs persisted in the data directory without opening Grafana, run `rl-insight server status`.

The dashboards should include training metrics, rollout metrics, TransferQueue metrics if enabled, and rollout state timelines. Example views:

**RL state timeline (sync mode)**

![sync timeline](https://github.com/mengchengTang/verl-data/raw/master/sync_timeline.png)

**RL state timeline (separate async mode)**

![separate async timeline](https://github.com/mengchengTang/verl-data/raw/master/separate_async_timeline.png)

**Inference engine metrics across replicas**

![infer engine metric of all replicas](https://github.com/mengchengTang/verl-data/raw/master/infer_engine_metric_of_all_replica.png)

**TransferQueue metrics**

![transfer queue metric](https://github.com/mengchengTang/verl-data/raw/master/transfer_queue_metric.png)

**vLLM request trace**

![vLLM request traces](https://github.com/confused666/verl-data/raw/master/vllm_request_traces.png)

**CPU hardware metrics**

![CPU hardware metrics](https://github.com/confused666/verl-data/raw/master/cpu_hardware_metrics.png)

**NPU hardware metrics**

![NPU hardware metrics](https://github.com/confused666/verl-data/raw/master/npu_hardware_metrics.png)

## Troubleshooting

- If trainer metrics do not appear, check that `trainer.logger` contains `rl_insight` and `RL_INSIGHT_SERVER_URL` points to the machine that runs `rl-insight server start`.
- If rollout metrics do not appear, check that `actor_rollout_ref.rollout.disable_log_stats=False` is set.
- If TransferQueue metrics do not appear, check that `transfer_queue.metrics.enabled=True` is set.
- If engine request traces do not appear, check that `actor_rollout_ref.rollout.trace.enable_otel=True` is set and that training nodes can reach the OTLP port (default `4318`).
- If hardware metrics do not appear, check that hardware monitoring is enabled through `+trainer.rl_insight.hardware.enable=True` or a valid `RL_INSIGHT_CONFIG` YAML, and that the NVIDIA extra or `npu-smi` is available.
- If `server install` fails to download packages, use the offline `--local-archive` path above.
- If service discovery fails with HTTP 409, the server and training SDK versions are incompatible; upgrade both to >= 0.4.0, then restart the server and the training job.
- After upgrading RL-Insight, restart the server stack so Grafana provisions the updated dashboards.

For more RL-Insight server installation details, see the [RL-Insight server installation guide](https://github.com/verl-project/rl-insight/blob/main/docs/tutorial/server_installation.md) and [quick start](https://github.com/verl-project/rl-insight/blob/main/docs/tutorial/quick_start.md).

## Related documentation

- [Agent Loop protocol](https://github.com/verl-project/rl-insight/blob/main/docs/programming_guide/agent_loop_protocol.md)
- [Uni-Agent RL-Insight instrumentation guide](https://github.com/verl-project/uni-agent/blob/main/docs/source/concepts/rl-insight-integration.md)
