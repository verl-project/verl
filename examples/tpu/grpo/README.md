# GRPO on Cloud TPU with `verl` + `verl-hardware-plugin`

GRPO on GSM8K with Qwen3 on Cloud TPU: a TorchTitan trainer on one slice, a vLLM rollout on the other, and `tpu-sync` weight sync between them. TPU support comes from [`verl-hardware-plugin`](https://github.com/verl-project/verl-hardware-plugin).

By default, this guide walks through the minimal **2-chip setup** (2 TPU `v6e-1` slices: 1 trainer chip and 1 rollout chip) for the Qwen3-0.6B smoke test. See [Section 6](#6-scale-dense-qwen3-17b-4b-8b-14b-32b) for scaling [`run_qwen3_torchtitan.sh`](run_qwen3_torchtitan.sh) across all dense Qwen3 sizes (`0.6B`, `1.7B`, `4B`, `8B`, `14B`, `32B`) on `v6e-4`, `v6e-8`, `v6e-16` and `v6e-32` slices.

| File | |
|---|---|
| [`run_qwen3_torchtitan.sh`](run_qwen3_torchtitan.sh) | Dense Qwen3 GRPO (`MODEL_SIZE=0.6B \| 1.7B \| 4B \| 8B \| 14B \| 32B`; defaults to the 5-step `0.6B` smoke test on 2 `v6e-1` slices) |
| [`run_qwen3_5_torchtitan.sh`](run_qwen3_5_torchtitan.sh) | Qwen3.5 GRPO on TPU v7x (default `Qwen3.5-35B-A3B` MoE; also `Qwen3.5-0.8B` and `Qwen3.5-397B-A17B`) |
| [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml) | KubeRay `RayCluster`: 1 CPU head pod and 2 TPU `v6e-1` slices (configurable for `v6e-4` / `v6e-8` / `v6e-16` / `v6e-32`) |
| [`Dockerfile`](Dockerfile) | Image of the Ray pods |
| [`run_qwen3_30b_a3b_torchtitan.sh`](run_qwen3_30b_a3b_torchtitan.sh) | Qwen3-30B-A3B (MoE) GRPO on TPU (default v7x `2x2x1` + `2x2x1`) |

You need `gcloud`, `kubectl`, Docker with Buildx, the Ray CLI (`pip install "ray[default]>=2.56"`), the Hugging Face CLI (`pip install -U huggingface_hub`), and verl's Python dependencies to preprocess the data (see the [verl installation guide](https://verl.readthedocs.io/en/latest/start/install.html)).

## 1. Get the code

```bash
git clone https://github.com/verl-project/verl.git
git clone https://github.com/verl-project/verl-hardware-plugin.git
# 11/25/2026 HEAD of verl-hardware-plugin
git -C verl-hardware-plugin checkout f64394fd06f7fa7d43e65c84d95d156152b69f14
cd verl
```

Run all the commands below from the root of `verl`.

## 2. Build the image

```bash
docker buildx build -t <IMAGE> --push examples/tpu/grpo
```

## 3. Upload the model and the data

The Ray pods mount a GCS bucket `<BUCKET>` at `/data`. The scripts read models from `/data/assets/hf/` and GSM8K from `/data/data/gsm8k/`. Download and preprocess them outside the `verl` checkout (Ray uploads the checkout with every job), then copy them to the bucket:

```bash
hf download Qwen/Qwen3-0.6B --local-dir /tmp/Qwen3-0.6B
PYTHONPATH=. python examples/data_preprocess/gsm8k.py --local_save_dir /tmp/gsm8k
gcloud storage cp -r /tmp/Qwen3-0.6B gs://<BUCKET>/assets/hf/
gcloud storage cp -r /tmp/gsm8k gs://<BUCKET>/data/
```

To keep them under another directory of the bucket, run the scripts with `RAY_DATA_HOME=/data/<DIR>` (step 5).

## 4. Create the Ray cluster (2 `v6e-1` slices, 2 chips)

Create a GKE cluster with the Ray operator, Cloud Storage FUSE and Workload Identity, and a node pool with 2 `ct6e-standard-1t` nodes; each node is a single-chip `v6e-1` slice (1 slice for the trainer, 1 slice for the rollout). The default CPU node pool hosts the Ray head pod, which requests 12 CPUs and 48 GiB of memory.

```bash
gcloud container clusters create <CLUSTER> --region <REGION> --node-locations <ZONE> \
  --addons=RayOperator,GcsFuseCsiDriver --workload-pool=<PROJECT>.svc.id.goog \
  --machine-type n2-standard-16 --num-nodes 1
gcloud container node-pools create <NODE_POOL> --cluster <CLUSTER> --region <REGION> --node-locations <ZONE> \
  --machine-type ct6e-standard-1t --num-nodes 2 --spot --disk-type hyperdisk-balanced \
  --workload-metadata GKE_METADATA --scopes cloud-platform
gcloud container clusters get-credentials <CLUSTER> --region <REGION>
```

The Ray pods read the bucket as a Google service account `<GSA_EMAIL>` (create one with `gcloud iam service-accounts create <NAME>`; its email is `<NAME>@<PROJECT>.iam.gserviceaccount.com`), through the Kubernetes service account `ray-ksa` that the YAML creates:

```bash
gcloud storage buckets add-iam-policy-binding gs://<BUCKET> \
  --member serviceAccount:<GSA_EMAIL> --role roles/storage.objectViewer
gcloud iam service-accounts add-iam-policy-binding <GSA_EMAIL> \
  --member "serviceAccount:<PROJECT>.svc.id.goog[default/ray-ksa]" --role roles/iam.workloadIdentityUser
```

In [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml), replace `<IMAGE>` (step 2), `<BUCKET>` (step 3) and `<GSA_EMAIL>`. Then create the Ray cluster and forward its dashboard port:

```bash
kubectl apply -f examples/tpu/grpo/ray-tpu-v6e-2slice.yaml
kubectl get pods -l ray.io/cluster=ray-tpu-v6e-cluster  # wait for 3 pods at 2/2 Running
kubectl port-forward svc/ray-tpu-v6e-cluster-head-svc 23333:8265 &
```

## 5. Run the Qwen3-0.6B smoke test (2 chips)

Ray ships `verl` and `verl-hardware-plugin` (from `../verl-hardware-plugin`) to the cluster with every job. [`run_qwen3_torchtitan.sh`](run_qwen3_torchtitan.sh) defaults to `MODEL_SIZE=0.6B`:

```bash
export RAY_ADDRESS=http://localhost:23333
RUNTIME_ENV='{"py_modules": ["../verl-hardware-plugin/verl_hardware_plugin"], "excludes": [".git", ".venv"],
  "env_vars": {"PYTHONPATH": ".", "PYTHONUNBUFFERED": "1", "VERL_PLATFORM": "tpu",
    "VERL_USE_EXTERNAL_MODULES": "verl_hardware_plugin",
    "RAY_OVERRIDE_JOB_RUNTIME_ENV": "1"}}'

ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- bash examples/tpu/grpo/run_qwen3_torchtitan.sh
```

The 5-step smoke test takes about 5-6 minutes to start up and log the first step metric, then ~2 s per step once compiled. Follow the job with `ray job logs -f <JOB_ID>`.

The script selects its dense Qwen3 preset with `MODEL_SIZE=0.6B | 1.7B | 4B | 8B | 14B | 32B` (default `0.6B`), takes settings from environment variables (e.g. `ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- env RAY_DATA_HOME=/data/<DIR> TOTAL_TRAINING_STEPS=10 bash examples/tpu/grpo/run_qwen3_torchtitan.sh`), and passes extra arguments to `verl.trainer.main_ppo` as Hydra overrides. Fused QKV projection (`FUSE_QKV=True`) is enabled by default (`FUSE_QKV=False` disables it).

## 6. Scale dense Qwen3 (1.7B, 4B, 8B, 14B, 32B)

[`run_qwen3_torchtitan.sh`](run_qwen3_torchtitan.sh) supports all six dense Qwen3 sizes via `MODEL_SIZE`. Each preset runs a TorchTitan SimpleFSDP trainer across one TPU slice and vLLM rollout across the other. To fit within the 32 GiB of HBM per `v6e` chip, the `8B`, `14B`, and `32B` presets train on 1 sequence per micro-batch and turn the KL-to-reference loss off (`USE_KL_LOSS=False`; the reference model would keep a second fp32 copy of the weights on every trainer chip).

| `MODEL_SIZE` | Slices | GKE node pool(s) | [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml) | Trainer | Rollout | `USE_KL_LOSS` | Default steps |
|---|---|---|---|---|---|---|---|
| `0.6B` (default) | 2 `v6e-1` (2 chips) | 1 pool: `ct6e-standard-1t --num-nodes 2` | `numOfHosts: 1`, `1x1`, `128Gi`, `cpu: "32"`, `tpu: "1"` | FSDP1 | 1 x TP1 | `True` | 5 |
| `1.7B` | 2 `v6e-4` (8 chips) | 1 pool: `ct6e-standard-4t --num-nodes 2` | `numOfHosts: 1`, `2x2`, `400Gi`, `cpu: "48"`, `tpu: "4"` | FSDP4 | 1 x TP4 | `True` | 100 |
| `4B` | 2 `v6e-4` (8 chips) | 1 pool: `ct6e-standard-4t --num-nodes 2` | `numOfHosts: 1`, `2x2`, `400Gi`, `cpu: "48"`, `tpu: "4"` | FSDP4 | 1 x TP4 | `True` | 100 |
| `8B` | 2 `v6e-8` (16 chips) | 2 pools (1/slice): `ct6e-standard-4t --num-nodes 2 --tpu-topology 2x4` | `numOfHosts: 2`, `2x4`, `400Gi`, `cpu: "48"`, `tpu: "4"` | FSDP8 | 1 x TP8 | `False` | 100 |
| `14B` | 2 `v6e-16` (32 chips) | 2 pools (1/slice): `ct6e-standard-4t --num-nodes 4 --tpu-topology 4x4` | `numOfHosts: 4`, `4x4`, `400Gi`, `cpu: "48"`, `tpu: "4"` | FSDP16 | 4 x TP4 | `False` | 100 |
| `32B` | 2 `v6e-32` (64 chips) | 2 pools (1/slice): `ct6e-standard-4t --num-nodes 8 --tpu-topology 4x8` | `numOfHosts: 8`, `4x8`, `600Gi`, `cpu: "160"`, `tpu: "4"` | FSDP32 | 1 x TP32 | `False` | 20 |

`Qwen3-14B` has 40 attention heads (not divisible by 16), so its rollout defaults to one single-host `TP=4` vLLM replica per rollout host (`4 x TP4` on `v6e-16`).

1. **Upload the checkpoint** for your chosen `<SIZE>` (`1.7B`, `4B`, `8B`, `14B`, or `32B`) to your GCS bucket:
   ```bash
   SIZE=4B  # 1.7B | 4B | 8B | 14B | 32B
   hf download "Qwen/Qwen3-${SIZE}" --local-dir "/tmp/Qwen3-${SIZE}"
   gcloud storage cp -r "/tmp/Qwen3-${SIZE}" gs://<BUCKET>/assets/hf/
   ```
   Loading the 62 GB `Qwen3-32B` checkpoint through Cloud Storage FUSE is slow; to speed up start-up, stage it to the same pod-visible local path on every host (for example `/tmp/Qwen3-32B`, mounted from each host's `/tmp` in [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml), or another mounted `hostPath`) and point `MODEL_PATH` at it.

2. **Create the TPU node pool(s)** matching the table above:
   - For single-host `v6e-4` (`1.7B` or `4B`), create one 2-node pool:
     ```bash
     gcloud container node-pools create <V6E4_NODE_POOL> --cluster <CLUSTER> --region <REGION> --node-locations <ZONE> \
       --machine-type ct6e-standard-4t --num-nodes 2 --spot --disk-type hyperdisk-balanced \
       --workload-metadata GKE_METADATA --scopes cloud-platform
     ```
   - For multi-host `v6e-8` (`8B`), `v6e-16` (`14B`), or `v6e-32` (`32B`), create **two** node pools (one per TPU slice) with the `--num-nodes` and `--tpu-topology` from the table:
     ```bash
     for SLICE in 0 1; do
       gcloud container node-pools create "<NODE_POOL>-${SLICE}" --cluster <CLUSTER> --region <REGION> --node-locations <ZONE> \
         --machine-type ct6e-standard-4t --num-nodes <NODES_PER_SLICE> --tpu-topology <TOPOLOGY> \
         --spot --disk-type hyperdisk-balanced --workload-metadata GKE_METADATA --scopes cloud-platform
     done
     ```

3. **Update [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml)** under `workerGroupSpecs[0]` with the `numOfHosts`, `resources`, and `cloud.google.com/gke-tpu-topology` values from the table (also listed in the YAML comments), then recreate the Ray cluster and port-forward its dashboard:
   ```bash
   kubectl delete -f examples/tpu/grpo/ray-tpu-v6e-2slice.yaml
   kubectl apply -f examples/tpu/grpo/ray-tpu-v6e-2slice.yaml
   kubectl get pods -l ray.io/cluster=ray-tpu-v6e-cluster  # wait for all pods at 2/2 Running
   kubectl port-forward svc/ray-tpu-v6e-cluster-head-svc 23333:8265 &
   ```

4. **Submit the job** for the preset matching your cluster (`MODEL_SIZE=1.7B | 4B | 8B | 14B | 32B`; for example, `4B` on 2 `v6e-4` slices):
   ```bash
   ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
     env MODEL_SIZE=4B bash examples/tpu/grpo/run_qwen3_torchtitan.sh
   ```
   The `4B` run takes about 10 minutes to start, then about 18-27 s per step (~22 s average over 100 steps).

   Alternatively, to run the 5-step `0.6B` smoke test across a larger cluster (for example, 2 `v6e-4` slices), override the trainer and rollout topology:
   ```bash
   ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
     env MODEL_SIZE=0.6B N_CHIPS_TRAINER=4 N_CHIPS_ROLLOUT=4 bash examples/tpu/grpo/run_qwen3_torchtitan.sh
   ```

   `run_qwen3_torchtitan.sh` defaults to `TPU_EAGER_MODE=DEFER_AND_FUSE`. On an earlier image, `update_actor` hung at 32 trainer ranks with it; if a 32-rank (`32B`) run hangs in `update_actor`, set `TPU_EAGER_MODE=DEFER_NEVER`.

   Set `VERIFY_PARITY` to enable `tpu-sync` weight-sync verification (`engine_kwargs.tpu-sync.verify_parity`):

   | `VERIFY_PARITY` | Check |
   |---|---|
   | `off` (default) | None |
   | `norm` | After every sync, compare the weight norms of the trainer and the rollout |
   | `exact` | On the step-0 sync, compare every received tensor bit for bit with the checkpoint vLLM loaded |
   | `all` | `norm` and `exact` |

   For example, `ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- env MODEL_SIZE=8B VERIFY_PARITY=norm TOTAL_TRAINING_STEPS=10 bash examples/tpu/grpo/run_qwen3_torchtitan.sh`.

## 7. Qwen3.5 on TPU v7x

[`run_qwen3_5_torchtitan.sh`](run_qwen3_5_torchtitan.sh) runs GRPO on GSM8K with Qwen3.5 (default `Qwen3.5-35B-A3B` MoE) on TPU v7x, with one trainer slice and one rollout slice (e.g. `2x2x1` each). `MODEL_PATH` must be a text-only Qwen3.5 checkpoint (`Qwen3_5[Moe]ForCausalLM`, i.e. the language model of the Hugging Face checkpoint without the vision encoder).

> **Default off-policy loss note:** `run_qwen3_5_torchtitan.sh` defaults to `ROLLOUT_CORRECTION_LOSS_TYPE=reinforce` under `bypass_mode=True` (with token-level TIS `3.0`) rather than `ppo_clip`. This applies to all callers of the script (including the `0.8B` and `397B` examples below) because `bypass_mode + ppo_clip` dropped GSM8K accuracy by ~13 pp under `WATERMARK_BATCHES>=2`. Set `ROLLOUT_CORRECTION_LOSS_TYPE=ppo_clip` if you want to restore clipped PPO updates.

Submit it as in step 5:

```bash
# Eager (default)
ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env MODEL_NAME=Qwen3.5-35B-A3B bash examples/tpu/grpo/run_qwen3_5_torchtitan.sh

# Graph mode: two 28K-token micro-batches per rank, Tokamax KDA kernels
ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env MODEL_NAME=Qwen3.5-35B-A3B TRAINER_MODE=graph_trainer GRAPH_TRAINER_SPLIT_LAYERS=2 MODEL_KERNELS=moe,kda,lce \
  USE_KL_LOSS=False PARAM_DTYPE=bfloat16 OPTIM_IMPL=fused \
  SPARSECORE_OFFLOAD=True TRAINER_SCOPED_VMEM_LIMIT_KIB=65472 TRAINER_EXTRA_LIBTPU_INIT_ARGS=--xla_tpu_dvfs_p_state=7 \
  TRAIN_BATCH_SIZE=64 PPO_MINI_BATCH_SIZE=64 ROLLOUT_N=4 \
  USE_DYNAMIC_BSZ=True MAX_TOKEN_LEN_PER_GPU=28672 STATIC_MICRO_BATCH_LEN=28672 STATIC_MAX_RESPONSE_LEN=2048 \
  bash examples/tpu/grpo/run_qwen3_5_torchtitan.sh \
  +actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.kda_document_budget=33
```

### Qwen3.5-35B-A3B GSM8K 4K (24-chip TPU v7x, `TpuGraphTrainer` + FP8 MoE)

For 24-chip TPU v7x (`8T` 16-way SimpleFSDP trainer on a `2x2x2` slice + `16R` `16 x TP=2/EP=2` vLLM rollout replicas — across four `2x2x1` slices or one `2x2x4` slice; `128 x 16 = 2,048` sequences/step, `256` prompt + `4,096` response, thinking off), combine `TRAINER_MODE=graph_trainer` (`GRAPH_TRAINER_SPLIT_LAYERS=1`) with `ROLLOUT_FP8_MOE=True`, `VLLM_ASYNC_SCHEDULING=True`, `VERL_TPU_BIN_SLOT_LEN=0`, and `wm/mo/th = 2/2/3` (`wait` strategy) on [`run_qwen3_5_torchtitan.sh`](run_qwen3_5_torchtitan.sh).

All required PRs are merged upstream (zero local patches). Exact verified revisions used for the 3-seed numbers below:

| Component | Verified revision / version | Notes |
|---|---|---|
| `verl` | `03b3027d23` (plus this PR's launcher changes) | Pre-`verl#8855` (pending [`verl-hardware-plugin#241`](https://github.com/verl-project/verl-hardware-plugin/pull/241) for post-`#8855` `RolloutPoolHandle` compatibility) |
| `verl-hardware-plugin` | `6ed3a4e699` | Includes `#200`, `#201`, `#202`, `#204`, `#220`, `#222` (typed `engine_kwargs.tpu.*`), `#223` (`async_scheduling` guard for `vLLM 0.33.0`), `#224`, and `#236` |
| `google-pytorch/torchtitan` | `cd319b1491` | Includes `#272`, `#273`, `#281`, `#282`, `#283`, `#289`, and `#308` (pre-`#353`) |
| `vLLM` / `vllm-torchtpu` | `0.34.0` / `4b8c3cb32a` | Includes `vllm-project/vllm-torchtpu#3648` (fused MoE decode) and `#3735` (native `async_scheduling=True` fix) |
| Core TPU runtime | `libtpu==0.0.51`, `tokamax==0.0.19.dev20261205`, `tpu-sync-torch==0.1.1`, `TransferQueue==0.1.12` | `tokamax>=0.0.19.dev20261205` provides `tokamax.ops.gated_delta_net` |

**Building the image & selecting the verified revisions:** Step 1's `verl-hardware-plugin` checkout (`f64394fd`) and Step 2's default [`Dockerfile`](Dockerfile) pins (`vLLM 0.33.0`, `vllm-torchtpu@c241a7d3c9`, `torchtitan@34a0d8b4`, `tpu-sync-torch==0.0.1.dev20261103081657`, `libtpu=0.0.50`, `tokamax==0.0.17`) are older than this recipe's verified stack:

1. Check out `verl-hardware-plugin` at `6ed3a4e699` (and `verl` at `03b3027d23` with this PR's launcher changes until `verl-hardware-plugin#241` merges):
   ```bash
   git -C ../verl-hardware-plugin checkout 6ed3a4e699
   ```
2. Update the two hard-coded pins inside the `RUN` install block of [`Dockerfile`](Dockerfile) — **`libtpu` and `tokamax` are hard-coded shell variables/installs in the script and cannot be overridden via `--build-arg`**:
   - On line 40, change `libtpu=0.0.50` to `libtpu=0.0.51`, and on line 49 use `pip install --no-deps "libtpu==${libtpu}" -f "${libtpu_links}"` (so `libtpu 0.0.51` does not conflict with `jax==0.12.0.1`).
   - On line 47, change `pip install tokamax==0.0.17` to `pip install --pre tokamax==0.0.19.dev20261205`, and append `pip install --pre --no-deps tokamax==0.0.19.dev20261205` to the final re-pin block at the end of `RUN` (after line 80) so later installs cannot downgrade it.
3. Build and push the image under a **new tag** (`<NEW_IMAGE>`) passing `--build-arg` for the four components exposed as `ARG`s in [`Dockerfile`](Dockerfile):
   ```bash
   docker buildx build -t <NEW_IMAGE> --push \
     --build-arg TORCHTITAN_COMMIT=cd319b14913031cf7c727616e0563bb2d4de018e \
     --build-arg VLLM_TORCHTPU_COMMIT=4b8c3cb32a8cc26ce5e1d4f6bdbc851eb96be716 \
     --build-arg VLLM_VERSION=0.34.0 \
     --build-arg TPU_SYNC_VERSION=0.1.1 \
     examples/tpu/grpo
   ```
   *(If you instead stay on the default `vLLM 0.33.0` image, `VLLM_ASYNC_SCHEDULING=True` relies on `verl-hardware-plugin#223`, but `vllm-torchtpu#3648` fused MoE decode will not be present and the numbers below will not match.)*
4. Configure and (re)create a dedicated **24-chip TPU v7x `RayCluster` manifest** (`<V7X_24C_MANIFEST>.yaml` — **do not** reuse [`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml) unmodified, which defines two 1-chip `v6e-1` workers). Provision `tpu7x` GKE node pools for the trainer and rollout slices, set `image: "<NEW_IMAGE>"` on the head pod and every worker group (along with the GCS FUSE volume mount for `/data`), and define two `tpu7x` worker groups (`1` CPU head + `6` four-chip `tpu7x` hosts total):

   | Worker group | Physical chips (TensorCores) | `replicas` | `numOfHosts` | `google.com/tpu` | `gke-tpu-accelerator` / `gke-tpu-topology` |
   |---|---|---:|---:|---|---|
   | Trainer | `8` (`16`) | `1` | `2` | `"4"` | `tpu7x` / `2x2x2` |
   | Rollout (option A: four slices) | `16` (`32`) | `4` | `1` | `"4"` | `tpu7x` / `2x2x1` |
   | Rollout (option B: one slice) | `16` (`32`) | `1` | `4` | `"4"` | `tpu7x` / `2x2x4` |

   Because KubeRay registers `1` `TPU` resource per physical chip by default (`TPU: 4` on a 4-chip v7x host), whereas [`run_qwen3_5_torchtitan.sh`](run_qwen3_5_torchtitan.sh) schedules `8` logical TensorCore processes per host (`N_CHIPS_TRAINER=8` and `N_CHIPS_ROLLOUT=8`, requesting `1` `TPU` unit each), set `rayStartParams` on **every** TPU v7x worker group (both trainer and rollout) to advertise `8` `TPU` units per host:
   ```yaml
   rayStartParams:
     resources: '"{\"TPU\": 8}"'
   ```
   Then create or recreate the cluster so all pods pull `<NEW_IMAGE>` (running Ray pods keep their startup image), wait until the head pod and all `6` TPU worker pods reach `2/2 Running` (and `ray status` reports `48.0 TPU` across the `6` hosts), and re-establish `kubectl port-forward` to port `8265` before submitting the job:
   ```bash
   kubectl delete -f <V7X_24C_MANIFEST>.yaml --ignore-not-found
   kubectl apply -f <V7X_24C_MANIFEST>.yaml
   kubectl get pods -l ray.io/cluster=<V7X_CLUSTER_NAME>  # wait for head + 6 TPU workers at 2/2 Running
   kubectl port-forward svc/<V7X_CLUSTER_NAME>-head-svc 23333:8265 &
   ```

Submit the 24-chip run:

```bash
VLLM_EXTRA_COPY="LIBTPU_INIT_ARGS,TPU_ACCELERATOR_TYPE,TPU_MOE_SKIP_PADDED_TOKENS,TPU_ENABLE_GDN_DYNAMIC_TILING,QUANTIZE_ON_LOAD_PREFIXES,TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL,FUSED_MOE_DECODE_KERNEL,FUSED_MOE_DECODE_KERNEL_MAX_TOKENS,USE_MOE_FUSED_EP_KERNEL,VLLM_ASYNC_SCHEDULING"

ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env MODEL_NAME=Qwen3.5-35B-A3B MODEL_PATH=/data/assets/hf/Qwen3.5-35B-A3B-text \
  NNODES_TRAINER=2 NNODES_ROLLOUT=4 TQ_REQUIRED_NODE_RESOURCE=TPU \
  ROLLOUT_TENSOR_PARALLEL_SIZE=2 ROLLOUT_EXPERT_PARALLEL_SIZE=2 ROLLOUT_LOAD_FORMAT=dummy \
  ROLLOUT_FP8_MOE=True VLLM_ASYNC_SCHEDULING=True USE_KL_LOSS=False \
  TRAINER_MODE=graph_trainer GRAPH_TRAINER_SPLIT_LAYERS=1 MODEL_KERNELS=all \
  OPTIM_IMPL=fused FP32_LOGITS=True SPARSECORE_OFFLOAD=True TRAINER_SCOPED_VMEM_LIMIT_KIB=65472 \
  TRAIN_BATCH_SIZE=128 PPO_MINI_BATCH_SIZE=128 ROLLOUT_N=16 MICRO_BATCH_SIZE=4 \
  LEARNING_RATE=2.5e-6 LR_WARMUP_STEPS=10 TOTAL_TRAINING_STEPS=30 \
  MAX_PROMPT_LEN=256 MAX_RESPONSE_LEN=4096 MAX_MODEL_LEN=4352 GPU_MEMORY_UTILIZATION=0.70 \
  USE_DYNAMIC_BSZ=True MAX_TOKEN_LEN_PER_GPU=32768 STATIC_MICRO_BATCH_LEN=32768 \
  STATIC_MAX_RESPONSE_LEN=4096 SEQ_BUCKET_SIZE=2048 ENABLE_THINKING=False \
  WATERMARK_BATCHES=2 MAX_OUTSTANDING_BATCHES=2 \
  VAL_MAX_SAMPLES=-1 VAL_BATCH_SIZE=1319 TEST_FREQ=10 \
  bash examples/tpu/grpo/run_qwen3_5_torchtitan.sh \
  actor_rollout_ref.actor.optim.weight_decay=0.0 \
  actor_rollout_ref.actor.optim.min_lr_factor=0.84 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.mixed_precision_reduce=bfloat16 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.gdn_fused_chunk_size=128 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.kda_document_budget=160 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.precompile_train_step=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_router_vpu_gather_bwd=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_paired_fused_dinput=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_bf16_combine=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.moe_reuse_inverse_perm=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.lce_fwd_block_sizes=[1024,2048,2560] \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.save_last_n_layers.gated_delta=1 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.optimizer_compile=separate_graph \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.compile_grad_norm=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.foreach_grad_accum=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_splash=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.graph_trainer.graph_split.expert_all_gathers_under_gdn=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_use_tokamax=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_num_stacked_q_heads=4 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_tokamax_fwd_use_experimental_scheduler=True \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.use_transposed_bwd=False \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_override=1024 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_override=2048 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_compute_block=512 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_q_dkv_override=2048 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_block_kv_dkv_override=2048 \
  ++actor_rollout_ref.actor.torchtitan.engine_kwargs.tpu.splash_attention.sa_max_block=2048 \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=CUSTOM \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.seed=null \
  ++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=0 \
  ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.verify_parity=norm \
  ++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync.release_buffers_after_sync=True \
  trainer.v1.sampler.poll_interval=0.1 \
  trainer.v1.sampler.max_off_policy_threshold=3 \
  trainer.v1.sampler.max_off_policy_strategy=wait \
  trainer.log_val_generations=0 trainer.rollout_data_dir=null \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_MOE_TILE_M="'512'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_SCALE_BEFORE_W2="'1'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_LCE_BLOCKS="'1024,256,2560'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_BIN_SLOT_LEN="'0'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_ASYNC_MB_ENQUEUE="'1'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_COMPILED_OPT_STEP="'1'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_TPU_CPU_OPT_THREADS="'24'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_MOE_SKIP_PADDED_TOKENS="'1'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_ENABLE_GDN_DYNAMIC_TILING="'1'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.TPU_SLICE_BUILDER_HEARTBEAT_INTERVAL="'30m'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_RAY_EXTRA_ENV_VARS_TO_COPY="'${VLLM_EXTRA_COPY}'"
```

Setting `VERL_TPU_BIN_SLOT_LEN=0` is important on 4K GSM8K (`-3.75 s` warm-to-warm median `update_actor` on 3-MB overflow steps vs. `32768`), and `TQ_REQUIRED_NODE_RESOURCE=TPU` prevents `TransferQueue` `ActorUnschedulableError` on GKE clusters where the Ray head pod has no allocatable CPU. In a 1-seed `2/4/5` topology comparison (`15.02 s` vs. `14.82 s`), `8T+16R` (`24` chips, `70.80 GiB` peak HBM vs. `94.74 GiB` cap) matched `16T+16R` (`32` chips) wall-clock step time while using 25% fewer chips; the recommended `2/2/3` (`wait`) operating point below targets low realized staleness (`~2.3`) and baseline-matched KL (`~3.2e-3`). Measured across 3 seeds (`SEED=1, 2, 3`, 30 steps, full 1,319-question greedy GSM8K eval; `s1` on four `2x2x1` rollout slices with `7.2 s` P2P and `20.37 s/step`, `s2`/`s3` on one `2x2x4` rollout slice with `11.4 s` P2P and `21.12 s/step` mean):

| Hardware | Batch & Async (`wm/mo/th`) | Rollout | GSM8K `val@0` -> `val@30` | Steps 11–30 Step Time (Across-Seed SD; Pooled 60-Step SD; Mean of Meds) | Throughput (Per-Chip) | Realized Staleness / `k3_kl` |
|---|---|---|---|---|---|---|
| 24-chip TPU v7x (`8T + 16R`) | `128 x 16 @ 4K`, `2/2/3 wait` | `16 x TP2/EP2` FP8 + fused decode (`async_scheduling`) | `92.04%` -> **`96.79% ± 0.39%`** | `20.87 ± 0.44 s` (pooled SD `7.23 s`, per-seed `6.38–8.52 s`; mean of meds `18.49 s`) | `51.3k` (`2,136` tok/s/chip) | `2.28` (max `3`) / `0.0032` |

For the 8K `Qwen3.5-35B-A3B-Base` DAPO-Math-17k recipe, see [`verl-project/verl-recipe` (`dapo/run_dapo_qwen3_5_35b_base_tpu.sh`)](https://github.com/verl-project/verl-recipe/pull/195).

### Qwen3.5-397B-A17B (expert parallelism) & optimized 64K Qwen3.5

Expert parallelism (`EXPERT_PARALLEL_SIZE > 1`) and context parallelism (`CONTEXT_PARALLEL_SIZE > 1`) are supported out of the box by the default `torchtitan` `main` image (`34a0d8b49`). The optimized 64K Qwen3.5 `TpuGraphTrainer` kernels ([google-pytorch/torchtitan#244](https://github.com/google-pytorch/torchtitan/pull/244)) need their own image build:

```bash
# Optional: image with the optimized 64K Qwen3.5 TpuGraphTrainer kernels
docker buildx build -t <IMAGE> --push \
  --build-arg TORCHTITAN_COMMIT=2a7f1c18211b99caf5ae15fad0f52bab97850f14 examples/tpu/grpo

# Full-parameter 8K GRPO on 64 TPU v7x chips (a 2x4x4 trainer slice and four 2x2x2 rollout slices)
ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env MODEL_NAME=Qwen3.5-397B-A17B \
  NNODES_TRAINER=8 EXPERT_PARALLEL_SIZE=8 PARAM_DTYPE=bfloat16 FP32_MASTER=True OPTIMIZER_HOST_OFFLOAD=True USE_KL_LOSS=False \
  EP_TOKEN_CHUNKS=8 EP_PAIRED_GROUPED_MM=True AC_SAVE_SPLASH_AND_ROUTING=True \
  SPARSECORE_OFFLOAD=True TRAINER_SCOPED_VMEM_LIMIT_KIB=65472 \
  USE_DYNAMIC_BSZ=True MAX_TOKEN_LEN_PER_GPU=16384 STATIC_MICRO_BATCH_LEN=16384 STATIC_MAX_RESPONSE_LEN=7680 \
  WATERMARK_BATCHES=3 MAX_NUM_SEQS=512 MAX_NUM_BATCHED_TOKENS=8192 \
  NNODES_ROLLOUT=8 ROLLOUT_TENSOR_PARALLEL_SIZE=16 ROLLOUT_EXPERT_PARALLEL_SIZE=16 ROLLOUT_LOAD_FORMAT=dummy \
  TRAIN_BATCH_SIZE=64 ROLLOUT_N=16 MAX_PROMPT_LEN=512 MAX_RESPONSE_LEN=7680 \
  bash examples/tpu/grpo/run_qwen3_5_torchtitan.sh
```

## 8. Qwen3-30B-A3B (MoE)

[`run_qwen3_30b_a3b_torchtitan.sh`](run_qwen3_30b_a3b_torchtitan.sh) runs GRPO on GSM8K with Qwen3-30B-A3B (128 experts, 8 active per token). It needs `verl-hardware-plugin` with Qwen3 MoE training (verl-hardware-plugin#88 and #112), e.g. `git -C ../verl-hardware-plugin checkout 3b5213ce624c930ea1c992bfa8c633c2e0372490`.

| TPU | Trainer slice + rollout slice | Ray cluster ([`ray-tpu-v6e-2slice.yaml`](ray-tpu-v6e-2slice.yaml), `replicas: 2`) |
|---|---|---|
| v7x (default) | `2x2x1` + `2x2x1` | `numOfHosts: 1`, `google.com/tpu: "4"`, `gke-tpu-accelerator: tpu7x`, `gke-tpu-topology: 2x2x1` |
| v5p | `2x2x4` + `2x2x4` | `numOfHosts: 4`, `google.com/tpu: "4"`, `gke-tpu-accelerator: tpu-v5p-slice`, `gke-tpu-topology: 2x2x4` |

Upload the checkpoint as in step 3 (the recipe reads `/data/assets/hf/Qwen3-30B-A3B`, or set `MODEL_PATH`), create the Ray cluster for the TPU as in step 4, then submit as in step 5:

```bash
hf download Qwen/Qwen3-30B-A3B --local-dir /tmp/Qwen3-30B-A3B
gcloud storage cp -r /tmp/Qwen3-30B-A3B gs://<BUCKET>/assets/hf/

# TPU v7x 2x2x1
ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env TRAINER_MODE=graph_trainer GRAPH_TRAINER_SPLIT_LAYERS=1 MAX_TOKEN_LEN_PER_GPU=16384 \
  bash examples/tpu/grpo/run_qwen3_30b_a3b_torchtitan.sh

# TPU v5p 2x2x4: also add "TPU_ACCELERATOR_TYPE": "v5p", "TORCH_TPU_TOPOLOGY": "2,2,4", "USE_MOE_SPARSE_CORE": "0" and
# "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY": "USE_MOE_SPARSE_CORE" to env_vars in RUNTIME_ENV
ray job submit --working-dir . --runtime-env-json "$RUNTIME_ENV" -- \
  env NNODES_TRAINER=4 N_CHIPS_TRAINER=4 NNODES_ROLLOUT=4 N_CHIPS_ROLLOUT=4 \
  TRAIN_BATCH_SIZE=128 PPO_MINI_BATCH_SIZE=128 TRAINER_MODE=graph_trainer GRAPH_TRAINER_SPLIT_LAYERS=1 \
  MAX_TOKEN_LEN_PER_GPU=32768 bash examples/tpu/grpo/run_qwen3_30b_a3b_torchtitan.sh
```

Measured (GSM8K GRPO, `MAX_RESPONSE_LEN=1024`, thinking off; medians over steps 2-8):

| Hardware (trainer) | Batch @ tokens/chip | `update_actor` | MFU |
|---|---|---|---|
| v7x 2x2x1 | 32 x 8 @16384 | 2.86 s | 0.067 |
| v5p 2x2x4 | 128 x 8 @32768 | 9.03 s | 0.110 |
