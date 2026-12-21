# Kimi K3.1 on Ascend 950DT: public-source build

Build `docker/ascend/Dockerfile.kimi_k31` from the root of the PR checkout:

```bash
docker build --pull --network host \
  -f docker/ascend/Dockerfile.kimi_k31 \
  -t verl-kimi-k31:source .
```

The base is the official `quay.io/ascend/vllm-ascend:v0.30.0.post2-a5` image. See the [official 950DT image instructions](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start/ascend_image/atlas-950dt.inc.md) and [Kimi K3.1 Pro support documentation](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Kimi-K3.1-Pro.md). The host needs compatible Ascend drivers, firmware and Ascend Docker Runtime; the image supplies the user-space CANN and Torch stack.

| Component | Public source / build ref |
| --- | --- |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm), `v0.30.0` |
| vLLM-Ascend | [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend), `v0.30.0.post2` |
| FSDPTurbo | [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo), `1d37d213074f0e140137be3abdeb807e732cf05b` |
| FLA NPU | [flashserve/flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu), `3ecae21d8a69f3a88ec657fc295a028b211b9da5` |
| verl | This checkout, copied as the Docker build context |

vLLM and vLLM-Ascend are rebuilt, including Ascend custom kernels. FLA builds its A5 wheel from source with `FLA_NPU_SOC=ascend950`; FSDPTurbo is installed from a locally built source wheel. Ordinary Python dependencies come from their public package distributions. There are no runtime archives, private base tags, copied server packages, mounted source dependencies or checkpoint/data files in the recipe. The default build leaves the official image's matching Torch/TorchNPU/triton-ascend versions constrained; it excludes verl's unrelated shared triton pin from the image-specific requirements.

`fsdpturbo-indexer-dtype.patch` is the two-line native dependency fix used with FP32 master weights: LayerNorm can return an FP32 index key under autocast while its query is BF16, and the fused indexer requires matching dtypes. `git apply --check` ensures that the patch matches the pinned source. No DSA implementation is duplicated in verl.

Build refs and `BASE_IMAGE` are Docker build arguments. Keep the vLLM/vLLM-Ascend pair matched when changing them; do not combine unrelated nightly and release dependencies. For reproducibility, retain the resolved base digest from the build log, `/opt/kimi-source-refs.txt` and `/opt/kimi-python-packages.txt` from the image.

The build checks native model imports, rollout architecture registration and required TorchNPU operator interfaces. These checks do not allocate an NPU or establish numerical correctness. Run the same check with the host driver available using the device/driver mounts recommended in the official image instructions:

```bash
docker run --rm --net host \
  -e ASCEND_VISIBLE_DEVICES=0 \
  verl-kimi-k31:source \
  python /opt/verl/docker/ascend/kimi_k31/check_runtime.py
```

Models, datasets and outputs must be mounted separately. The entrypoint only initializes the image's CANN environment and source-built FLA operator path. It does not select a server-side Python environment or private operator tree.

The historical 28-node settings are recorded in `examples/grpo_trainer/run_kimi_k31_28_nodes.sh`. That reproduction launcher still includes the original site's runtime preparation and operator checks; it must not be presented as a validated launcher for this new public stack. Public-stack build, image-expanded TND accuracy and full training validation are pending. The previous private snapshot's three-step result is not validation of this recipe.
