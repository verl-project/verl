# Kimi K3.1 on Ascend 950DT: public-source build

Build `docker/ascend/Dockerfile.kimi_k31` from the root of the PR checkout:

```bash
docker build --pull --network host \
  -f docker/ascend/Dockerfile.kimi_k31 \
  -t verl-kimi-k31:source .
```

The base is the official `quay.io/ascend/vllm-ascend:v0.34.0rc1-a5` image. See the [official 950DT image instructions](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/getting_started/quick_start/ascend_image/atlas-950dt.inc.md) and [Kimi K3.1 Pro support documentation](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/Kimi-K3.1-Pro.md). The host needs compatible Ascend drivers, firmware and Ascend Docker Runtime. This release image supplies CANN 9.3, Torch 2.10 and TorchNPU 2.10.0.post7, including its public CANN operator bindings. Earlier MLA-only K3 rollout releases are insufficient for K3.1 DSA.

| Component | Public source / build ref |
| --- | --- |
| vLLM | [vllm-project/vllm](https://github.com/vllm-project/vllm), `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (`v0.34.0`) |
| vLLM-Ascend | [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend), `f76408ca5744871adfe43a15a31a458d973b45fd` (`v0.34.0rc1`) |
| Catlass | [cann/catlass](https://gitcode.com/cann/catlass), pinned by the selected vLLM-Ascend `.gitmodules` (`41bf90da655bba3c66d0acd7e00abe33960ecfd6`) |
| FSDPTurbo | [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo), `f904bd85a54be5c6f2b1e83b0acd15e8719020a8` |
| FLA NPU | [flashserve/flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu), `3ecae21d8a69f3a88ec657fc295a028b211b9da5` |
| verl | This checkout, copied as the Docker build context |

vLLM and vLLM-Ascend are rebuilt, including Ascend custom kernels. FLA builds its A5 wheel from source with `FLA_NPU_SOC=ascend950`; FSDPTurbo is installed from a locally built source wheel. Ordinary Python dependencies come from their public package distributions. There are no runtime archives, private base tags, copied server packages, mounted source dependencies or checkpoint/data files in the recipe. The default build leaves the official image's matching Torch/TorchNPU/triton-ascend versions constrained; it excludes verl's unrelated shared triton pin from the image-specific requirements. Transformers is pinned to 5.19.0 as required by this rollout pair; the generic verl dependency bound is not used to downgrade this model-specific image.

The image installs the selected FSDPTurbo source unchanged. The indexer Q/K dtype correction for FP32 master weights belongs in FSDPTurbo and is tracked separately; it is not applied during this build. The selected upstream commit does not yet contain that correction, so FP32-master full training remains pending its upstream fix and validation.

Build refs, `BASE_IMAGE`, `MAX_JOBS` and `KIMI_SOC_VERSION` are Docker build arguments. The default target is `ascend950dt_9581`; select the actual device variant when building on another 950DT system. `PIP_INDEX_URL` defaults to the public Huawei Cloud PyPI mirror and can be overridden. `GITHUB_ARCHIVE_BASE` defaults to `https://codeload.github.com`; a restricted network can use a read-only HTTP cache containing the same public archives at `<owner>/<repo>/tar.gz/<commit>`. Source archive hashes are recorded in `/opt/kimi-source-archives.txt`. The Catlass source is fetched separately because GitHub archives do not include submodules.

Keep the vLLM/vLLM-Ascend pair matched when changing them; do not combine unrelated nightly and release dependencies. For reproducibility, retain the resolved base digest from the build log, `/opt/kimi-source-refs.txt` and `/opt/kimi-python-packages.txt` from the image.

The build checks native model imports, rollout architecture registration and required TorchNPU operator interfaces. These checks do not allocate an NPU or establish numerical correctness. Run the same check with the host driver available using the device/driver mounts recommended in the official image instructions:

```bash
docker run --rm --net host \
  -e ASCEND_VISIBLE_DEVICES=0 \
  verl-kimi-k31:source \
  bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; python3 /opt/verl/docker/ascend/kimi_k31/check_runtime.py'
```

Models, datasets and outputs must be mounted separately. The image opens Bash and has no custom entrypoint. CANN and FLA initialization is in `examples/grpo_trainer/run_kimi_k31_28_nodes.sh`; select this image's CANN with `CANN_ENV_SCRIPT=/usr/local/Ascend/ascend-toolkit/set_env.sh`. A separate custom command must initialize the image's environment in its own shell before importing NPU libraries:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="/opt/fla-npu-opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="/opt/fla-npu-opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The historical 28-node settings are recorded in `examples/grpo_trainer/run_kimi_k31_28_nodes.sh`. It retains the historical training topology and parameters while using native framework interfaces. The former task-local compatibility classes and runtime patches have been removed; this simplified launcher has not completed a new 28-node validation. The official release base has passed a BF16 NPU allocation and reduction on an Ascend950DT_9581 host. The complete source rebuild, image-expanded TND accuracy and full training validation are still pending. The previous private snapshot's three-step result is not validation of this recipe.
