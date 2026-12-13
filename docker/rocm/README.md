# ROCm (AMD GPU) Dockerfile of verl

This directory provides the Docker recipe for running verl on **AMD GPUs with
the ROCm software stack**. The NVIDIA images described in
[`../README.md`](../README.md) do not work on AMD hardware, so use
[`Dockerfile.rocm`](Dockerfile.rocm) instead.

For an end-to-end walkthrough (build, run, and example PPO/GRPO commands), see
the tutorial: [`docs/amd_tutorial/amd_quick_start.rst`](../../docs/amd_tutorial/amd_quick_start.rst).

> The other `Dockerfile.rocm*` / `Apptainerfile.rocm` files in this directory are
> kept only as historical references for older verl releases (ROCm 6.x, pinned
> verl 0.3.x / 0.4.x). New work should target `Dockerfile.rocm`; MXFP8 RL on
> MI350 / MI355 uses [`Dockerfile.rocm103`](#dockerfilerocm103-mxfp8-rl-on-mi350--mi355).

## Supported Hardware

The image targets the following GPU architectures (set via `PYTORCH_ROCM_ARCH`
in `Dockerfile.rocm`):

- `gfx942` — MI300 series (MI300X / MI300A / MI325X)
- `gfx950` — MI350 series (MI350X / MI355X)

Other architectures (e.g. `gfx90a` for MI200/MI250) are not validated here.

## Key Versions

| Component | Version |
| --------- | ------- |
| ROCm | 7.14 |
| Python | 3.12 |
| PyTorch | 2.12.0+rocm7.14 |
| Triton | 3.7.0 |
| vLLM | v0.34.0 source @ `62d4bc3c7` + [vllm#61872](https://github.com/vllm-project/vllm/pull/61872) + [vllm#71171](https://github.com/vllm-project/vllm/pull/71171) (not merged yet, applied from [patches/](patches/vllm-moe-padding-direct-reload.patch)) |
| SGLang | 0.5.23 source @ `97c6978369` |
| transformers | 5.18.0 |
| TileLang | 0.1.10 |
| Flash Attention | ROCm fork (CK backend) @ `v2.8.3` |
| TransformerEngine |2.14.0 ROCm fork @ `e6ede467` |
| aiter | ROCm @ `b5e03ed19` |
| megatron-core | 0.18.0 |


## What the Image Contains

Starting from a base image  `rocm/primus:v26.4` , `Dockerfile.rocm` installs:

**Prebuilt (downloaded), not compiled:**
- ROCm 7.14 runtime + dev packages (via the `repo.radeon.com` apt repo)
- `torch`, `apex`, `torchaudio`, `torchvision`, `triton` — prebuilt in base images.
- Flash Attention, TransformerEngine (ROCm fork)

**Built from source (pinned commits):**
- vLLM
- SGLang

**Also installed:** `cupy-rocm`, `mbridge`, `megatron-core`, `megatron-bridge`,
`transformers`, and the verl package itself.



## Building Locally

```sh
DOCKER_BUILDKIT=1 docker build \
    -f docker/rocm/Dockerfile.rocm \
    -t verl-rocm:local .
```

The vLLM build uses `MAX_JOBS=64`.

### Useful build arguments

| Build arg | Default | Purpose |
| --------- | ------- | ------- |
| `BASE_IMAGE` | `rocm/primus:v26.4` | Base image providing ROCm, torch, Flash Attention, TransformerEngine and aiter. |
| `VLLM_TAG` / `SGLANG_TAG` / `VERL_TAG` | pinned | Source commits for the from-source components. |

## Dockerfile.rocm103: MXFP8 RL on MI350 / MI355

[`Dockerfile.rocm103`](Dockerfile.rocm103) builds verl's Megatron + vLLM stack for
[MXFP8 RL on AMD ROCm](../../docs/low_precision/mxfp8_rocm.md) (gfx950) on top of
`rocm/primus:v26.10`, which ships the ROCm 10.3 "TheRock" SDK, PyTorch 2.16 and
Transformer Engine 2.21 (ROCm fork, with HipKittens MXFP8 GEMMs and the CK BF16
grouped GEMM), aiter and FlyDSL. Nothing in that stack is rebuilt or replaced; the
Dockerfile adds:

| Component | Version |
| --------- | ------- |
| vLLM | v0.34.0, built from source |
| megatron-core / megatron-bridge | `core_v0.19.2` / v0.6.2 |
| transformers / tokenizers | 5.18.0 / 0.23.3 |
| TileLang | 0.1.15 |
| NVIDIA ModelOpt | 0.47.0 |

```sh
DOCKER_BUILDKIT=1 docker build -f docker/rocm/Dockerfile.rocm103 -t verl:rocm103 .
```

vLLM 0.34 needs three fixes on ROCm. They are kept as separate files in
[`patches/`](patches/) (`vllm-0.34-rocm-*.patch`, each with a description at the
top) and applied when the image is built.

## Release History

- 2026/11/13: vLLM v0.32.0 @`5df63a720` (+ vllm#61872), aligned with verl's CUDA
  stack; TileLang 0.1.10 kept (no longer uninstalled); transformers==5.16.1,
  mcore_bridge==1.7.0, TransferQueue==0.1.11, verl @`3503bec34`. Same ROCm 7.14
  base (`rocm/primus:v26.4`), torch==2.12.0, triton==3.7.0; targets gfx942 / gfx950.
  Prebuilt as `verlai/verl:rocm7.14_torch2.12_release_1112`.

- 2026/07/20: ROCm 7.14 stack — torch==2.12.0, triton==3.7.0, vLLM @`18d87a87d`,   SGLang @`0801cc05ed`, 
  Flash Attention (CK) @`v2.8.3`, TransformerEngine @`e6ede467`,
  aiter @`b5e03ed19`, megatron-core==0.18.0; targets gfx942 / gfx950.

- 2026/06/03: ROCm 7.0.2 stack — torch==2.9.1, triton==3.5.1, vLLM @`1ff9d3353`,
  Flash Attention (CK) @`83f9e450`, TransformerEngine @`386bd316`,
  aiter @`45c428e54`, megatron-core==0.16.0; targets gfx942 / gfx950.
