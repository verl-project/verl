# Experimental Ascend images with uv

The [test workflow](../../.github/workflows/docker-build-ascend-uv.yml) builds
five images for Linux amd64 and arm64 with Python 3.12. Each image includes
FSDP2 and Megatron dependencies. Existing daily builds, their 30-day retention
policy and all CI consumers stay unchanged. A follow-up PR can test these
images before any daily Dockerfiles or workflows are replaced.

| Dockerfile in [docker/ascend/uv](../../docker/ascend/uv) | Image variant | Training extra | Rollout extra |
| --- | --- | --- | --- |
| `Dockerfile.ascend_9.3.0_a2` | `vllm-910b` | `megatron-0182` | `vllm-a2` |
| `Dockerfile.ascend_9.3.0_a3` | `vllm-a3` | `megatron-0182` | `vllm-a3` |
| `Dockerfile.ascend_9.3.0_a5` | `vllm-950` | `megatron-0182` | `vllm-a5` |
| `Dockerfile.ascend.sglang_9.1.0_a3` | `sglang-a3` | `megatron-0180` | `sglang-a3` |
| `Dockerfile.ascend.sglang_9.1.0_a5` | `sglang-950` | `megatron-0180` | `sglang-a5` |

## Get the test images

Changes to either workflow, Dockerfiles, build helpers, source preparation, Bridge patch or
`pyproject.toml` trigger a run on PRs targeting `main` and on pushes to
`main`. Maintainers can also run the workflow manually. All ten native builds
share one `uv.lock` and `sources.lock`. Fork and Dependabot PRs run the full
Dockerfile including `validate.py` without logging in to Quay or pushing images.

For other runs, the [per-image workflow](../../.github/workflows/docker-build-ascend-uv-image.yml)
publishes each variant as soon as its amd64 and arm64 builds pass. A failure in
one variant leaves the others free to publish. Use the pull commands in the job
summaries from the same run and attempt. Quay expires the `uv-test-*` tags
after seven days.

Each temporary architecture tag has its own one-day expiry in the staging
repository. The workflow removes both tags after verifying the published
index. If a build fails or a run is cancelled, Quay expires any remaining
tags automatically. After the staging tags or lock artifact expire, rerun
the entire workflow to rebuild from a fresh snapshot.

## Resolve and build from the repository root

Use Linux, Git and uv 0.13.6 in a fresh checkout. vLLM imports CPU PyTorch
and setuptools-rust while preparing metadata. The explicit SoC avoids
hardware discovery. Each Dockerfile sets its own SoC for compilation.

```bash
(
    cd environments/ascend
    bash prepare.sh
    uv venv --python 3.12
    uv pip install --no-deps 'torch==2.13.0+cpu' --index https://download.pytorch.org/whl/cpu
    uv pip install torch setuptools==80.10.2 setuptools-scm setuptools-rust wheel
    SOC_VERSION=ascend950dt_9582 uv lock
)
uv sync --project environments/ascend --locked --dry-run \
    --extra megatron-0182 --extra vllm-a3
docker build -f docker/ascend/uv/Dockerfile.ascend_9.3.0_a3 \
    --build-arg VERL_REVISION="$(git rev-parse HEAD)" -t verl-ascend:a3 .
```

Reuse the same lockfiles for the other four Dockerfiles. The revision must
be fetchable from `VERL_REPOSITORY` (defaults to upstream). Omitting
`VERL_REVISION` selects upstream main. The image activates
`/opt/verl/ascend/.venv` and installs verl from `/verl`.

To inspect a training-only environment, omit the rollout extra. Omit both
extras for FSDP2 alone. Check the resolved torch and torch-npu versions
against the intended CANN runtime. Set `UV_PROJECT_ENVIRONMENT` to a different
directory for each environment you want to keep.

## Upgrading dependencies

The base follows `requirements-npu.txt` and verl's Transformers range.
uv resolves training and rollout together. The conflict sets in
[pyproject.toml](pyproject.toml) restrict which extras can be combined.

- **vLLM** uses the empty-device build. Update the Git tag, Ascend plugin
  branch and build versions together. The plugin supplies torch, torch-npu,
  Triton and Transformers pins. The 0.34.0 stack selects torch-npu 2.13.0.post2
  and triton-ascend 3.6.0.post4. Check the CPU torch bootstrap and base ranges.
- **SGLang** uses the tag in [prepare.sh](prepare.sh) and the build version
  in `pyproject.toml`. The script copies `python/pyproject_npu.toml` unchanged.
  SGLang 1.0.0 selects Transformers 5.19.0. Review the torch, torch-npu, Triton
  and kernel releases when upgrading.
- **MindSpeed** caps NumPy at 1.26.0, while SGLang's Triton post2 requires
  1.26.4. Source preparation relaxes only that line in the SGLang-side
  checkout. The vLLM stack uses MindSpeed's original requirements.
- **Bridge and OpenCV** retain metadata exceptions. The Bridges declare
  incompatible Transformers versions and GPU dependencies. The training
  extras supply their Ascend dependencies. vLLM requires OpenCV 4.13 or
  newer, which declares NumPy 2, while Ascend uses NumPy 1.x. Revisit these
  exceptions during upgrades and test the affected functionality on hardware.

Git sources in `uv.lock` include commit IDs. The two local paths also need
`sources.lock`, which records the commits that `prepare.sh` checks out before
uv reads the metadata. Use a fresh checkout to refresh all upstream refs.
`uv lock --upgrade` alone keeps the prepared local sources.

## Inspect or replay a build

Use the image digest for exact execution. To inspect the Python selection
from a test image, restore the source paths before checking the lock.

```bash
image="quay.io/ascend/verl:uv-test-vllm-a3-${RUN_ID}-${ATTEMPT}"
docker pull "$image"
snapshot=$(mktemp -d)
id=$(docker create "$image")
for file in pyproject.toml uv.lock sources.lock prepare.sh installed.txt system.txt build.txt pip-check.txt; do
    docker cp "$id:/opt/verl/ascend/$file" "$snapshot/"
done
docker rm "$id"
bash "$snapshot/prepare.sh"
uv sync --project "$snapshot" --locked --dry-run --extra megatron-0182 --extra vllm-a3
```

[install.sh](../../docker/ascend/uv/install.sh) handles the CANN environment,
editable Bridges, vLLM-Ascend submodules, Qwen3-ASR patch and SGLang kernels.
The image includes the build scripts and patch. CI records the CANN base
digest, architecture, versions, build variables and verl commit in `build.txt`.
Each image also records vLLM-Ascend submodules or SGLang kernel archive and
wheel checksums. Inspect `installed.txt` for the virtual environment,
`system.txt` for the base interpreter and `pip-check.txt` for metadata
conflicts after custom installs.
