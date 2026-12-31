# Ascend Documentation E2E Test

These tests execute commands from the public [source installation](../../../docs/ascend_tutorial/zh/get_start/container_source_install.rst),
[installation](../../../docs/ascend_tutorial/zh/get_start/install_guidance.rst),
[Docker](../../../docs/ascend_tutorial/zh/get_start/dockerfile_build_guidance.rst), and
[Quick Start](../../../docs/ascend_tutorial/zh/get_start/quick_start.rst) guides.

| CI job | What it verifies |
| --- | --- |
| CPU documentation checks | Check the documented commands, Bash syntax, and installer pins against the version tables. Exercise the workers with pytest. |
| A3 vLLM Docker build (ARM64 CPU) | Build the image using the checkout's Dockerfile and patches, then check installed package metadata. The Dockerfile clones verl and its submodules from upstream. |
| New A3 vLLM image (manual workflow, 8 NPUs) | Pull the ARM64 job's image by its SWR digest and run one GRPO step per backend (FSDP2 and Megatron) from the image's installed source at `/verl`. |
| Published A3 vLLM image (8 NPUs) | Run one GRPO step from the installed source at `/verl` with FSDP2 and Megatron. |
| CANN source installation (16-NPU runner) | Create the documented Conda environment, install the checked-out commit, check imports and run one GRPO step on 8 NPUs for each FSDP2/Megatron × vLLM/SGLang combination. |

The [dedicated workflow](../../../.github/workflows/e2e_doc_installation_ascend.yml)
runs on upstream `main` every Sunday at 04:30 Beijing time (Saturday 20:30 UTC).
The weekly run checks the docs, builds and inspects the Docker image, and runs
two published-image cases followed by four source installations, one NPU case at a time.
Pull requests and daily Ascend jobs do not trigger this workflow.

For a manual run, open **Actions → Ascend Documentation E2E Test → Run workflow**
in `verl-project/verl`, select `main`, and choose a `test_case`. Use `all` for the
weekly suite or select `fsdp2_vllm`, `megatron_vllm`, `fsdp2_sglang`, or
`megatron_sglang` for a single source installation. A vLLM selection also runs the
Docker build and the corresponding published-image case.

Only the manual `built_vllm_image` case publishes to SWR.
This runs the CPU checks, builds the image once, and runs its two Quick Starts
one at a time. The build job uses the upstream `SWR_USERNAME` and
`SWR_PASSWORD` secrets to push a unique temporary tag to
`swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/verl/verl-presmoke`.
If the A3 cluster needs credentials to pull from this repository, configure the
read-only `SWR_PULL_USERNAME` and `SWR_PULL_PASSWORD` secrets for the job container.
The `doctest-*` tag prefix is retained for compatibility with SWR retention policies.

Quick Start requires a completed training step with a finite `actor/pg_loss`
in the trainer's console output. NPU jobs upload that output as a per-case
artifact and retain it for seven days.

## Run locally

Run these commands from the repository root. The read-only checks need Bash
and Python 3.10+. `DOC_E2E_PYTHON` selects the extraction interpreter.
On Windows, `DOC_E2E_TEST_BASH` selects Git Bash for the pytest suite.

```bash
runner=tests/e2e/doc_installation/scripts/run_tests.sh
bash "$runner" installation check
DRY_RUN=1 bash "$runner" quickstart fsdp2_vllm
python3 -m pytest -q tests/special_sanity/test_doc_installation.py
```

To build the documented A3 vLLM image on an ARM64 Docker host:

```bash
ALLOW_INSTALL=1 bash "$runner" installation docker
```

For Quick Start in an installed Ascend environment or source installation in
a disposable CANN container with Conda, point both workers to local inputs:

```bash
export MODEL_PATH=/path/to/Qwen3-0.6B GSM8K_DATASET_PATH=/path/to/gsm8k
bash "$runner" quickstart fsdp2_vllm
ALLOW_INSTALL=1 INSTALL_BACKEND=sglang INSTALL_CASE=megatron_sglang \
  bash "$runner" installation source
```

- Source installation defaults to `fsdp2_vllm`. `INSTALL_CASE` must match
  `INSTALL_BACKEND`. The worker clones the current commit. Use `VERL_REPOSITORY`
  and `VERL_REVISION` to select another source. Set `KEEP_INSTALL_WORKDIR=1`
  to retain its temporary Conda environment, or supply an empty `INSTALL_WORKDIR`.
- Quick Start defaults to one training step and eight logical devices. Set
  `TOTAL_TRAINING_STEPS` and `NDEVICES_PER_NODE` to override them. Supply both
  `TRAIN_FILE` and `TEST_FILE` to reuse parquet files, or set `GSM8K_OUTPUT_DIR`
  to choose the preprocessing output directory. `CANN_ENV_SCRIPT` and
  `ATB_ENV_SCRIPT` select local environment scripts. The worker prints the path
  to its temporary training log. Set `DOC_E2E_QUICKSTART_LOG` to use a specific
  log file.
- Source and Docker modes support `ALLOW_INSTALL=1 DRY_RUN=1`. To inspect the
  planned images, run `python3 tests/e2e/doc_installation/scripts/doc_commands.py matrix`
  with `--method source` or `--method prebuilt` and optionally `--case`.
- On the A3 runner, source installation uses the TUNA conda-forge mirror,
  the Huawei Cloud PyPI mirror, and a writable `HF_DATASETS_CACHE`. Documented
  Git clones and submodule updates get up to three attempts, with a 20-minute
  limit per attempt. Git aborts HTTP transfers below 10 KiB/s for 120 seconds.
  For local diagnosis set `DOC_E2E_GIT_ATTEMPTS`, `DOC_E2E_GIT_TIMEOUT`,
  `DOC_E2E_GIT_RETRY_DELAY`, `GIT_HTTP_LOW_SPEED_LIMIT` or `GIT_HTTP_LOW_SPEED_TIME`.
