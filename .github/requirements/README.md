# Ergo export compatibility environment

The `ergo_export_compatibility` job in `cpu_unit_tests.yml` runs the export/reload, rollout conversion, quantizer, and manifest regressions on Linux x86_64 with Python 3.12.15, CPU Torch 2.14.1, Transformers 5.25.0, and PEFT 0.19.1. The models are tiny random local fixtures; no model download or GPU is needed. The job fails if either native Ergo regression is absent or any selected case is skipped.

This is an isolated source-compatibility environment. Transformers 5.25 provides native Ergo but is outside verl's current package dependency range. The job imports this checkout through `PYTHONPATH`, without installing verl or changing the default `uv.lock` environment. It does not qualify package installation, full engine initialization, live NIXL/vLLM transfer, training, or GPU execution.

Regenerate the hashed dependency closure from the repository root using uv 0.13.13:

```bash
uv --no-config pip compile .github/requirements/ergo-export-cpu.in \
  --python-version 3.12.15 --python-platform x86_64-manylinux_2_28 \
  --generate-hashes --output-file .github/requirements/ergo-export-cpu.txt
```

To reproduce locally on the same platform:

```bash
uv --no-config venv --python 3.12.15 .venv-ergo-export
uv --no-config pip sync --python .venv-ergo-export/bin/python \
  --require-hashes .github/requirements/ergo-export-cpu.txt
uv --no-config pip check --python .venv-ergo-export/bin/python
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 VERL_USE_EXTERNAL_PLUGINS=none PYTHONPATH="$PWD" \
  .venv-ergo-export/bin/python -m pytest -q \
  tests/workers/test_fsdp_hf_export_layout_on_cpu.py \
  tests/workers/rollout/test_vllm_moe_param_converter_on_cpu.py \
  tests/workers/test_fsdp_rollout_quantizer_on_cpu.py \
  tests/checkpoint_engine/test_sharded_nixl_layout_on_cpu.py \
  --junitxml=ergo-export.xml
```

The workflow also verifies the imported runtime and checks the JUnit report for the native Ergo passes. Keep those checks when changing the selected tests; ordinary pytest success can hide missing optional model support.
