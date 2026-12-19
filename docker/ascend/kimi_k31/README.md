# Kimi K3.1 validated Ascend runtime

`../Dockerfile.kimi_k31` packages the tested Ascend 950DT environment. It follows the repository's Ascend image layout, with CANN, Python dependencies, training/rollout backends and verl in the image. Model checkpoints, datasets, host drivers and credentials are excluded.

This is an offline snapshot build. The tested CANN build and Kimi-enabled vLLM-Ascend sources are not reproducible by installing their version strings alone. Use the recorded base image and runtime archive; a generic CANN image or an unmodified vLLM-Ascend checkout is not an equivalent substitute.

| Component | Tested version |
| --- | --- |
| Architecture / OS / Python | aarch64 / openEuler 24.03 / 3.12.13 |
| CANN | 9.2.0, captured toolkit build |
| PyTorch / torch-npu | 2.10.0+cpu / 2.10.0.post6 |
| Transformers / Ray | 5.14.1 / 2.48.0 |
| vLLM | 0.30.0, captured Kimi-enabled sources |
| vLLM-Ascend | captured 0.30.0 development sources |
| FLA NPU | flash-linear-attention-npu-a5 26.11.0 |
| FSDPTurbo | 1b62e3cd451fc6a8a4e5a99e9f41cb2c11572407 plus the recorded DSA key-dtype fix |

The base image is `codex-kimi-k31:tnd-20261219`, image ID `sha256:d734860acf791af92d0a35cdf17a0f1bf1946c227438b487ecf9b2c585faf88c`. Load its exported archive before building on another host. `runtime-manifest.json` in the resulting image records dependency source paths and file hashes. `SHA256SUMS` verifies both build archives.

```bash
docker build --network none -f docker/ascend/Dockerfile.kimi_k31 \
  --build-arg BASE_IMAGE=codex-kimi-k31:tnd-20261219 \
  -t kimi-k31:validated /path/to/validated-build-context
```

The build context contains `runtime.tar.gz`, `verl.tar.gz`, `runtime.sha256`, `verl.sha256` and the combined `SHA256SUMS`. Keep these immutable artifacts with the image. The runtime archive contains the resolved Python packages and native operators, and the verl archive contains the source snapshot without Git metadata or runtime observers. Separate unpack stages allow source-only rebuilds to reuse the much larger runtime layer.

At runtime, expose the Ascend devices and mount the host driver and DCMI read-only, as for the repository's other Ascend images. Mount model/data/output directories separately. Use an empty read-only mount at `/home/cann/920_b111/cann-9.2.0/opp/vendors/cust`; the historical toolkit vendor directory must remain isolated. The image includes the toolkit itself, so do not replace it with an unrelated host CANN installation.

The default command opens Bash. For a non-interactive command, pass it after the image name. The entrypoint selects one Python environment and the matching FLA OPP before any framework imports. `docker exec` does not rerun the entrypoint; invoke `bash /opt/kimi-runtime/entrypoint.sh <command>` explicitly when starting another process with `docker exec`.

The 28-node launcher is `/opt/verl/examples/grpo_trainer/run_kimi_k31_28_nodes.sh`. Pass the model/data/output and network settings explicitly. The historical 224-device run and the reduced-expert validation runs are separate results; this image does not imply that full 28-node training has been repeated.
