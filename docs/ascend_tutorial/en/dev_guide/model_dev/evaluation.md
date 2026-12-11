# Model Evaluation

Last updated: 11/17/2026.

Qwen3-30B is used as an example. Replace `/path/to/Qwen3-30B` with your exported HF model directory. Follow the [Ascend installation guide](../../get_start/install_guidance.rst) to install the selected vLLM-Ascend or SGLang backend, mount the NPU driver/CANN libraries, and source the installed CANN `set_env.sh` in the server environment. Before serving, verify `python -c "import torch, torch_npu; assert torch.npu.is_available()"`. The AISBench client can run in a separate environment.

## 1. Install AISBench

Install AISBench in the shell/container that will run the client; it may run on a separate host that can reach the inference server. Reuse an existing checkout by setting `AIS_BENCH_ROOT`. The [official Gitee repository](https://gitee.com/aisbench/benchmark) is another source. If neither host is reachable, transfer a checkout and its dependencies from a connected machine. The Python configuration below follows the [current upstream streaming template](https://github.com/AISBench/benchmark/blob/5205238fbaaff7dfb1894c5f7745cc1eae00529b/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py); older releases may use different class names and import paths. Use the template shipped with your selected AISBench revision.

```bash
export AIS_BENCH_ROOT="${AIS_BENCH_ROOT:-${HOME}/benchmark}"
if [ ! -d "${AIS_BENCH_ROOT}/ais_bench" ]; then
    git clone https://github.com/aisbench/benchmark.git "$AIS_BENCH_ROOT"
fi
cd "$AIS_BENCH_ROOT"
pip install -e .
pip install math_verify latex2sympy2_extended
pip check
ais_bench --help
```

AISBench requires Python 3.10 or 3.11. Create and activate a matching environment before running `pip install -e .`, for example `conda create -n aisbench python=3.10 -y && conda activate aisbench`; the default `/usr/bin/python3.9` on some hosts fails with a `python_requires` error.

On Ascend/aarch64 hosts, `pip check` may exit non-zero because dependency resolution pulls in CUDA-only `nvidia-*` packages (for example `nvidia-cusparselt-cu13 ... is not supported on this platform`). This does not mean the AISBench installation failed; treat a working `ais_bench --help` as the installation success criterion.

## 2. Prepare the Evaluation Dataset

```bash
cd "$AIS_BENCH_ROOT"
mkdir -p ais_bench/datasets
wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/math.zip -O ais_bench/datasets/math.zip
unzip -o ais_bench/datasets/math.zip -d ais_bench/datasets
test -f ais_bench/datasets/math/test_prm800k_500.jsonl
```

The last command verifies the file expected by the dataset configuration. If the download times out, retry it or download the same archive on a connected machine and transfer it to `$AIS_BENCH_ROOT/ais_bench/datasets`. Unpack it so that `ais_bench/datasets/math/test_prm800k_500.jsonl` exists, or set an absolute `path` in the dataset configuration. A dataset configuration name (such as `math500_gen_0_shot_cot_chat_prompt`) is not the archive filename.

## 3. Export or Convert Weights

Current verl uses **Megatron-Bridge** (the `megatron.bridge` module, with MindSpeed-Bridge on NPU), not the legacy optional `mbridge` package. Install the Megatron dependencies from the Ascend guide if using that backend. Set `actor_rollout_ref.actor.megatron.use_mbridge=True` and include `hf_model` in `actor_rollout_ref.actor.checkpoint.save_contents` to export HF weights; the Megatron export is under `actor/model/huggingface/`. Use an existing HF export directly for serving.

For sharded FSDP weights, merge the **actor** checkpoint directory first:

```bash
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /path/to/global_step_N/actor \
    --target_dir /path/to/Qwen3-30B
```

For Megatron sharded checkpoints, see the [checkpoint conversion section](../../../../advance/checkpoint.rst#convert-fsdp-and-megatron-checkpoints-to-huggingface-format-model). The migration script documented there exists in the current source and is only needed for legacy layouts. Run the merger in a compatible verl/Transformers environment; import errors such as a missing `AutoModelForVision2Seq` indicate mismatched dependencies.

## 4. vLLM Evaluation

```bash
vllm serve /path/to/Qwen3-30B \
    --served-model-name qwen3-30b \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 24 \
    --max-model-len 22528 \
    --max-num-batched-tokens 22528 \
    --enforce-eager \
    --trust-remote-code \
    --distributed-executor-backend mp \
    --tensor-parallel-size 8 \
    --data-parallel-size 1 \
    --generation-config vllm \
    --port 8080
```

Adjust tensor parallelism to the available logical NPUs and the model's memory requirements. `--gpu-memory-utilization` retains its upstream name on NPU, and `mp` is a supported single-node multiprocessing backend. `--trust-remote-code` and `--generation-config vllm` are valid vLLM options.

Edit `$AIS_BENCH_ROOT/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py` with the following Python configuration. Replace `path` with the exported model/tokenizer directory; `model` must match `--served-model-name`, and `host_ip`/`host_port` must point to the server:

```python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="vllm-api-stream-chat",
        path="/path/to/Qwen3-30B",
        model="qwen3-30b",
        stream=True,
        request_rate=0,
        retry=2,
        host_ip="localhost",
        host_port=8080,
        max_out_len=8192,
        batch_size=1,
        trust_remote_code=False,
        generation_kwargs=dict(temperature=0, seed=1234),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
```

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```

## 5. SGLang Evaluation

Use a separate server environment with SGLang installed as described in the [installation guide](../../get_start/install_guidance.rst). Before starting the endpoint, export the environment variables required by the installation guide's "SGLang Usage Precautions" section:

```bash
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m sglang.launch_server \
    --model-path /path/to/Qwen3-30B \
    --served-model-name qwen3-30b \
    --device npu \
    --attention-backend ascend \
    --tp-size 8 \
    --dp-size 1 \
    --port 8005
```

Reuse the streaming AISBench configuration above with `host_port=8005`. Both backends expose `/v1/chat/completions`; no legacy SGLang-specific client imports are needed. Run from the AISBench root:

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```
