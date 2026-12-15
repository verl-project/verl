# Model Evaluation

Last updated: 11/17/2026.

The following uses Qwen3-30B as an example. Replace `/path/to/Qwen3-30B` with the directory of the exported Hugging Face model after training. First, follow the [Ascend Installation Guide](../../get_start/install_guidance.rst) to install the selected vLLM-Ascend or SGLang backend. In the server environment, mount the driver and CANN libraries, and source the `set_env.sh` script of the installed CANN. Before starting the service, verify the environment by running `python -c "import torch, torch_npu; assert torch.npu.is_available()"`. The AISBench client can use an independent environment.

## 1. Installing AISBench

Install AISBench in the shell or container where you actually run the evaluation client. You can also install it on a standalone host that can access the inference service. AISBench requires Python 3.10 or later. However, its dependency pandas<2.0.0 has no Python 3.12 wheel, so `pip install -e .` fails under Python 3.12. Therefore, prepare a Python 3.10 or 3.11 interpreter environment first, and do not directly use the system-provided Python 3.9. Set `AIS_BENCH_ROOT` when reusing a local repository. The [official Gitee repository](https://gitee.com/aisbench/benchmark) is also an acquisition channel. When the network is entirely unreachable, download the source code and dependencies on a connected machine and then transfer them in. The Python configuration below follows the [verified upstream streaming template](https://github.com/AISBench/benchmark/blob/5205238fbaaff7dfb1894c5f7745cc1eae00529b/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py). Class names and import paths in older versions may differ, so keep them consistent with the template bundled in your selected AISBench version.

```bash
export AIS_BENCH_ROOT="${AIS_BENCH_ROOT:-${HOME}/benchmark}"
if [ ! -d "${AIS_BENCH_ROOT}/ais_bench" ]; then
    git clone https://github.com/aisbench/benchmark.git "$AIS_BENCH_ROOT"
fi
cd "$AIS_BENCH_ROOT"
pip install -e .
pip install "pyarrow<16"
pip install math_verify latex2sympy2_extended
pip check
# On aarch64 Ascend platforms, the AISBench dependency chain installs CUDA-specific wheels (nvidia-cusparselt-cu13). pip check returns a non-zero exit code and outputs "not supported on this platform". This is an expected warning and can be ignored. If you need a zero exit code, you can write pip check || true.
ais_bench --help
```

## 2. Prepare the evaluation dataset

```bash
cd "$AIS_BENCH_ROOT"
mkdir -p ais_bench/datasets
wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/math.zip -O ais_bench/datasets/math.zip
unzip -o ais_bench/datasets/math.zip -d ais_bench/datasets
test -f ais_bench/datasets/math/test_prm800k_500.jsonl
```

The last command verifies the files required for the dataset configuration. If a download times out, you can retry. Alternatively, download the same compressed package on a machine with internet access and transfer it to `$AIS_BENCH_ROOT/ais_bench/datasets`. After extraction, the file `ais_bench/datasets/math/test_prm800k_500.jsonl` must exist. You can also modify the dataset configuration to use an absolute path. The dataset configuration name (for example, `math500_gen_0_shot_cot_chat_prompt`) is not the compressed package file name.

## 3. Export or convert weights

Currently, verl uses **Megatron-Bridge** (the `megatron.bridge` module; on NPU, combined with MindSpeed-Bridge), not the old optional `mbridge` package. When using the Megatron backend, install the corresponding dependencies according to the Ascend installation guide, set `actor_rollout_ref.actor.megatron.use_mbridge=True`, and include `hf_model` in `actor_rollout_ref.actor.checkpoint.save_contents` to export HF weights. The Megatron export directory is `actor/model/huggingface/`. Existing HF exports can be used directly for inference.

If you are using FSDP sharded weights, first merge the **actor** checkpoint directory:

```bash
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /path/to/global_step_N/actor \
    --target_dir /path/to/Qwen3-30B
```

For Megatron sharded checkpoints, refer to the [checkpoint to HF chapter](../../../../advance/checkpoint.rst#convert-fsdp-and-megatron-checkpoints-to-huggingface-format-model). The migration script referenced in that document exists in the current source code. Only the old directory layout requires migration. Run the merge tool in a matching verl/Transformers environment. Import errors such as a missing `AutoModelForVision2Seq` indicate a dependency version mismatch.

## 4. vLLM evaluation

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

Adjust the tensor parallelism based on the number of visible logical NPUs and the model memory requirements. The `--gpu-memory-utilization` parameter retains the upstream name on the NPU, and `mp` supports single-node multi-process execution. The `--trust-remote-code` and `--generation-config vllm` parameters are also valid vLLM parameters.

Modify `$AIS_BENCH_ROOT/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py` and write the following Python configuration. Replace `path` with the actual exported model/tokenizer directory, set `model` to match `--served-model-name`, and point `host_ip`/`host_port` to the inference service:

data-parallel-size: The number of data parallelism replicas. We recommend that DP remains consistent with the infer configuration during training. The default value is 1.

port: You can set this to any available port.

~~~bash
vllm serve /path/to/Qwen3-30B/ \
       --served-model-name auto \
       --gpu-memory-utilization 0.9 \
       --max-num-seqs 24 \
       --max-model-len 22528 \
       --max-num-batched-tokens 22528 \
       --enforce-eager \
       --trust-remote-code \
       --distributed_executor_backend=mp \
       --tensor-parallel-size 8 \
       --data-parallel-size 1 \
       --generation-config vllm \
       --port 8080
~~~

**Modify the AISBench inference configuration to start the vllm_client evaluation**

Edit `benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py` to configure AISBench to call vLLM through the streaming Chat interface. The following are example values. The total number of input and output tokens must be within the server-side `--max-model-len` limit. For parameter descriptions, see the [AISBench model configuration documentation](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/models.html).

~~~python
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr='vllm-api-stream-chat',
        path="",
        model="",
        stream=True,
        request_rate = 0,  # Number of requests sent per second; 0 indicates no rate limit
        retry = 2,  # Maximum number of retries after a connection failure
        host_ip = "localhost",
        host_port = 8080,  # Must match the --port of the vLLM server
        max_out_len = 512,  # Maximum number of tokens generated in a single response
        batch_size=1,  # Maximum number of requests sent simultaneously
        trust_remote_code=False,
        generation_kwargs = dict(
            temperature = 0.5,  # Sampling temperature; 0 indicates greedy decoding
            top_k = 10,  # Samples only from the 10 tokens with the highest probabilities
            top_p = 0.95,  # Selects candidate tokens by probability from high to low until the cumulative probability reaches 0.95
            seed = None,
            repetition_penalty = 1.03,  # When greater than 1, reduces the probability of previously occurring tokens being selected again
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
~~~

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```

## 5. SGLang Evaluation

Before using the SGLang backend on the NPU, you must first export the required environment variables according to the "SGLang Usage Precautions" section in the installation guide (HCCL_HOST_SOCKET_PORT_RANGE=60000-60050, HCCL_NPU_SOCKET_PORT_RANGE=61000-61050, RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1, and set ASCEND_RT_VISIBLE_DEVICES based on the actual devices and the required number of cards).

Start the OpenAI-compatible interface in a standalone server environment where SGLang has been installed according to the [Installation Guide](../../get_start/install_guidance.rst):

```bash
python -m sglang.launch_server \
    --model-path /path/to/Qwen3-30B \
    --served-model-name qwen3-30b \
    --device npu \
    --attention-backend ascend \
    --tp-size 8 \
    --dp-size 1 \
    --port 8005
```

Reuse the streaming AISBench configuration above, and change `host_port` to `8005`. Both backends provide `/v1/chat/completions`, so you do not need to import the legacy SGLang-specific client. Run the following in the AISBench root directory:

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```
