# 模型评测

Last updated: 11/17/2026.

以下以 Qwen3-30B 为例，将 `/path/to/Qwen3-30B` 替换为训练后导出的 HF 模型目录。先按[昇腾安装指南](../../get_start/install_guidance.rst)安装所选的 vLLM-Ascend 或 SGLang 后端，在服务端环境挂载驱动/CANN 库并 source 已安装 CANN 的 `set_env.sh`。启动服务前验证 `python -c "import torch, torch_npu; assert torch.npu.is_available()"`。AISBench 客户端可使用独立环境。

## 1. 安装 AISBench

在实际执行评测客户端的 shell/容器中安装 AISBench，也可在能访问推理服务的独立主机安装。AISBench 要求 Python 3.10 及以上，但其依赖 pandas<2.0.0 无 Python 3.12 轮子，3.12 下 pip install -e . 会失败，因此请先准备 3.10/3.11 解释器环境，勿直接使用系统自带的 Python 3.9。复用本地仓库时设置 `AIS_BENCH_ROOT`。[官方 Gitee 仓库](https://gitee.com/aisbench/benchmark)也是获取渠道。网络均不可达时，在联网机器下载源码及依赖后传入。下方 Python 配置遵循[已核对的上游流式模板](https://github.com/AISBench/benchmark/blob/5205238fbaaff7dfb1894c5f7745cc1eae00529b/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py)，旧版的类名和导入路径可能不同，需与所选 AISBench 版本自带模板保持一致。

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
# aarch64 昇腾平台上 AISBench 依赖链会装入 CUDA 专用轮子（nvidia-cusparselt-cu13），pip check 会返回非零并输出 "not supported on this platform"，属预期告警、可忽略；如需零退出可写成 pip check || true。
ais_bench --help
```

## 2. 准备评测数据集

```bash
cd "$AIS_BENCH_ROOT"
mkdir -p ais_bench/datasets
wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/math.zip -O ais_bench/datasets/math.zip
unzip -o ais_bench/datasets/math.zip -d ais_bench/datasets
test -f ais_bench/datasets/math/test_prm800k_500.jsonl
```

最后一条命令验证数据集配置所需的文件。下载超时时可重试，或在联网机器下载同一压缩包并传至 `$AIS_BENCH_ROOT/ais_bench/datasets`，解压后需存在 `ais_bench/datasets/math/test_prm800k_500.jsonl`，也可修改数据集配置为绝对路径。数据集配置名（如 `math500_gen_0_shot_cot_chat_prompt`）不是压缩包文件名。

## 3. 导出或转换权重

当前 verl 使用 **Megatron-Bridge**（`megatron.bridge` 模块，NPU 结合 MindSpeed-Bridge），不是旧的可选 `mbridge` 包。使用 Megatron 后端时，按昇腾安装指南安装对应依赖，设置 `actor_rollout_ref.actor.megatron.use_mbridge=True`，并在 `actor_rollout_ref.actor.checkpoint.save_contents` 中包含 `hf_model` 以导出 HF 权重，Megatron 导出目录为 `actor/model/huggingface/`。已有 HF 导出可直接用于推理。

若为 FSDP 分片权重，先合并 **actor** checkpoint 目录：

```bash
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /path/to/global_step_N/actor \
    --target_dir /path/to/Qwen3-30B
```

Megatron 分片 checkpoint 参见 [checkpoint 转 HF 章节](../../../../advance/checkpoint.rst#convert-fsdp-and-megatron-checkpoints-to-huggingface-format-model)。该文档引用的迁移脚本在当前源码中存在，仅旧目录布局需要迁移。合并工具需在匹配的 verl/Transformers 环境执行，缺少 `AutoModelForVision2Seq` 等导入错误表明依赖版本不匹配。

## 4. vLLM 评测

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

根据可见逻辑 NPU 数和模型内存需求调整张量并行度。`--gpu-memory-utilization` 在 NPU 上沿用上游名称，`mp` 支持单机多进程执行，`--trust-remote-code` 和 `--generation-config vllm` 也是有效的 vLLM 参数。

修改 `$AIS_BENCH_ROOT/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`，写入以下 Python 配置。`path` 替换为实际导出的模型/tokenizer 目录，`model` 与 `--served-model-name` 一致，`host_ip`/`host_port` 指向推理服务：

data-parallel-size：数据并行副本数，DP建议和训练时infer的配置保持一致，默认为1；

port：可任意设置空闲端口；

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

**修改AISBench推理配置启动vllm_client评测**

编辑 `benchmark/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`，配置 AISBench 通过流式 Chat 接口调用 vLLM。以下为示例取值，输入和输出的 token 总数须在服务端 `--max-model-len` 限制内。参数说明见 [AISBench 模型配置文档](https://ais-bench-benchmark.readthedocs.io/zh-cn/latest/base_tutorials/all_params/models.html)。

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
        request_rate = 0,  # 每秒发送的请求数，0 表示不限速
        retry = 2,  # 连接失败后的最大重试次数
        host_ip = "localhost",
        host_port = 8080,  # 与 vLLM 服务端的 --port 一致
        max_out_len = 512,  # 单次响应最多生成的 token 数
        batch_size=1,  # 最多同时发送的请求数
        trust_remote_code=False,
        generation_kwargs = dict(
            temperature = 0.5,  # 采样温度，0 表示贪心解码
            top_k = 10,  # 仅从概率最高的 10 个 token 中采样
            top_p = 0.95,  # 按概率从高到低选取候选 token，直到累计概率达到 0.95
            seed = None,
            repetition_penalty = 1.03,  # 大于 1 时降低已出现 token 再次被选中的概率
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content)
    )
]
~~~

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```

## 5. SGLang 评测

NPU 上使用 SGLang 后端前，须先按安装指南“SGLang 使用注意事项”导出必需环境变量（HCCL_HOST_SOCKET_PORT_RANGE=60000-60050、HCCL_NPU_SOCKET_PORT_RANGE=61000-61050、RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1，并按实际设备与所需卡数设置 ASCEND_RT_VISIBLE_DEVICES）。

在按[安装指南](../../get_start/install_guidance.rst)安装好 SGLang 的独立服务端环境中启动 OpenAI 兼容接口：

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

复用上面的流式 AISBench 配置，将 `host_port` 改为 `8005`。两种后端均提供 `/v1/chat/completions`，无需导入旧版 SGLang 专用客户端。在 AISBench 根目录执行：

```bash
cd "$AIS_BENCH_ROOT"
ais_bench --models vllm_api_stream_chat --datasets math500_gen_0_shot_cot_chat_prompt
```
