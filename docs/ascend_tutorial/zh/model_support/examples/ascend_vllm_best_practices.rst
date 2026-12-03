昇腾 vLLM 最佳实践
===================================

Last updated: 11/19/2026.

.. _Qwen3-30B: https://github.com/verl-project/verl/blob/main/examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh
.. _doclink: https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/zh/model_support/examples/ascend_vllm_best_practices.rst


引言
----------------------------------

vLLM 是当前主流的高性能开源推理引擎, 昇腾已经全面原生支持该推理引擎在verl中使用,
仅需简单的构建流程，开发者即可完成环境构建，本文将提供两个经典用例来帮助开发者了解以下内容：

1. 环境构建
2. 模型训练与评估 
3. 性能采集

用例模型脚本以及其需要的硬件条件如下：

- 请使用与本文档匹配的源码；下方历史评测结果对应原实验环境。

+----------------------+----------------------+----------+----------------------------+
| 模型                 | NPU型号              | 节点数量 | 训推后端                   |
+======================+======================+==========+============================+
| `Qwen3-30B`_         | Atlas A3训练系列产品 | 1        | vLLM + Megatron            |
+----------------------+----------------------+----------+----------------------------+


环境构建
-----------------------------------
我们在 `昇腾安装指南 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance.html>`_ 中提供了两种构建环境的方法, 1.从镜像文件DockerFile进行构建 2.从自定义Conda环境进行构建

按安装指南安装 vLLM-Ascend 后端，并确认所选引擎在服务端和训练环境中可导入。SGLang 与 vLLM-Ascend 需分别安装。转换、训练和启动推理服务前先加载 CANN：

.. code-block:: bash

    # 在与本文档匹配的 verl 仓库根目录执行。
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    python -c "import torch, torch_npu; assert torch.npu.is_available()"
    git rev-parse --short HEAD

模型训练与评估
-----------------------------------
1.模型数据准备
^^^^^^^^^^^^^^
`Qwen3-30B`_
^^^^^^^^^^^^
**下载模型权重**

--local-dir: 模型保存路径

.. code-block:: bash

  export HF_ENDPOINT=https://hf-mirror.com
  hf download Qwen/Qwen3-30B-A3B-Base --local-dir /path/to/local_dir

**下载数据集**

.. code-block:: bash

  git clone https://www.modelscope.cn/datasets/modelscope/gsm8k.git
  # 该仓库默认分支不含 parquet 文件；用 hf download openai/gsm8k --repo-type dataset --local-dir $RAY_DATA_HOME/dataset/gsm8k_hf 获取 main/train-00000-of-00001.parquet 与 main/test-00000-of-00001.parquet，
  # 再复制/改名为 $RAY_DATA_HOME/dataset/gsm8k/train.parquet 与 test.parquet（datasets>=3 已不支持脚本式加载）

.. note::
   ``openai/gsm8k`` 的 parquet 列名为 ``question``/``answer``，而训练脚本默认 ``data.prompt_key=prompt``，verl 的 RLHFDataset 也会按 ``prompt`` 列取提示。将上述 parquet 用作 ``TRAIN_FILE``/``TEST_FILE`` 时，需同时把训练脚本中的 ``data.prompt_key=prompt`` 改为 ``data.prompt_key=question``（或先把 ``question``/``answer`` 列改名为 ``prompt``/``answer``），否则会因缺少 ``prompt`` 列抛出 KeyError。

.. note::
   ``openai/gsm8k`` 的 parquet 列名为 ``question``/``answer``，而训练脚本默认 ``data.prompt_key=prompt``，verl 的 RLHFDataset 也会按 ``prompt`` 列取提示。将上述 parquet 用作 ``TRAIN_FILE``/``TEST_FILE`` 时，需同时把训练脚本中的 ``data.prompt_key=prompt`` 改为 ``data.prompt_key=question``（或先把 ``question``/``answer`` 列改名为 ``prompt``/``answer``），否则会因缺少 ``prompt`` 列抛出 KeyError。

**HuggingFace To Megatron权重转换(可选)**

.. code-block:: bash

  python scripts/converter_hf_to_mcore.py \
      --hf_model_path Qwen/Qwen3-30B-A3B-Base \
      --output_path Qwen/Qwen3-30B-A3B-Base-mcore \
      --use_cpu_initialization    # Only work for MoE models

*注:verl已弃用mbridge，改用Megatron-Bridge（megatron.bridge，NPU结合MindSpeed-Bridge）进行灵活的hf和mcore之间的权重转换,可以修改以下相关参数直接加载hf权重*

.. code-block:: text

    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
    actor_rollout_ref.actor.megatron.use_mbridge=True

2.训练
^^^^^^^^^^^

以下模型与数据路径是需要在训练脚本中修改的示例。``TRAIN_FILE``、``TEST_FILE`` 必须指向真实 parquet 文件；下载数据仓库并不会自动将文件移动到 ``$RAY_DATA_HOME/dataset``，启动前需核对路径。

根据开发者实际路径配置情况修改模型训练脚本中的以下参数

.. code-block:: text

    # Model Weights Paths
    MODEL_PATH=Qwen/Qwen3-30B-A3B-Base
    MCORE_MODEL_PATH=Qwen/Qwen3-30B-A3B-Base-mcore
    RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
    CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name}/${exp_name}"}

    # File System Paths
    TRAIN_FILE=$RAY_DATA_HOME/dataset/gsm8k/train.parquet
    TEST_FILE=$RAY_DATA_HOME/dataset/gsm8k/test.parquet

    #保存频率，-1默认不保存，如需评测请修改此参数
    trainer.save_freq=-1

对于单机任务 `Qwen3-30B`_ , 可以直接bash执行verl仓上示例脚本，如:

.. code-block:: bash 

  bash examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh \
    actor_rollout_ref.rollout.name=vllm

多机训练按 `多机任务拉起指南 <multi-machine_task_startup_practice.rst>`_ 在各节点配置实际 head IP、本机网卡、节点数和可见逻辑 NPU 数，将该指南中的启动示例保存为 ``ray_start.sh``，再从仓库根目录执行：

.. code-block:: bash

   export DEFAULT_SH=examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh
   bash ray_start.sh actor_rollout_ref.rollout.name=vllm

3.模型评估
^^^^^^^^^^^

不同模型步骤一致,仅以Qwen3-30b为例列举

我们通过 AISBenchmark 评估模型,该工具支持vLLM/sglang多种推理后端的评估

**安装**

在执行客户端的环境中安装 AISBench，并在其根目录执行命令；复用本地仓库时设置 ``AIS_BENCH_ROOT``。Gitee/离线获取方式、依赖及 API 版本说明参见 `评测指南 <../../dev_guide/model_dev/evaluation.md>`_。

.. code-block:: bash

   export AIS_BENCH_ROOT="${AIS_BENCH_ROOT:-${HOME}/benchmark}"
   if [ ! -d "${AIS_BENCH_ROOT}/ais_bench" ]; then
       git clone https://github.com/aisbench/benchmark.git "$AIS_BENCH_ROOT"
   fi
   cd "$AIS_BENCH_ROOT"
   pip install -e .
   pip install math_verify latex2sympy2_extended
   pip check
   ais_bench --help

**下载评估数据集**

.. code-block:: bash

   cd "$AIS_BENCH_ROOT"
   mkdir -p ais_bench/datasets
   wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime.zip -O ais_bench/datasets/aime.zip
   unzip -o ais_bench/datasets/aime.zip -d ais_bench/datasets/aime
   test -f ais_bench/datasets/aime/aime.jsonl

如下载超时，可在联网机器下载相同压缩包，传至 ``$AIS_BENCH_ROOT/ais_bench/datasets`` 解压，确保最后的文件检查通过。

**配置流式客户端**

编辑 ``$AIS_BENCH_ROOT/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py``，将模型/tokenizer 路径替换为实际本地目录，模型服务名、地址和端口与服务端一致：

.. code-block:: python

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
           host_port=6380,
           max_out_len=20480,
           batch_size=1,
           trust_remote_code=False,
           generation_kwargs=dict(temperature=0, seed=1234),
           pred_postprocessor=dict(type=extract_non_reasoning_content),
       )
   ]

**启动vllm_server服务**

通过以下命令拉起NPU服务端，需要修改的参数：model和tensor-parallel-size。

/path/to/Qwen3-30B/：保存训练后权重的huggingface模型地址；
tensor-parallel-size：张量并行副本数，TP建议和训练时infer的配置保持一致；
data-parallel-size：数据并行副本数，DP建议和训练时infer的配置保持一致，默认为1；
port：可任意设置空闲端口；

.. code-block:: bash

  cd /path/to/vllm
  vllm serve /path/to/Qwen3-30B/ \
      --served-model-name qwen3-30b \
      --gpu-memory-utilization 0.9 \
      --max-num-seqs 24 \
      --max-model-len 22528 \
      --max-num-batched-tokens 22528 \
      --enforce-eager \
      --trust-remote-code \
      --distributed-executor-backend mp \
      --tensor-parallel-size 4 \
      --data-parallel-size 1 \
      --generation-config vllm \
      --port 6380


**启动vllm_client评测**

.. code-block:: bash

  cd "$AIS_BENCH_ROOT"
  ais_bench --models vllm_api_stream_chat --datasets aime2024_gen_0_shot_chat_prompt


**评测结果**

经过训练,模型在aime2024上的评分显著上升

+------+----------+---------+----------+------+-----------------------+
| iter | dataset  | version | metric   | mode | vllm-api-stream-chat  |
+======+==========+=========+==========+======+=======================+
|   0  | aime2024 | a4b6f0  | accuracy | gen  | 85.4                  |
+------+----------+---------+----------+------+-----------------------+
|  150 | aime2024 | a4b6f0  | accuracy | gen  | 91.2                  |
+------+----------+---------+----------+------+-----------------------+

性能采集
-----------------------------------
关于NPU profiling的详细文档请参考 `Profiling采集指导 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.html>`_

采集完成后，开发者可以使用 `MindStudio Insight <https://www.hiascend.com/document/detail/zh/mindstudio/830/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0002.html>`_ 进行数据解析

注: verl框架侧进行采集全量 Profiling 产生海量且重复的算子记录，可以根据文档修改代码仅采集关键阶段
