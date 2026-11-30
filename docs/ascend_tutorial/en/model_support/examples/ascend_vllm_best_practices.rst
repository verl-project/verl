Ascend vLLM Best Practices
===================================

Last updated: 11/19/2026.

.. _Qwen3-30B: https://github.com/verl-project/verl/blob/main/examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh
.. _doclink: https://github.com/verl-project/verl/blob/main/docs/ascend_tutorial/en/model_support/examples/ascend_vllm_best_practices.rst

Introduction
----------------------------------

vLLM is currently a mainstream high-performance open-source inference engine. Ascend has fully and natively supported this inference engine for use in verl.
With only a simple build process, developers can complete the environment setup. This document will provide two classic examples to help developers understand the following:

1. Environment Setup
2. Model Training and Evaluation 
3. Performance Collection

The example model script and its required hardware conditions are as follows:

- Use the source checkout matching this document. Historical evaluation results below were collected with the original experiment environment.

+----------------------+----------------------------+--------+------------------------------+
| Model                | NPU Model                  | Nodes  | Training/Inference Backend   |
+======================+============================+========+==============================+
| `Qwen3-30B`_         | Atlas A3 training products | 1      | vLLM + Megatron              |
+----------------------+----------------------------+--------+------------------------------+


Environment Setup
-----------------------------------
We provide two methods for building the environment in the `Ascend Installation Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance.html>`_: 1. Build from a DockerFile image file 2. Build from a custom Conda environment.

Follow the installation guide for the vllm backend. SGLang and vLLM-Ascend are separate installations; verify that the selected engine is importable in the server/training environment. Source CANN before conversion, training, or serving:

.. code-block:: bash

    # Run from the matching verl repository root.
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    python -c "import torch, torch_npu; assert torch.npu.is_available()"
    git rev-parse --short HEAD

Model Training and Evaluation
-----------------------------------
1. Model Data Preparation
^^^^^^^^^^^^^^^^^^^^^^^^^
`Qwen3-30B`_
^^^^^^^^^^^^^
**Download Model Weights**

--local-dir: The path where the model is saved.

.. code-block:: bash

  export HF_ENDPOINT=https://hf-mirror.com
  hf download Qwen/Qwen3-30B-A3B-Base --local-dir /path/to/local_dir

**Download Dataset**

.. code-block:: bash

  git clone https://www.modelscope.cn/datasets/modelscope/gsm8k.git
  # Note: examples/data_preprocess/gsm8k.py without --local_dataset_path downloads openai/gsm8k from the HF hub; this clone is not used as its input
  # Convert gsm8k to parquet separately (verl examples/data_preprocess/gsm8k.py with --local_save_dir
  # pointing to $RAY_DATA_HOME/dataset/gsm8k, producing train.parquet and test.parquet)

**HuggingFace To Megatron Weight Conversion (Optional)**

.. code-block:: bash

  python scripts/converter_hf_to_mcore.py \
      --hf_model_path Qwen/Qwen3-30B-A3B-Base \
      --output_path Qwen/Qwen3-30B-A3B-Base-mcore \
      --use_cpu_initialization    # Only work for MoE models

*Note: verl currently supports flexible weight conversion between hf and mcore using mbridge. You can modify the following related parameters to load hf weights directly.*

.. code-block:: text

    actor_rollout_ref.actor.megatron.use_dist_checkpointing=False
    actor_rollout_ref.actor.megatron.use_mbridge=True

2. Training
^^^^^^^^^^^

Model and dataset paths below are examples to set in the training script. ``TRAIN_FILE`` and ``TEST_FILE`` must point to actual parquet files; downloading a repository alone does not relocate them to ``$RAY_DATA_HOME/dataset``. Verify the paths before launching.

Modify the following parameters in the model training script according to your actual path configuration.

.. code-block:: text

    # Model Weights Paths
    MODEL_PATH=Qwen/Qwen3-30B-A3B-Base
    MCORE_MODEL_PATH=Qwen/Qwen3-30B-A3B-Base-mcore
    RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
    CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${project_name}/${exp_name}"}

    # File System Paths
    TRAIN_FILE=$RAY_DATA_HOME/dataset/gsm8k/train.parquet
    TEST_FILE=$RAY_DATA_HOME/dataset/gsm8k/test.parquet

    #Save frequency, -1 means no save by default; modify this parameter if evaluation is needed
    trainer.save_freq=-1

For single-node tasks `Qwen3-30B`_, you can directly run the example script from the verl repository with bash, such as:

.. code-block:: bash 

  bash examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh \
    actor_rollout_ref.rollout.name=vllm

For multi-node training, follow the `multi-node startup guide <multi-machine_task_startup_practice.rst>`_. Configure the real head IP, local interface, node count and visible logical NPU count on every node, save the startup example in that guide as ``ray_start.sh``, then run it from the repository root:

.. code-block:: bash

   export DEFAULT_SH=examples/ascend_extras/grpo_trainer/run_qwen3_30b_a3b_megatron.sh
   bash ray_start.sh actor_rollout_ref.rollout.name=vllm

3. Model Evaluation
^^^^^^^^^^^^^^^^^^^

The steps are the same for different models; here we use Qwen3-30b as an example.

We evaluate the model using AISBenchmark, which supports evaluation with both vllm and sglang inference backends.

**Installation**

Install in the environment running the client, then run all AISBench commands from its root. Set ``AIS_BENCH_ROOT`` to reuse an existing checkout. For Gitee/offline alternatives, dependency and API-version notes, see the `evaluation guide <../../dev_guide/model_dev/evaluation.md>`_.

.. code-block:: bash

   export AIS_BENCH_ROOT="${AIS_BENCH_ROOT:-${HOME}/benchmark}"
   if [ ! -d "${AIS_BENCH_ROOT}/ais_bench" ]; then
       git clone https://github.com/aisbench/benchmark.git "$AIS_BENCH_ROOT"
   fi
   cd "$AIS_BENCH_ROOT"
   # Requires Python >= 3.10 (ais-bench-benchmark declares python_requires>=3.10.0)
   pip install -e .
   pip install math_verify latex2sympy2_extended
   pip check
   ais_bench --help

**Download Evaluation Dataset**

.. code-block:: bash

   cd "$AIS_BENCH_ROOT"
   mkdir -p ais_bench/datasets
   wget --tries=3 --timeout=30 -c https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime.zip -O ais_bench/datasets/aime.zip
   unzip -o ais_bench/datasets/aime.zip -d ais_bench/datasets/aime
   test -f ais_bench/datasets/aime/aime.jsonl

If downloading times out, transfer the same archive from a connected machine and unpack it under ``$AIS_BENCH_ROOT/ais_bench/datasets``; the final file check must pass.

**Configure the Streaming Client**

Edit ``$AIS_BENCH_ROOT/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py``. Replace the model/tokenizer path with the actual local directory. The served model name, host and port must match the server:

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

**Start vllm_server Service**

Use the following command to launch the NPU server. Parameters that need to be modified: model and tensor-parallel-size.

/path/to/Qwen3-30B/: The huggingface model address where the trained weights are saved;
tensor-parallel-size: The number of tensor parallel replicas. It is recommended that TP be consistent with the infer configuration during training;
data-parallel-size: The number of data parallel replicas. It is recommended that DP be consistent with the infer configuration during training, default is 1;
port: Any free port can be set;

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


**Start vllm_client Evaluation**

.. code-block:: bash

  cd "$AIS_BENCH_ROOT"
  ais_bench --models vllm_api_stream_chat --datasets aime2024_gen_0_shot_chat_prompt


**Evaluation Results**

After training, the model's score on aime2024 improved significantly.

+------+----------+---------+----------+------+-----------------------+
| iter | dataset  | version | metric   | mode | vllm-api-stream-chat  |
+======+==========+=========+==========+======+=======================+
|   0  | aime2024 | a4b6f0  | accuracy | gen  | 85.4                  |
+------+----------+---------+----------+------+-----------------------+
|  150 | aime2024 | a4b6f0  | accuracy | gen  | 91.2                  |
+------+----------+---------+----------+------+-----------------------+

Performance Collection
-----------------------------------
For detailed documentation on NPU profiling, refer to the `Profiling Collection Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/performance/ascend_profiling.html>`_.

After collection is complete, developers can use `MindStudio Insight <https://www.hiascend.com/document/detail/en/mindstudio/830/GUI_baseddevelopmenttool/MindStudioInsight/Insight_userguide_0002.html?framework=mindspore>`_ for data parsing.

Note: Collecting full Profiling on the verl framework side generates massive and repetitive operator records. You can modify the code according to the documentation to collect only key stages.
