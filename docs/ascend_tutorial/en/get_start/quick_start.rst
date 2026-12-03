Ascend Quick Start Guide
==========================

**Last updated:** 2026/11/17.

.. contents:: Table of Contents
   :local:
   :depth: 2

Key Updates
-----------

- 2026/06/30: Added coverage for four common training and inference backend combinations, making it easier for users to quickly select the appropriate launch script during the quickstart phase.
- 2026/05/13: Separated the quick start and install guidance documents.
- 2025/12/11: verl existing scenarios now support automatic NPU device type detection. GPU scripts running on Ascend no longer need to explicitly set the ``trainer.device=npu`` parameter in principle. New features can still prioritize a specific device by setting ``trainer.device``, with gradual adaptation to automatic detection.


Hardware Support
-----------------

- Atlas A2 training products
- Atlas A3 training products



Quick Start
---------------------------------

This document targets the Ascend NPU environment and provides a minimal GRPO training validation flow based on GSM8K and Qwen3-0.6B, covering four training and inference backend combinations to help users get started quickly.

Validation scope:

- Environment entry: Whether the verl entry point is available;
- Data reading: Whether the GSM8K dataset is parsed correctly;
- Component initialization: Whether the actor, rollout, and reference workers can be initialized;
- Model inference: Whether the vLLM-Ascend/SGLang rollout can generate outputs;
- End-to-end pipeline: Whether the training flow can complete the first step.

Configuration tips:

- Default configuration: The example scripts all use the Qwen3-0.6B model and the GSM8K dataset.
- Hardware adaptation: Set ``NDEVICES_PER_NODE`` to the number of logical NPU devices the script actually exposes: the two SGLang scripts force ``ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`` (8 devices) and therefore require ``NDEVICES_PER_NODE=8``, while the two vLLM scripts follow the visible device count and pass it to the shared ``trainer.n_gpus_per_node`` option. Check your actual device count with ``npu-smi info`` and ``ASCEND_RT_VISIBLE_DEVICES``.

Environment Preparation
~~~~~~~~~~~~~~~~~~~~~~~~

Before running the scripts in this document, ensure that the verl Ascend environment has been installed. For installation details, see the `Ascend Installation Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance.html>`_.

Weight Preparation
~~~~~~~~~~~~~~~~~~~~

1. Download the Qwen3-0.6B model weights from Hugging Face yourself.

2. The default weight path in the scripts is ``~/models/Qwen/Qwen3-0.6B``. It is recommended to place the weights at this path. If the path differs, modify MODEL_PATH in the script to point to your local path.

The default path is an example, not a model supplied by the image. Download the
weights there, or override the path and logical device count without editing the
script (replace the model path with your actual local directory):

.. code-block:: bash

   MODEL_PATH=/path/to/Qwen3-0.6B NDEVICES_PER_NODE=8 \
     bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

Use the repository root from a checkout matching this documentation. If an old
container lacks ``tests/special_npu/quick_start/``, clone or mount the matching
checkout rather than replacing these scripts with older examples. Check
``git rev-parse --short HEAD`` and initialize its recipe submodule with
``git submodule update --init --recursive``.

Data Preparation
~~~~~~~~~~~~~~~~~

1. Download the original GSM8K dataset from Hugging Face yourself.

2. Run the following command (adjust the command according to your actual dataset path):

   .. code-block:: bash

      python3 examples/data_preprocess/gsm8k.py --local_dataset_path /download/path/hf_data/gsm8k/main/

   ``--local_dataset_path`` must point to a directory that the script's ``datasets.load_dataset(path, "main")`` call can resolve (the script always passes the config name ``main``); passing the snapshot's ``main/`` subdirectory fails with ``BuilderConfig 'main' not found`` because that directory only provides the default config, so either load the dataset without a config name or point at a dataset directory that defines a ``main`` config before running the command.

   The following files are generated:

      .. code-block:: bash

         ~/data/gsm8k/train.parquet
         ~/data/gsm8k/test.parquet

How to Run
~~~~~~~~~~~

1. Enter the project directory: ``cd /your/path/verl``.

2. Enable the CANN environment: Run the following commands. (If you customized the CANN path, adjust the commands according to your actual path.)

   .. code-block:: bash

      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      source /usr/local/Ascend/nnal/atb/set_env.sh

3. Run the script: Four common training and inference backend combinations are currently provided. refer to the table below to select the corresponding script:

   .. note::
      The SGLang + FSDP2 and SGLang + Megatron combinations require a separate environment prepared along the SGLang route of the Ascend Installation Guide (Python 3.11, torch 2.8.0, torch_npu 2.8.0.post2, SGLang v0.5.10, triton-ascend 3.5.0, transformers 5.10.4, CANN 8.5.0/HDK 25.5.0). Do not reuse the vLLM-route environment; otherwise the rollout worker fails with ``ModuleNotFoundError: No module named 'sglang'``.

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 60

   * - Combination
     - Training Backend
     - Rollout Backend
     - How to Run
   * - vLLM + FSDP2
     - FSDP2
     - vLLM-Ascend
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh
   * - vLLM + Megatron
     - Megatron
     - vLLM-Ascend
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_megatron_vllm_ascend.sh
   * - SGLang + FSDP2
     - FSDP2
     - SGLang
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_sglang_ascend.sh
   * - SGLang + Megatron
     - Megatron
     - SGLang
     - bash tests/special_npu/quick_start/run_qwen3_0_6b_megatron_sglang_ascend.sh

For detailed parameter descriptions within the scripts, see `Training Configuration Parameters and Metrics <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html>`_.

For multi-node task launch, see the `Multi-Machine Task Startup Practice Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/model_support/examples/multi-machine_task_startup_practice.html>`_.

More Training Examples
---------------------------------

For supported models, algorithms, training and rollout backends, and launch scripts, see
`NPU Model and Algorithm Support <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/model_support/model_and_algorithm_support.html>`_.

After completing the quick validation above, visit the
`verl-ascend-recipe repository <https://github.com/verl-project/verl-ascend-recipe>`_
for more model and algorithm training examples on Ascend.

Choose an example for your target model and algorithm, and follow its documentation
for version requirements, environment setup, and execution steps.

Appendix
-------------------------------------------

SGLang Backend Enablement Guide
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

verl currently parses common inference parameters. For details, see the ``ServerArgs`` initialization parameters in `async_sglang_server.py <https://github.com/verl-project/verl/blob/main/verl/workers/rollout/sglang_rollout/async_sglang_server.py>`_.

Other `SGLang parameters <https://github.com/sgl-project/sglang/blob/v0.5.10/docs/advanced_features/server_arguments.md>`_ can be passed through ``engine_kwargs``.


Converting vLLM Backend Scripts to SGLang
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you need to convert a vLLM backend inference script to SGLang yourself, you need to add or modify the following parameters.

.. code-block:: text

   # Required
   actor_rollout_ref.rollout.name=sglang \
   +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend="ascend" \

   # Optional
   # Enable inference EP; for detailed usage, see:
   # https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.deepep_mode="auto" \
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.moe_a2a_backend="deepep" \

   # Must be set to True for multi-DP with MoE models (default is False)
   +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_dp_attention=True \
