Ascend Quick Start Guide
=========================

**Last updated:** 2026/11/17.

.. contents:: Contents
   :local:
   :depth: 2

Key Updates
-----------

- 2026/06/30: Added support for four common training and inference backend combinations, helping you quickly select an appropriate startup script during the quickstart phase.
- 2026/05/13: Separated the quick start and installation guidance.
- 2025/12/11: Existing verl scenarios now support automatic identification of NPU device types. When you run GPU scripts on Ascend, you generally do not need to explicitly set the ``trainer.device=npu`` parameter. You can still prioritize new features by setting ``trainer.device``, gradually adapting to the automatic identification capability.


Hardware Support
----------------

- Atlas A2 training products
- Atlas A3 training products



Quick Start
---------------------------------

This document provides a minimal GRPO training and verification process for the Ascend NPU environment based on GSM8K and Qwen3-0.6B. It covers four training and inference backend combinations to help you get started quickly.

Verification scope:

- Environment entry: whether the verl entry point is available;
- Data reading: whether the GSM8K dataset is correctly parsed;
- Component initialization: whether the actor, rollout, and reference worker can be initialized;
- Model inference: whether the vLLM-Ascend/SGLang rollout can generate;
- End-to-end pipeline: whether the training process can complete the first step.

Configuration tips:

- Default configuration: All sample scripts use the Qwen3-0.6B model and the GSM8K dataset.
- Hardware adaptation: Set ``NDEVICES_PER_NODE`` to the number of visible logical NPU devices. The script passes this value to the shared ``trainer.n_gpus_per_node`` parameter. Eight dual-die A3 cards correspond to 16 devices, and four cards correspond to 8 devices. Use ``npu-smi info`` and ``ASCEND_RT_VISIBLE_DEVICES`` to verify the actual number. Note: The vLLM combination script uses all visible devices based on this value. The SGLang combination script internally hardcodes ``export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7``. If the number of devices is not 8, modify this line before setting ``NDEVICES_PER_NODE``.

Environment Preparation
~~~~~~~~~~~~~~~~~~~~~~~~

Before running the scripts in this document, ensure that you have completed the verl Ascend environment installation. For environment installation details, refer to the `Ascend Installation Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance.html>`_.

Weight Preparation
~~~~~~~~~~~~~~~~~~

1. Download the Qwen3-0.6B model weights from Hugging Face on your own.

2. The default path for reading weights in the script is ``~/models/Qwen/Qwen3-0.6B``. We recommend placing the weights in this path. If the path is different, use the ``MODEL_PATH`` environment variable to point to the local path. You do not need to modify the script.

The default paths are only examples, and the image does not include model weights. Download the weights to the default directory, or directly overwrite the model path and the number of logical devices without modifying the script (replace the model directory with the actual local path):

.. code-block:: bash

   MODEL_PATH=/path/to/Qwen3-0.6B NDEVICES_PER_NODE=8 \
     bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

Execute this in the root directory of the source repository that matches this document. If an old container lacks ``tests/special_npu/quick_start/``,
clone or mount a matching checkout. Verify the version using ``git rev-parse --short HEAD``,
and run ``git submodule update --init --recursive`` to initialize the recipe submodule.

Data preparation
~~~~~~~~~~~~~~~~

1. Download the original GSM8K dataset from Hugging Face on your own.

2. Run the following command (adjust the command based on the actual dataset path).

   .. code-block:: bash

      python3 examples/data_preprocess/gsm8k.py --local_dataset_path /download/path/hf_data/gsm8k/

   The following files are generated:

      .. code-block:: text

         ~/data/gsm8k/train.parquet
         ~/data/gsm8k/test.parquet

Running method
~~~~~~~~~~~~~~~

1. Enter the project directory: ``cd /your/path/verl``.

2. Enable the CANN environment: Run the following command. (If you customized the CANN path, adjust the command based on the actual path.)

   .. code-block:: bash

      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      source /usr/local/Ascend/nnal/atb/set_env.sh

3. Run the script: Currently, four common training and inference backend combinations are provided. For selecting the corresponding script, refer to the following table:

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 60

   * - Combination
     - Training backend
     - Rollout backend
     - Running method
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

For specific parameter descriptions in the script, see `Training Configuration Parameters and Metrics <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/dev_guide/model_dev/parameter_and_metrics.html>`_.

For details on multi-node task startup, refer to `Multi-Machine Task Startup Practice Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/model_support/examples/multi-machine_task_startup_practice.html>`_.

More training examples
---------------------------------

For details about supported models, algorithms, training and inference backend combinations, and startup scripts, refer to
`NPU Model and Algorithm Support <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/model_support/model_and_algorithm_support.html>`_.

After completing the preceding quick verification, to explore more model and algorithm training samples in Ascend scenarios, visit the
`verl-ascend-recipe repository <https://github.com/verl-project/verl-ascend-recipe>`_.

Select the corresponding sample based on the target model and algorithm, and follow the version requirements, environment configuration, and running steps in the sample documentation.

Appendix
-------------------------------------------

SGLang backend enabling guide
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

verl currently parses common inference parameters. For details, see the ``ServerArgs`` initialization parameters in `async_sglang_server.py <https://github.com/verl-project/verl/blob/main/verl/workers/rollout/sglang/async_sglang_server.py>`_.

You can pass all other `SGLang parameters <https://github.com/sgl-project/sglang/blob/v0.5.10/docs/advanced_features/server_arguments.md>`_ using ``engine_kwargs``.


Converting the vLLM backend script to SGLang
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you need to manually convert the vLLM backend inference script to SGLang, add or modify the following parameters.

.. code-block:: text

   # Required
   actor_rollout_ref.rollout.name=sglang \
   +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend="ascend" \

   # Optional
   # Enable inference EP. For detailed usage, refer to:
   # https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.deepep_mode="auto" \
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.moe_a2a_backend="deepep" \

   # Must be set to True for MoE models with multiple DP (default is False)
   +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_dp_attention=True \
