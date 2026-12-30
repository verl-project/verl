Ascend Quick Start Guide
=========================

**Last updated:** 2026/12/16.

.. contents:: Contents
   :local:
   :depth: 2

Key Updates
-----------

- 2026/12/16: The FSDP2 quick-start scripts and the PPO smoke-test script now run on small nodes (e.g. a single A2 or A3 card) out of the box via ``NDEVICES_PER_NODE``; added the "Running on a Single Card or a Small Node" section.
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
- Hardware adaptation: Set ``NDEVICES_PER_NODE`` to the number of visible logical NPU devices. The script passes this value to the shared ``trainer.n_gpus_per_node`` parameter. Eight dual-die A3 cards correspond to 16 devices, and four cards correspond to 8 devices. Use ``npu-smi info`` and ``ASCEND_RT_VISIBLE_DEVICES`` to verify the actual number. Note: The vLLM combination scripts use all visible devices, and the FSDP2 + SGLang script derives its device list from this value (the script exports ``ASCEND_RT_VISIBLE_DEVICES`` for devices ``0`` through ``N-1`` itself, so a list set beforehand is not kept; to run on other devices, edit that line); to run on a single card or a small node, see "Running on a Single Card or a Small Node" below. The Megatron + SGLang script still hardcodes ``export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7``: if the number of devices is not 8, modify this line before setting ``NDEVICES_PER_NODE``.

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

Running on a Single Card or a Small Node
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The FSDP2 quick-start scripts and the PPO smoke test assume an 8-device (die)
node by default. They also work on smaller nodes, such as a single Atlas A2
(910B) card or a single dual-die Atlas A3 (910C) card, by overriding
``NDEVICES_PER_NODE``. For the two FSDP2 quick-start scripts that is the only
override needed. The PPO smoke test additionally takes ``ROLLOUT_GPU_MEM_UTIL``
(its default of 0.8 does not fit on a single A2 card) and expects its weights
in the ModelScope cache unless ``MODEL_PATH`` is set, see the example below.
(The Megatron combos need at least 4 devices.) The FSDP2 quick-start scripts
derive compatible defaults automatically:

- ``ROLLOUT_TP`` falls back to the largest tensor-parallel size that divides
  the device count (e.g. 1 on a 1- or 3-device node, 2 on 6 devices);
- ``train_batch_size`` defaults to 16 floored down to a multiple of the
  total data-parallel size across nodes (e.g. 12 on 6 devices), or to the
  total device count when there are more than 16 devices;
- ``ppo_mini_batch_size`` defaults to the total device count.

The PPO smoke test keeps rollout TP at 1, drops ``SP_SIZE`` to 1 when it does
not divide the device count, derives ``train_batch_size`` the same way from its
data-parallel size, and uses a single mini-batch per step
(``ppo_mini_batch_size = train_batch_size``).

.. code-block:: bash

   # Single A2 card (1 die), smoke run of the FSDP2 + vLLM-Ascend combo
   NDEVICES_PER_NODE=1 SAVE_FREQ=-1 TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

   # Single dual-die A3 card (2 dies)
   NDEVICES_PER_NODE=2 SAVE_FREQ=-1 TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

   # PPO smoke test on a single card. The critic adds a second model, so
   # ulysses_sequence_parallel_size drops to 1 automatically; on a single A2
   # card the default rollout memory utilization (0.8) OOMs once cudagraph
   # capture starts, so lower it with ROLLOUT_GPU_MEM_UTIL (0.5 is verified).
   # On a 61 GB A3 die the default 0.8 also runs, but generation then takes
   # nearly the whole die.
   # The PPO script reads weights from the ModelScope cache by default, so
   # point MODEL_PATH at the weights downloaded above.
   NDEVICES_PER_NODE=1 ROLLOUT_GPU_MEM_UTIL=0.5 \
       MODEL_PATH=$HOME/models/Qwen/Qwen3-0.6B \
       TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/run_qwen3_06b_ppo.sh

Notes:

- The FSDP2 + SGLang script accepts the same ``NDEVICES_PER_NODE`` /
  ``ROLLOUT_TP`` / ``TRAIN_BATCH_SIZE`` overrides (its rollout sample count
  ``n`` is fixed at 2).
- The Megatron combos hardcode ``TP=2, PP=2`` and therefore need at least 4
  devices.
- On a single card, one training step with the default batch (16 prompts x n
  samples) takes noticeably longer. For a quick validation, pass
  ``TOTAL_TRAINING_STEPS=1``, optionally reduce the batch
  (``TRAIN_BATCH_SIZE=8``, plus ``ROLLOUT_N=4`` in the vLLM script), and skip
  the validation after the last step with ``TEST_FREQ=-1`` (the quick-start
  validation runs the full GSM8K test split). The validation before the first
  step is switched on by ``trainer.val_before_train`` (default) and still runs.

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
