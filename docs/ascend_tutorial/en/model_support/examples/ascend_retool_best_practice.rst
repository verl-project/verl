Ascend ReTool Best Practices
===================================

Last updated: 11/17/2026.

Introduction
----------------------------------

ReTool paper reference ([ReTool](https://arxiv.org/abs/2504.11536))
It integrates the code interpreter tool, deploys the policy through multi-turn real-time code execution, and teaches the model to learn when and how to call the tool based on result feedback.

1. Environment setup
2. Model training

The example model scripts and their hardware requirements are as follows:

.. list-table::
   :header-rows: 1

   * - Model
     - NPU model
     - Number of nodes
     - Training and inference backend
   * - ``Qwen2.5-7B``
     - Atlas 900 A2
     - 1
     - ``vLLM + FSDP``

Building the Environment
-----------------------------------
1. Build from a custom Conda environment

.. list-table::
   :header-rows: 1

   * - software
     - version
   * - Python
     - ``3.11``
   * - CANN
     - ``==9.0.0.B160`` (CANN900B160)
   * - torch
     - ``==2.9.0``
   * - torch_npu
     - ``==2.9.0``
   * - triton_ascend
     - ``==3.2.1``
   * - verl
     - ``main``
   * - vLLM
     - ``v0.18.0``
   * - vllm-ascend
     - ``v0.18.0``
   * - transformers
     - ``5.3.0``

The table above shows the dependency combination for the original experiment, not a package list for arbitrary containers. When running the current checkout, follow the
`Ascend Installation Guide <../../get_start/install_guidance.rst>`_ to set up the environment and verify with matching versions.
torch and torch_npu must be paired; do not mix a newer CUDA torch with an older torch_npu.
vLLM-Ascend must be installed separately. In the actual training container, mount the driver and CANN libraries and load the environment, then check the entry point:

.. code-block:: bash

   # Run this in the root directory of the verl repository that matches this document.
   git submodule update --init --recursive recipe
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import torch, torch_npu, datasets, omegaconf; assert torch.npu.is_available()"
   command -v torchrun

All ``recipe/retool/...`` paths in the following text are relative to the root directory of this repository. ``trainer.n_gpus_per_node`` and ``gpu_memory_utilization`` are upstream parameter names shared by the GPU and NPU. Do not replace them with the undefined ``n_npus_per_node`` or ``npu_memory_utilization``.

Model Training and Evaluation
-----------------------------------
1. Model Data Preparation
^^^^^^^^^^^^^^^
`Qwen2.5-7B`
^^^^^^^^^^^^
**Download model weights**

.. code-block:: bash

  git clone https://huggingface.co/Qwen/Qwen2.5-7B-Instruct

**Download the training dataset**

.. code-block:: bash

  export DATA_ROOT=${DATA_ROOT:-"$PWD"}
  mkdir -p "$DATA_ROOT/dataset/BytedTsinghua-SIA" "$DATA_ROOT/dataset/Maxwell-Jia"
  git clone https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k "$DATA_ROOT/dataset/BytedTsinghua-SIA/DAPO-Math-17k"

**Download the evaluation dataset**

.. code-block:: bash

  git clone https://huggingface.co/datasets/Maxwell-Jia/AIME_2024 "${DATA_ROOT:-$PWD}/dataset/Maxwell-Jia/AIME_2024"

**Pre-training Data Preprocessing**

.. code-block:: bash

  python3 recipe/retool/retool_sft_preprocess.py

*Note: ReTool-SFT is downloaded automatically, and the generated data is saved in the ~/ReTool-SFT/data directory by default.*

**Run the pre-training script**

.. code-block:: bash

  bash recipe/retool/run_qwen2_7b_sft_npu.sh # Adapt the paths in the script

**Merge pre-trained weights to generate a checkpoint**

.. code-block:: bash

  # Set SFT_CKPT_DIR to the actual saved step directory containing the FSDP shards.
  : "${SFT_CKPT_DIR:?Set the existing SFT checkpoint directory}"
  test -d "$SFT_CKPT_DIR"
  export RETOOL_MODEL_PATH="${SFT_CKPT_DIR}/huggingface"
  python3 -m verl.model_merger merge --backend fsdp \
      --local_dir "$SFT_CKPT_DIR" \
      --target_dir "$RETOOL_MODEL_PATH"

2. Code sandbox preparation

For the open-source sandbox code and deployment, refer to:
`SandboxFusion open-source sandbox code <https://github.com/bytedance/SandboxFusion>`_

**Sandbox code download**

.. code-block:: bash

  git clone -b main https://github.com/bytedance/SandboxFusion.git

Deploy SandboxFusion in an independent shell or container to retain the NPU training Python environment. First, prepare conda by following the `conda official installation guide <https://conda.io/projects/conda/en/latest/user-guide/install/index.html>`_;
The upstream Python runtime installation script creates ``sandbox-runtime``, so conda is a prerequisite.
The following commands install Poetry in the sandbox service environment. First, run ``conda --version``, and after installing Poetry, run
``poetry --version`` to verify. Installing from source requires Git, make, and the SandboxFusion
language runtime dependencies listed in ``scripts/Dockerfile.base`` and ``scripts/Dockerfile.server``.
When you only run Python, you do not need to install a JavaScript runtime. Docker is only used for the container deployment route in the upstream README.

The current Makefile target is ``make run`` (uvicorn listens on localhost:8080 by default), and ``run-online`` does not exist.
The service below runs in the foreground. For training, return to the original NPU shell. When network access is restricted, copy the matching version of source code and dependencies from a networked machine,
without cloning again.

**Sandbox installation**

.. code-block:: bash

  cd SandboxFusion
  conda create -n sandbox -y python=3.11
  conda activate sandbox
  pip install poetry
  poetry --version
  poetry install
  mkdir -p docs/build
  cd runtime/python
  # The upstream runtime/python/requirements.txt contains pinned versions only available for x86_64 (for example, PyQt5==5.15.10). On aarch64 Ascend machines,
  # install-python-runtime.sh cannot complete. You need to first build sandbox-runtime in an x86 machine or image and copy it, or trim GUI and unrelated dependencies before running,
  # otherwise /run_code returns SandboxError.
  bash install-python-runtime.sh
  cd ../../
  poetry run make run

The preprocessing script calls ``datasets.load_dataset("JoeYing/ReTool-SFT")``, requiring access to Hugging Face or a prepared data cache.
For offline use, first change the script to read a local dataset. Verify the generated parquet file, and set the actual data path,
model path, and save directory in the SFT script. For ``SFT_CKPT_DIR``, select the actually saved step; do not assume that ``global_step_372`` always exists.

``recipe/retool/sandbox_fusion_tool_config.yaml`` is provided by the recipe submodule and does not belong to SandboxFusion.
Set its ``tools[0].config.sandbox_fusion_url`` (default ``http://localhost:8080/run_code``)
to a service address accessible by the training worker. Keep the ``tool_schema`` in the original file. The following shows only the service configuration snippet:

.. code-block:: yaml

   tools:
     - class_name: recipe.retool.sandbox_fusion_tool.CustomSandboxFusionTool
       config:
         sandbox_fusion_url: http://localhost:8080/run_code
         default_language: python
         default_timeout: 30

3. Training

The example configuration file is as follows. Create a run_qwen2.5_7b_dapo_npu.sh in the recipe/retool directory.
Modify the following parameters in the model training script based on your actual path configuration:

.. code-block:: bash 

  set -x

  export VLLM_USE_V1=1
  export TORCHDYNAMO_DISABLE=1
  export VLLM_ASCEND_ENABLE_NZ=0
  export TASK_QUEUE_ENABLE=1
  export VLLM_ENABLE_GRAPH_MODE=1
  export HCCL_OP_EXPANSION_MODE="AIV"
  export VLLM_ASCEND_ENABLE_MLP_OPTIMIZE=1
  # Optional: install jemalloc and set JEMALLOC_PATH to its actual local library.
  if [ -n "${JEMALLOC_PATH:-}" ]; then
      test -r "$JEMALLOC_PATH" || exit 1
      export LD_PRELOAD="$JEMALLOC_PATH${LD_PRELOAD:+:$LD_PRELOAD}"
  fi

  # ================= data/model/tool =================
  HDFS_ROOT=${HDFS_ROOT:-"${PWD}"}
  DATA_ROOT=${DATA_ROOT:-"${PWD}"}

  dapo_math_17k=$DATA_ROOT/dataset/BytedTsinghua-SIA/DAPO-Math-17k
  aime_2024=$DATA_ROOT/dataset/Maxwell-Jia/AIME_2024
  #aime_2025=$DATA_ROOT/dataset/yentinglin/aime_2025
  model_path=${RETOOL_MODEL_PATH:?Set the HF directory exported from the SFT checkpoint}

  train_files="['$dapo_math_17k']"
  test_files="['$aime_2024']"

  # tool
  tool_config_path=recipe/retool/sandbox_fusion_tool_config.yaml

  # wandb
  project_name=retool
  experiment_name=qwen2.5-7b_dapo
  default_local_dir=$DATA_ROOT/checkpoint/$experiment_name

  # Create a log file
  export TIMESTAMP=$(date +%Y%m%d_%H%M%S)
  LOG_DIR="$HDFS_ROOT/verl/logs/$project_name/$experiment_name"
  # Check whether the path exists
  if [ ! -d "$LOG_DIR" ]; then
    # If the path does not exist, create the path
    mkdir -p "$LOG_DIR"
    echo "Directory $LOG_DIR created."
  else
    echo "Directory $LOG_DIR already exists."
  fi

  LOG_FILE="${LOG_DIR}/${TIMESTAMP}.log"
  touch "$LOG_FILE"
  echo "Log file $LOG_FILE created."

  # ================= algorithm =================
  adv_estimator=grpo

  use_kl_in_reward=False
  kl_coef=0.0
  use_kl_loss=False
  kl_loss_coef=0.0

  clip_ratio_low=0.2
  clip_ratio_high=0.28

  max_turns=16
  max_prompt_length=2048
  max_response_length=20480
  actor_lr=1e-6

  train_batch_size=32
  ppo_mini_batch_size=16

  n_resp_per_prompt=16
  n_resp_per_prompt_val=30

  # ================= performance =================
  infer_tp=2 # vllm
  train_sp=4 # train
  offload=True

  actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
  log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

  PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$adv_estimator \
    algorithm.use_kl_in_reward=$use_kl_in_reward \
    algorithm.kl_ctrl.kl_coef=$kl_coef \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.return_raw_chat=True \
    data.train_batch_size=$train_batch_size \
    data.max_prompt_length=$max_prompt_length \
    data.max_response_length=$max_response_length \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path=recipe/retool/retool.py \
    data.custom_cls.name=CustomRLHFDataset \
    reward.custom_reward_function.path=recipe/retool/retool.py \
    reward.custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
    actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
    actor_rollout_ref.rollout.max_num_batched_tokens=$actor_max_token_len_per_gpu \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.max_num_seqs=1024 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$max_turns \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    trainer.logger=['console'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.val_before_train=False \
    trainer.log_val_generations=20 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.default_local_dir=$default_local_dir \
    trainer.test_freq=20 \
    trainer.device=npu \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.ref.use_torch_compile=False \
    actor_rollout_ref.actor.entropy_checkpointing=True \
    actor_rollout_ref.ref.entropy_checkpointing=True \
    trainer.total_epochs=1 $@ > $LOG_FILE 2>&1 &
