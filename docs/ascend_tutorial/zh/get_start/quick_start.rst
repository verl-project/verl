昇腾快速上手说明
=================

**Last updated:** 2026/12/16.

.. contents:: 目录
   :local:
   :depth: 2

关键更新
--------

- 2026/12/16：FSDP2 快速上手脚本与 PPO 冒烟脚本支持通过 ``NDEVICES_PER_NODE`` 在小规格节点（如单张 A2 或 A3 卡）上开箱运行；新增"单卡或小规格节点运行"章节。
- 2026/06/30：新增覆盖四种常用训推后端组合，便于用户在quickstart阶段快速选择合适的启动脚本。
- 2026/05/13：将quick start和install guidance分开。
- 2025/12/11：verl存量场景目前支持自动识别NPU设备类型，GPU脚本在昇腾上运行，原则上不再需要显式设置 ``trainer.device=npu`` 参数，新增特性通过设置 ``trainer.device`` 仍可优先使用，逐步适配自动识别能力。


硬件支持
--------

- Atlas A2训练系列产品
- Atlas A3训练系列产品



快速开始
---------------------------------

本文面向Ascend NPU环境，提供基于GSM8K和Qwen3-0.6B的最小化GRPO训练验证流程，涵盖四种训推后端组合，帮助用户快速上手。

验证范围：

- 环境入口：verl入口是否可用；
- 数据读取：GSM8K数据集是否正确解析；
- 组件初始化：actor、rollout、reference worker是否能初始化；
- 模型推理：vLLM-Ascend/SGLang rollout是否能生成；
- 端到端链路：训练流程是否能完成首个step。
  
配置提示：

- 默认配置：示例脚本均使用 Qwen3-0.6B 模型和 GSM8K 数据集。
- 硬件适配：将 ``NDEVICES_PER_NODE`` 设为实际可见的逻辑 NPU 设备数，脚本会传给共用的 ``trainer.n_gpus_per_node`` 参数。8 张双 Die A3 卡对应 16 个设备，4 张对应 8 个。请结合 ``npu-smi info`` 和 ``ASCEND_RT_VISIBLE_DEVICES`` 核对实际数量。注意：vLLM 组合脚本使用全部可见设备，FSDP2 + SGLang 脚本按该值派生设备列表（脚本会自行导出设备 ``0`` 到 ``N-1`` 的 ``ASCEND_RT_VISIBLE_DEVICES``，事先设置的列表不会保留；要使用其他设备，需改这一行），单卡或小规格节点上的运行方法见下文"单卡或小规格节点运行"章节；Megatron + SGLang 脚本仍固定 ``export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7``，设备数不是 8 时需先改这一行，再设置 ``NDEVICES_PER_NODE``。

环境准备
~~~~~~~~~~~~~~~

运行本文脚本前，请确认已完成verl Ascend环境安装。环境安装详见 `昇腾安装指南 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance.html>`_。

权重准备
~~~~~~~~~~~~~~~

1. 请自行从Hugging Face上下载Qwen3-0.6B模型权重。

2. 脚本中的默认读取权重路径为 ``~/models/Qwen/Qwen3-0.6B``，建议将权重放在该路径下。若路径不同，可用 ``MODEL_PATH`` 环境变量指向本地路径，无需修改脚本。

默认路径只是示例，镜像并不附带模型权重。将权重下载到默认目录，或直接覆盖模型路径和逻辑设备数，
无需修改脚本（将模型目录替换为实际本地路径）：

.. code-block:: bash

   MODEL_PATH=/path/to/Qwen3-0.6B NDEVICES_PER_NODE=8 \
     bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

请在与本文档匹配的源码仓库根目录执行。旧容器如缺少 ``tests/special_npu/quick_start/``，
需克隆或挂载匹配的 checkout；通过 ``git rev-parse --short HEAD`` 核对版本，
并执行 ``git submodule update --init --recursive`` 初始化 recipe 子模块。

数据准备
~~~~~~~~~~~~~~~

1. 请自行从Hugging Face上下载GSM8K原始数据集。

2. 执行以下命令（请根据实际数据集路径调整命令）。

   .. code-block:: bash

      python3 examples/data_preprocess/gsm8k.py --local_dataset_path /download/path/hf_data/gsm8k/

   生成如下文件：

      .. code-block:: text

         ~/data/gsm8k/train.parquet
         ~/data/gsm8k/test.parquet

运行方式
~~~~~~~~~~~~~~~

1. 进入项目目录：``cd /your/path/verl``。

2. 使能CANN环境：执行以下命令。（若您自定义了CANN的路径，请根据实际路径调整命令。）

   .. code-block:: bash

      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      source /usr/local/Ascend/nnal/atb/set_env.sh

3. 运行脚本：当前提供四种常用训推后端组合，请参考以下表格选择对应脚本：

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 60

   * - 组合
     - 训练后端
     - rollout后端
     - 运行方式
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

脚本内具体参数说明详见 `训练配置参数与指标说明 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/dev_guide/model_dev/parameter_and_metrics.html>`_。

多节点任务拉起详见 `多机任务拉起操作指南 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/model_support/examples/multi-machine_task_startup_practice.html>`_。

单卡或小规格节点运行
~~~~~~~~~~~~~~~~~~~~~~

FSDP2 快速上手脚本与 PPO 冒烟脚本默认按 8 设备（die）节点配置。在小规格节点（如单张
Atlas A2/910B 卡或单张双 Die Atlas A3/910C 卡）上，通过覆盖 ``NDEVICES_PER_NODE`` 即可运行
（Megatron 组合至少需要 4 个设备）。对两个 FSDP2 快速上手脚本，这是唯一需要的覆盖；
PPO 冒烟脚本另有两点要注意：默认的 rollout 显存占比 0.8 在单张 A2 卡上放不下，需用
``ROLLOUT_GPU_MEM_UTIL`` 调低；权重默认从 ModelScope 缓存读取，否则要用 ``MODEL_PATH`` 指定，
见下方示例。FSDP2 快速上手脚本会自动派生兼容的默认值：

- ``ROLLOUT_TP`` 自动回退到能整除设备数的最大张量并行值（如 1/3 设备用 1，6 设备用 2）；
- ``train_batch_size`` 默认取 16 向下取整到跨节点总数据并行数的倍数（如 6 设备取 12），
  总设备数超过 16 时取总设备数；
- ``ppo_mini_batch_size`` 默认取总设备数。

PPO 冒烟脚本则固定 rollout TP 为 1，``SP_SIZE`` 不能整除设备数时降为 1，
``train_batch_size`` 同样按其数据并行数派生，每步只用一个 mini-batch
（``ppo_mini_batch_size = train_batch_size``）。

.. code-block:: bash

   # 单张 A2 卡（1 die），FSDP2 + vLLM-Ascend 组合冒烟运行
   NDEVICES_PER_NODE=1 SAVE_FREQ=-1 TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

   # 单张双 Die A3 卡（2 die）
   NDEVICES_PER_NODE=2 SAVE_FREQ=-1 TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/quick_start/run_qwen3_0_6b_fsdp2_vllm_ascend.sh

   # 单卡上运行 PPO 冒烟脚本。PPO 含 critic，会加载第二个模型，
   # ulysses_sequence_parallel_size 会自动降为 1；单张 A2 卡上默认 rollout 显存占比
   # （0.8）在 cudagraph 捕获阶段会 OOM，可用 ROLLOUT_GPU_MEM_UTIL 调低（0.5 已验证）。
   # 61 GB 的 A3 die 上默认的 0.8 也能跑，但生成阶段会占满几乎整片 die。
   # 该脚本默认从 ModelScope 缓存读权重，需用 MODEL_PATH 指向上文下载的权重目录。
   NDEVICES_PER_NODE=1 ROLLOUT_GPU_MEM_UTIL=0.5 \
       MODEL_PATH=$HOME/models/Qwen/Qwen3-0.6B \
       TOTAL_TRAINING_STEPS=1 \
       bash tests/special_npu/run_qwen3_06b_ppo.sh

说明：

- FSDP2 + SGLang 脚本同样支持 ``NDEVICES_PER_NODE`` / ``ROLLOUT_TP`` /
  ``TRAIN_BATCH_SIZE`` 覆盖（其采样数 n 固定为 2）。
- Megatron 组合固定 ``TP=2、PP=2``，至少需要 4 个设备。
- 单卡下按默认批量（16 条 prompt x n 采样）跑一个 step 耗时明显更长。快速验证时建议
  传 ``TOTAL_TRAINING_STEPS=1``，可选调小批量（``TRAIN_BATCH_SIZE=8``，vLLM 脚本还可
  ``ROLLOUT_N=4``），并用 ``TEST_FREQ=-1`` 跳过末步验证（quick-start 的验证会跑完整
  GSM8K 测试集）；训练前的首次验证由 ``trainer.val_before_train`` 控制且默认开启，仍会运行。

更多训练示例
---------------------------------

已支持的模型、算法、训推后端组合及启动脚本详见
`NPU 模型与算法支持情况 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/model_support/model_and_algorithm_support.html>`_。

完成上述快速验证后，如需体验更多昇腾场景下的模型与算法训练示例，请访问
`verl-ascend-recipe 仓库 <https://github.com/verl-project/verl-ascend-recipe>`_。

请根据目标模型和算法选择对应示例，并按照示例文档中的版本要求、环境配置和运行步骤执行。

附录
-------------------------------------------

SGLang后端使能说明
~~~~~~~~~~~~~~~~~~~~~~~~

当前verl已解析推理常见参数，详见 `async_sglang_server.py <https://github.com/verl-project/verl/blob/main/verl/workers/rollout/sglang/async_sglang_server.py>`_ 中 ``ServerArgs`` 初始化传参。

其他 `SGLang 参数 <https://github.com/sgl-project/sglang/blob/v0.5.10/docs/advanced_features/server_arguments.md>`_ 均可通过 ``engine_kwargs`` 进行参数传递。


vLLM 后端脚本转换为 SGLang
~~~~~~~~~~~~~~~~~~~~~~~~~~

如需自行将vLLM后端推理脚本转换为SGLang，需要添加或修改以下参数。

.. code-block:: text

   # 必须
   actor_rollout_ref.rollout.name=sglang \
   +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend="ascend" \

   # 可选
   # 使能推理 EP，详细使用方法见：
   # https://github.com/sgl-project/sgl-kernel-npu/blob/main/python/deep_ep/README.md
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.deepep_mode="auto" \
   ++actor_rollout_ref.rollout.engine_kwargs.sglang.moe_a2a_backend="deepep" \

   # MoE 模型多 DP 时必须设置为 True（默认为False）
   +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_dp_attention=True \
