昇腾安装指南
=================

Last updated: 12/22/2026.

.. contents:: 目录
   :local:
   :depth: 2

关键更新
--------

-  2026/12/21：latest 镜像将 vLLM 目标版本调整为 ``0.34.0``，vLLM-Ascend 对齐
   ``0.34.0rc1``，CANN 升级为 ``9.3.0``，torch / torch_npu 对齐 ``2.13.0`` /
   ``2.13.0.post1``，transformers 对齐 ``5.19.0``，xgrammar 对齐 ``0.2.8``，
   triton-ascend 使用 ``3.6.0.post3``，FLA NPU 使用 ``26.11.0.dev20261126``。
   训练侧 MindSpeed / MegatronAdaptor 对齐 ``26.3.0_core_r0.18.0``，
   TransformerEngineNPU 对齐 ``26.3.0_release_v2.17``，MindSpeed-Ops 对齐 ``26.3.0``，
   Megatron-LM 保持 ``core_v0.18.2``。v0.10.0 镜像仍保留 vLLM 0.30.0 依赖。
-  2026/11/03：本分支将 vLLM / vLLM-Ascend 目标版本调整为 ``0.30.0``，
   torch_npu 对齐 ``2.10.0.post7``，transformers 对齐 ``5.16.1``，xgrammar 对齐 ``>=0.2.1,<1.0.0``，
   triton-ascend 使用 ``3.6.0.post2``；Megatron-LM 使用 ``core_v0.18.2``；MindSpeed 保持 ``core_r0.18.0``。
-  2026/08/29：将 MindSpeed / Megatron-LM 从 ``core_r0.16.0`` 更新为
   ``core_r0.18.0``\ 。弃用mbridge，改用Megatron-Bridge，Megatron-Bridge 版本为 ``0.5.0``\ 。
   torch_npu 更新为 ``2.10.0.post4``\ 。
-  2026/08/03：将 vLLM / vLLM-Ascend 从 ``0.18.0`` 更新为 ``0.23.0``\ ，vLLM
   对应基础环境版本同步调整为 torch ``2.10.0``\ 、torch_npu ``2.10.0.post2``\ 。
-  2026/05/13：vLLM 已按 `PR
   #6291 <https://github.com/verl-project/verl/pull/6291>`__\ 将 vLLM /
   vLLM-Ascend 从 ``0.13.0`` 更新为 ``0.18.0``\ ，vLLM
   对应基础环境版本同步调整为 torch ``2.9.0``\ 、torch_npu
   ``2.9.0.post2``\ 。
-  2025/12/11：verl存量场景目前支持自动识别NPU设备类型。原则上，GPU
   脚本在昇腾上运行时不再需要显式设置
   ``trainer.device=npu``\ ；新增特性仍可通过设置 ``trainer.device``
   优先指定设备类型。

..

   [说明] 自动识别NPU设备类型的前提，是运行程序所在环境包含
   ``torch_npu`` 软件包。如环境中不包含 ``torch_npu``\ ，仍需显式指定
   ``trainer.device=npu``\ 。

硬件支持
--------

Atlas A2训练系列产品

Atlas A3训练系列产品

..

   [说明] Ascend 950PR&950DT系列产品的软件安装请参考 `安装指南（Ascend 950PR&950DT系列产品） <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/install_guidance_950.html>`_。


框架后端支持说明
----------------

当前NPU上支持以下常见训推后端的部署，您可以根据我们的 `昇腾镜像说明 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_ 直接获取发布的镜像，也可以根据下文进行自定义安装。

.. list-table::
   :header-rows: 1

   * - 推理引擎
     - 训练引擎
   * - vLLM
     - FSDP/FSDP2/Megatron
   * - SGLang
     - FSDP/FSDP2/Megatron

运行环境与源码前提
------------------

使用与本文档匹配的源码。镜像内的 checkout 可能较旧，需克隆或挂载所需版本，
并在仓库根目录执行命令。recipe 示例需先执行
``git submodule update --init --recursive``。

驱动和固件安装在宿主机上。容器需映射 NPU 设备和驱动库，并在容器内安装或挂载兼容的 CANN。
每次启动 Python 或 Ray 前，都要在当前 shell 中 source 已安装 CANN 的 ``set_env.sh``，
路径按实际安装位置调整：

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   npu-smi info
   # 安装匹配的 torch / torch_npu 后验证：
   python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__); assert torch.npu.is_available()"

缺少 ``libhccl.so`` 表示 CANN 库或环境变量未配置完整；``libtorch_npu.so`` 的 undefined symbol
还可能由 torch 与 torch_npu 构建不匹配引起。修复安装后再训练，禁用后端自动加载不能使 NPU 训练正常运行。
vLLM 与 SGLang 的依赖组合应分别安装在独立环境中。

版本表描述目标依赖及源码 ref，不代表任意现有容器的包清单。昇腾适配组件的 ``26.2.0_*``
是 Git 分支或标签，不一定等于 ``pip show`` 显示的发行包版本。除包版本外，还应通过
``git -C <component-dir> describe --always --tags`` 和
``git -C <component-dir> rev-parse HEAD`` 核对源码版本。

下文 yum 命令适用于 openEuler/RHEL 类宿主机。Ubuntu 应按官方下载页面使用对应安装包和前置依赖，
不要在应用容器内执行 yum 或安装宿主机驱动。后端版本表所需的 Python 需单独准备，不能依赖系统 Python 版本。

网络受限时，可在联网机器下载选定版本源码（含 Git 子模块）、wheel 和数据集，再传入实际运行命令的环境。
已存在的本地仓库可在核对版本后复用。按需配置 Git/pip 的代理和可信 CA；
证书报错应通过校准系统时钟和配置 CA 证书解决。

部署指南
--------

1. Docker镜像获取、构建和使用
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

建议根据硬件型号选择 Quay.io 上的 `最新每日构建镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_。
如需指定日期或版本的镜像，可查看 `按日期归档的镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_\ （保留 30 天）或 `全部标签 <https://quay.io/repository/ascend/verl?tab=tags>`_。

如需自定义环境，也可以根据Dockerfile自行构建镜像。镜像获取、构建和使用方法请参照
`昇腾镜像说明 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/dockerfile_build_guidance.html>`_\ 。

SGLang 1.0.0 镜像不支持 A2（910B）。A2 使用 vLLM 时请选择 ``latest-vllm-910b-ubuntu``，
如需 SGLang，请使用包含 SGLang 0.5.10 的 verl v0.9.1 发布镜像。

以下示例拉取 A3 的 verl v0.9.1 镜像，其中包含 CANN 9.1.0 和 vLLM 0.23.0：

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12-vllm


2. 自定义安装-vLLM + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


关键版本支持与依赖
^^^^^^^^^^^^^^^^^^

========================== ======================================= ============================================================
依赖                       版本                                    说明
========================== ======================================= ============================================================
HDK                        ``26.2.rc1``                            NPU硬件驱动与固件
CANN                       ``9.3.0``                               CANN软件，帮助开发者实现在昇腾软硬件平台上开发和运行AI业务
Python                     ``>=3.11, <3.13``\ ，推荐 ``3.12``
torch                      ``2.13.0``                              PyTorch 深度学习框架基础包
torch_npu                  ``2.13.0.post1``                        NPU PyTorch 适配插件
torchvision                ``0.28.0``                              PyTorch 图像处理库
torchaudio                 ``2.11.0``                              PyTorch 音频处理库
triton-ascend              ``3.6.0.post3``                         NPU Triton适配，安装命令需参考脚本 `安装脚本 <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__
flash-linear-attention-npu ``26.11.0.dev20261126``                  vLLM-Ascend使用的FLA NPU后端
transformers               ``5.19.0``                              Hugging Face 大模型库，提供模型架构与预训练权重
xgrammar                   ``0.2.8``                               vLLM 结构化输出依赖
vLLM                       ``0.34.0``                              高性能 LLM 推理与服务引擎
vLLM-Ascend                ``0.34.0rc1``                           NPU vLLM 后端适配
Megatron-LM                ``core_v0.18.2``                        大规模分布式训练框架
MindSpeed                  ``26.3.0_core_r0.18.0``                 Megatron-LM在昇腾NPU上的适配和优化组件
========================== ======================================= ============================================================

.. note::

   MegatronAdaptor使用 ``26.3.0_core_r0.18.0``。
   MindSpeed-Bridge使用 ``26.3.0_v0.5.0``。
   TransformerEngineNPU使用 ``26.3.0_release_v2.17``。
   MindSpeed-Ops使用 ``26.3.0``。

   表中的 ``flash-linear-attention-npu`` 按硬件型号安装，版本均为 ``26.11.0.dev20261126``：
   A2使用 ``flash-linear-attention-npu-a2``，A3使用 ``flash-linear-attention-npu-a3``。
   该组件为vLLM-Ascend提供FLA NPU后端，FSDP和Megatron安装方式均需安装。

   本表按 `vLLM-Ascend 0.34.0 安装依赖 <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/requirements.txt>`_
   对齐torch、torch_npu、torchvision、torchaudio、triton-ascend和transformers；xgrammar使用
   `vLLM 0.34.0 的依赖 <https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt>`_。
   使用 triton-ascend 提供的 Triton 实现，无需另行安装 triton 软件包。
   vLLM 与 SGLang 共用 ``requirements-npu.txt``；vLLM 在全部依赖安装完成后补装 ``triton-ascend==3.6.0.post3``，SGLang 保持原依赖版本。


安装前准备（HDK & CANN）
^^^^^^^^^^^^^^^^^^^^^^^^

CANN是NPU上的异构计算架构，以下为ARM平台A3安装指令，请参照如下指令下载HDK和CANN并安装，
或者根据系统硬件型号从 `CANN社区 <https://www.hiascend.com/cann/download>`_ 下载安装。

.. code:: bash

   #配置用户属组
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # 安装依赖&配源
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make cmake patch python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # 安装NPU驱动
   sudo yum install -y Atlas-A3-hdk-npu-driver-26.2.rc1
   # 安装Toolkit，可指定--install-path 自定义路径
   sudo yum install -y Ascend-cann-toolkit-9.3.0
   sudo yum install -y Ascend-cann-A3-ops-9.3.0
   # 安装 nnal 前需先使能 CANN 环境（设置 ASCEND_TOOLKIT_HOME）
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   sudo -E yum install -y Ascend-cann-nnal-9.3.0
   # 安装后验证
   python3 -c "import acl;print(acl.get_soc_name())"

源码安装
^^^^^^^^^^^^^^^^^^^^^^^^

我们提供了基于conda一键部署 `安装脚本 <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ ， 脚本分步骤安装环境，如果中途遇到安装报错，请根据当前步骤报错信息提示查看原因，或通过issue给我们留言，我们将尽快解决。

.. note::

   启用Megatron后端时，安装脚本会自动向Megatron-Bridge ``v0.5.0`` 应用
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_。
   在本文使用的 Transformers ``5.19.0`` 环境中，补丁会保留已有的原生 Qwen3-ASR 注册，
   并在该配置已注册时跳过内置的 AutoConfig、AutoModel 和 AutoProcessor 注册，
   避免导入 Megatron-Bridge 时出现 ``qwen3_asr`` 重复注册错误。
   运行安装脚本时，请保留克隆的 verl 仓库中的该补丁文件。
   本节命令依赖 conda，需先安装 conda（或准备已有的 Python 3.12 环境）后再执行
   ``conda create -n verl-vllm-npu python=3.12 -y``。

   安装脚本还会安装 vLLM-Ascend 所需的 FLA NPU 后端（版本 ``26.11.0.dev20261126``）。
   运行脚本前须设置 ``FLA_NPU_DEVICE``：A2 使用 ``a2``，A3 使用 ``a3``，
   分别安装 ``flash-linear-attention-npu-a2`` 或 ``flash-linear-attention-npu-a3``。
   FSDP 和 Megatron 安装方式均会安装该依赖。

.. code:: bash

   # 注意：在 x86 平台安装时，pip 需要配置额外的源，指令如下：
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # 使能CANN环境， 如果您自定义了CANN的路径，请根据自定义路径修改以下使能命令
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-vllm-npu python=3.12 -y
   conda activate verl-vllm-npu
   git clone --recursive https://github.com/verl-project/verl.git
   # 根据实际硬件选择 a2 或 a3，以下以 A3 为例
   export FLA_NPU_DEVICE=a3
   bash verl/scripts/install_vllm_mcore_npu.sh
   # 如果您仅需要使用FSDP后端
   # USE_MEGATRON=0 bash verl/scripts/install_vllm_mcore_npu.sh

日志过滤
^^^^^^^^^^^^^^^^^^^^^^^^
使用transformers时，若出现大量别名废弃告警，可添加环境变量过滤冗余日志。

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error

3. 自定义安装-SGLang + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

关键版本支持与依赖
^^^^^^^^^^^^^^^^^^

============= ======================================= ===================
依赖          版本                                     说明
============= ======================================= ===================
HDK           ``25.5.0``                              NPU硬件驱动与固件
CANN          ``>=8.5.0``                             CANN软件，帮助开发者实现在昇腾软硬件平台上开发和运行AI业务
Python        ``>=3.12``\ ，推荐 ``3.12``
torch         ``2.8.0``                               PyTorch深度学习框架基础包
torch_npu     ``2.8.0.post2``                         NPU PyTorch适配插件
SGLang        ``v0.5.10``                             高性能LLM推理引擎
triton        ``3.5.0``                               Triton，用于编写自定义算子
triton-ascend ``3.2.2``                               NPU Triton适配，安装命令需参考脚本 `安装脚本 <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__
transformers  ``5.10.4``                               Hugging Face大模型库，提供模型架构与预训练权重
Megatron-LM   ``core_r0.18.0``                        大规模分布式训练框架
MindSpeed     ``core_r0.18.0``                        Megatron-LM在昇腾NPU上的适配和优化组件
============= ======================================= ===================

昇腾Megatron依赖组合以 ``install_sglang_mcore_npu.sh`` 为基准：
Megatron-LM、MindSpeed、MegatronAdaptor使用 ``core_r0.18.0``，
Megatron-Bridge使用 ``v0.5.0``；MindSpeed-Bridge使用仓库默认分支，
当前未固定tag或commit。该脚本安装 SGLang 0.5.10，依赖版本与 SGLang 1.0.0 镜像不同。


安装前准备（HDK & CANN）
^^^^^^^^^^^^^^^^^^^^^^^^

CANN是NPU上的异构计算架构，以下为ARM平台A3安装指令，请参照如下指令下载HDK和CANN并安装，
或者根据系统硬件型号从 `CANN社区 <https://www.hiascend.com/cann/download?versionId=680&ids=d803%2Ch0501%2Ch0601%2Ch0702>`_ 下载安装。

.. code:: bash

   #配置用户属组
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # 安装依赖&配源
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make cmake patch python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # 安装NPU驱动
   sudo yum install -y Atlas-A3-hdk-npu-driver-25.5.0
   # 安装Toolkit，可指定--install-path 自定义路径
   sudo yum install -y Ascend-cann-toolkit-8.5.0
   sudo yum install -y Ascend-cann-A3-ops-8.5.0
   # 安装 nnal 前需先使能 CANN 环境（设置 ASCEND_TOOLKIT_HOME）
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   sudo -E yum install -y Ascend-cann-nnal-8.5.0
   # 安装后验证
   python3 -c "import acl;print(acl.get_soc_name())"

源码安装
^^^^^^^^^^^^^^^^^^^^^^^^

我们提供了基于conda一键部署 `安装脚本 <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__，脚本分步骤安装环境，如果中途遇到安装报错，请根据当前步骤报错信息提示查看原因，或通过issue给我们留言，我们将尽快解决。

.. note::

   脚本只在预先激活的环境中安装包，不负责创建或激活 conda 环境。请先安装 conda，
   或使用已有的 Python 3.11 环境。脚本使用的 sgl-kernel-npu 预编译包对应 Python 3.11、
   torch 2.8.0 和 CANN 8.5.0，下载地址默认选择 A3（``-a3-${ARCH}.zip``）。
   A2 用户执行脚本前需从
   `2026.02.01 release <https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.02.01>`_
   选择对应的 ``910b`` 包（``-910b-${ARCH}.zip``），或使用 A2 的 verl v0.9.1 SGLang 发布镜像。
   其他 Python 配置（例如 3.12）需另行选择或编译与该解释器及 torch、CANN 匹配的 wheel。
   此路线由 ``requirements-npu.txt`` 安装 ``triton-ascend==3.2.2``，
   不应直接替换为 vLLM 路线的依赖版本。

.. code:: bash

   # 注意：在 x86 平台安装时，pip 需要配置额外的源，指令如下：
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # 使能CANN环境， 如果您自定义了CANN的路径，请根据自定义路径修改以下使能命令
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-sgl-npu python=3.11 -y
   conda activate verl-sgl-npu
   git clone --recursive https://github.com/verl-project/verl.git
   # 解析 SGLang 依赖前，先安装与之匹配的基础包。
   pip install torch==2.8.0 torch_npu==2.8.0.post2 torchvision==0.23.0
   # 仅 A2：执行前用下一行替换脚本中的 A3 wheel URL（取消注释后执行）。
   # sed -i 's/-cann8.5.0-a3-/-cann8.5.0-910b-/g' verl/scripts/install_sglang_mcore_npu.sh
   bash verl/scripts/install_sglang_mcore_npu.sh
   # 如果您仅需要使用FSDP后端
   # USE_MEGATRON=0 bash verl/scripts/install_sglang_mcore_npu.sh

SGLang使用注意事项
^^^^^^^^^^^^^^^^^^^

在 NPU 上使用 SGLang 后端时，必须添加以下环境变量：

.. code:: bash

   # 支持 NPU 单卡多进程
   export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
   export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

   # 规避 Ray 在 device 侧调用无法根据 is_npu_available 接口识别设备可用性
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # 根据当前设备和需要卡数定义
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   # in A3
   # export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

   # 使能推理 EP 时需要
   export SGLANG_DEEPEP_BF16_DISPATCH=1

附录
----------------

昇腾暂不支持生态库说明
~~~~~~~~~~~~~~~~~~~~~~

verl中昇腾暂不支持的生态库如下：

+------------------+--------------------------------------------------+
| 软件             | 说明                                             |
+==================+==================================================+
| ``flash_attn``   | 不支持通过独立 ``flash_attn`` 包使能flash        |
|                  | attention加速，支持通过transformers使用          |
+------------------+--------------------------------------------------+
