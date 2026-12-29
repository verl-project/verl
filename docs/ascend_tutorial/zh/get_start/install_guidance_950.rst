昇腾安装指南(Ascend 950PR&950DT系列产品)
=================================
Last updated: 12/22/2026.


.. contents:: 目录
   :local:
   :depth: 2



运行、编译与网络前提
--------------------

下方版本表描述目标源码构建组合，不是每个容器预装包的清单。使用与本文档匹配的 checkout。
驱动/CANN 挂载、torch/torch_npu 配对、Git ref 与包版本的区别，以及受限网络配置参见
`通用运行环境前提 <install_guidance.rst>`_。``triton-ascend`` 和 ``triton_ascend`` 是相同发行包的
规范化名称；Git 标签 ``v0.5.0`` 也可能产生 ``0.5.0+<commit>`` 包版本。
TransformerEngineNPU 使用 ``transformer_engine`` 模块名，需结合包版本和源码 ref 核对。

单独准备 Python 3.12 环境，不替换宿主机系统 Python。未安装 uv 时先按
`uv 安装说明 <https://docs.astral.sh/uv/getting-started/installation/>`_ 安装，
再创建源码的共同父目录：

.. code:: bash

   export INSTALL_ROOT="${INSTALL_ROOT:-${HOME}/verl-950-build}"
   mkdir -p "$INSTALL_ROOT"
   cd "$INSTALL_ROOT"
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   python --version
   pip install "cmake>=3.26" ninja wheel pybind11 packaging "setuptools>=64" setuptools-scm

编译环境需有 C/C++ 编译器、make、对应 Python 开发头文件及本硬件 CANN 开发工具。
Ubuntu 需准备 ``build-essential``、``python3-dev`` 等，openEuler 使用匹配的
``gcc``、``gcc-c++``、``make`` 和 Python 开发包。内核头文件属于宿主机驱动前提，不能用其保证 Python 版本。
NPU 内核使用 CANN/AscendC，CUDA toolkit 不是此处 NPU 构建的前提。编译前需获取 Git 子模块。
``--no-build-isolation`` 使用当前环境的构建包，``--no-deps`` 表示依赖需事先安装。
编译耗时取决于 CPU 与缓存，应根据日志中的首个编译错误排查，不能直接归因为缺少某个包。

GitCode/GitHub 不可达时，可在联网机器下载选定 ref（含子模块）并传入；包源不可达时，
先准备匹配 Python、架构、CANN 的 wheelhouse，再使用
``pip install --no-index --find-links=/path/to/wheelhouse <package>``。
TLS 报错（包括重定向后的另一域名）需检查 DNS、代理、CA 和系统时间；可通过 ``PIP_CERT``
使用组织可信 CA，不能用跳过证书校验代替校准时钟。

框架后端支持说明
----------------

当前NPU在Ascend 950PR&950DT系列产品上支持以下常见训推后端的部署，您可以根据我们的 `昇腾镜像说明 <dockerfile_build_guidance.rst>`_ 直接获取发布的镜像，也可以根据下文进行自定义安装。

.. list-table::
   :header-rows: 1

   * - 推理引擎
     - 训练引擎
   * - vLLM
     - FSDP/FSDP2/Megatron


部署指南
--------

1. Docker镜像获取、构建和使用
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

建议根据硬件型号选择 Quay.io 上的 `最新每日构建镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_。
如需指定日期或版本的镜像，可查看 `按日期归档的镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_\ （保留 30 天）或 `全部标签 <https://quay.io/repository/ascend/verl?tab=tags>`_。

如需自定义环境，也可以根据 Dockerfile 自行构建镜像。镜像获取、构建和使用方法请参照
`昇腾镜像说明 <dockerfile_build_guidance.rst>`_\ 。

例如，950 的 verl v0.9.1 镜像包含 CANN 9.1.0 和 vLLM 0.23.0：

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12-vllm


2. 自定义安装
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

关键版本支持与依赖
^^^^^^^^^^^^^^^^^^

========================== ======================================= ============================================================
依赖                       版本                                    说明
========================== ======================================= ============================================================
HDK                        ``25.6.RC3.1``                          NPU硬件驱动与固件
CANN                       ``9.3.0``                               CANN软件，帮助开发者实现在昇腾软硬件平台上开发和运行AI业务
NNAL                       ``9.3.0``                               神经网络加速库，提供 ATB 运行环境
Python                     ``3.12``                                Python版本
torch                      ``2.13.0``                              PyTorch 深度学习框架基础包
torch_npu                  ``2.13.0.post1``                        NPU PyTorch 适配插件
torchvision                ``0.28.0``                              PyTorch 图像处理库
torchaudio                 ``2.11.0``                              PyTorch 音频处理库
triton-ascend              ``3.6.0.post3``                         NPU Triton适配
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

   表中的 ``flash-linear-attention-npu`` 在Ascend 950PR&950DT系列产品上对应
   ``flash-linear-attention-npu-a5``，版本为 ``26.11.0.dev20261126``。
   该组件为vLLM-Ascend提供FLA NPU后端，FSDP和Megatron安装方式均需安装；
   安装命令见下文“verl依赖安装”。

   本表的运行依赖与 `vLLM-Ascend 0.34.0 安装依赖 <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/requirements.txt>`_
   对齐；xgrammar 使用 `vLLM 0.34.0 的依赖 <https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt>`_。
   使用 triton-ascend 提供的 Triton 实现，无需另行安装 triton 软件包。
 

Megatron训练后端还需安装以下Bridge组件：

.. list-table::
   :header-rows: 1

   * - 依赖
     - 版本
     - 说明
   * - Megatron-Bridge
     - ``v0.5.0``
     - 模型构造与Hugging Face权重转换
   * - MindSpeed-Bridge
     - ``26.3.0_v0.5.0``
     - Megatron-Bridge的昇腾适配


安装前准备（CANN）
^^^^^^^^^^^^^^^^^^^^^^^^

CANN是NPU上的异构计算架构，以下为arm平台950PR&DT系列产品安装指令，请参照如下指令下载CANN并安装；950系列HDK/驱动由宿主机镜像提供，请按宿主机实际版本核对，安装后确认驱动版本与 CANN 匹配，
或者根据系统硬件型号从 `CANN社区 <https://www.hiascend.com/cann/download>`_ 下载安装

以下 yum 命令仅适用于发布了对应 9.3.0 包的 openEuler/RHEL 类**宿主机**，
不适用于 Ubuntu 应用容器。请先按下方代码块配置 ascend 源
（``sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache``），
再执行 ``yum list --showduplicates Ascend-cann-toolkit Ascend-cann-950-ops Ascend-cann-nnal`` 核对三个软件包是否都提供 9.3.0。
未配置 ascend 源时该命令会返回 ``No matching Packages to list``。
若未提供，应从上方 CANN 社区下载与操作系统和硬件匹配的 9.3.0 安装包，
不能用指向 9.1.0 的软链接代替目标运行时。宿主机驱动应在应用容器之外安装。

.. code:: bash


   # 安装依赖&配源
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make python3-devel kernel-headers-$(uname -r) kernel-devel-$(uname -r)
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # 安装Toolkit，可指定--install-path 自定义路径
   sudo yum install -y Ascend-cann-toolkit-9.3.0
   sudo yum install -y Ascend-cann-950-ops-9.3.0
   # 安装 NNAL 前先加载 CANN 环境，设置 ASCEND_TOOLKIT_HOME
   export CANN_ENV=/usr/local/Ascend/cann-9.3.0/set_env.sh
   test -r "$CANN_ENV"
   source "$CANN_ENV"
   sudo -E yum install -y Ascend-cann-nnal-9.3.0
   source /usr/local/Ascend/nnal/atb/set_env.sh
   # 安装后验证
   python3 -c "import acl;print(acl.get_soc_name())"


``acl.get_soc_name()`` 应打印设备的 SoC 名称，例如部分 950 系统输出 ``Ascend910_9392``，
具体值随硬件变化，不代表 CANN 版本。``CANN_ENV`` 需指向实际安装的 9.3.0 ``set_env.sh``，
继续前核对真实安装版本。安装 PyTorch 后，在同一环境/容器内验证
``import torch, torch_npu`` 和 ``torch.npu.is_available()``。

源码安装
^^^^^^^^^^^^^^^^^^^^^^^^

本文件各后端采用下列手工安装步骤，安装脚本入口与 install_guidance.rst 一致。

vLLM推理后端支持
^^^^^^^^^^^^^^^^^^^^^^^^

以下命令从源码安装 vLLM ``v0.34.0`` 和 vLLM-Ascend ``releases/v0.34.0`` 分支。
完成所有依赖安装后，运行 ``python -m pip check`` 检查依赖，再启动推理服务并发送测试请求。

``VLLM_TARGET_DEVICE=empty`` 表示不编译 CUDA 内核，NPU 后端由单独安装的 vLLM-Ascend 提供；``COMPILE_CUSTOM_KERNELS=1`` 使用 CANN 编译其 AscendC 内核。获取子模块和编译前先加载 CANN 和 NNAL 的 ATB 环境，并确认 ``npu-smi info`` 正常。


.. code:: bash

    #安装vllm
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    git checkout v0.34.0
    VLLM_TARGET_DEVICE=empty pip install -v -e .
    cd ..

    #安装vllm-ascend
    source "$CANN_ENV"
    source /usr/local/Ascend/nnal/atb/set_env.sh
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    git checkout releases/v0.34.0  # releases/v0.34.0 为可移动分支，如需与版本表严格一致，请改用对应的固定 tag
    git submodule update --init --recursive
    pip install -r requirements.txt --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly --trusted-host repo.huaweicloud.com
    COMPILE_CUSTOM_KERNELS=1 pip install --no-build-isolation --no-deps -v -e .
    cd ..


Megatron训练后端支持
^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   Megatron-Bridge ``v0.5.0`` 配合本文的Transformers ``5.19.0`` 环境时，需要应用
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_。
   当Transformers已提供原生Qwen3-ASR配置时，补丁会跳过内置的AutoConfig、
   AutoModel和AutoProcessor注册，避免导入时出现 ``qwen3_asr`` 重复注册错误。
   下方的verl依赖安装命令会在克隆verl后，仅向已存在的Megatron-Bridge目录应用该补丁。
   仅使用FSDP时会跳过此步骤；使用Megatron时，请将Megatron-Bridge与verl源码目录放在同一父目录下。

.. code:: bash
    
    # 下载 MindSpeed，切换到指定 commit-id，并下载 Megatron 相关依赖
    git clone https://gitcode.com/Ascend/MindSpeed.git
    cd MindSpeed && git checkout 26.3.0_core_r0.18.0 && cd ..
    git clone --depth 1 --branch core_v0.18.2 https://github.com/NVIDIA/Megatron-LM.git
    git clone --depth 1 --branch 26.3.0_core_r0.18.0 https://gitcode.com/ascend/MegatronAdaptor.git
    git clone --depth 1 --branch 26.3.0_release_v2.17 https://gitcode.com/ascend/TransformerEngineNPU.git
    git clone --depth 1 --branch 26.3.0 https://gitcode.com/ascend/MindSpeed-Ops.git
    git clone --depth 1 --branch 26.3.0_v0.5.0 https://gitcode.com/ascend/MindSpeed-Bridge.git
    git clone --depth 1 --branch v0.5.0 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git

    # 安装 Megatron 及 Ascend 适配组件
    pip install -e Megatron-LM
    pip install -e MegatronAdaptor
    pip install -e TransformerEngineNPU --no-build-isolation
    pip install -e MindSpeed
    pip install -e MindSpeed-Ops --no-build-isolation --no-deps
    pip install -r MindSpeed-Bridge/requirements.txt
    pip install -e MindSpeed-Bridge --no-deps
    pip install -e Megatron-Bridge --no-build-isolation --no-deps

    # MindSpeed-Bridge/requirements.txt 会引入未钉版本的 nvidia-resiliency-ext（最高 0.4.1），
    # 而 Megatron-LM core_v0.18.2 访问 nvrx.__version__ 会报 AttributeError；安装后卸载该包即可恢复导入
    pip uninstall -y nvidia-resiliency-ext

    # 恢复推理依赖版本，避免训练依赖安装时覆盖
    pip install torch==2.13.0 torch_npu==2.13.0.post1 torchvision==0.28.0 torchaudio==2.11.0 transformers==5.19.0 "xgrammar==0.2.8"

verl依赖安装
^^^^^^^^^^^^^^^^^^^^^^^^

克隆匹配的 verl 源码会自动获得已跟踪文件 ``docker/ascend/patches/megatron_bridge_qwen3_asr.patch``，无需单独下载；离线拷贝源码时需保留该文件。应用下方相邻目录补丁命令时，所有仓库应位于 ``INSTALL_ROOT`` 内。

下方 NPU FLA 发行包与通用 ``flash-linear-attention`` 不同，安装后需检查 A5 发行包。


.. code:: bash

    git clone --recursive https://github.com/verl-project/verl.git
    # 仅在已克隆 Megatron-Bridge 时应用兼容性补丁
    if [ -d Megatron-Bridge ]; then
        git -C Megatron-Bridge apply --unidiff-zero \
            "$(pwd)/verl/docker/ascend/patches/megatron_bridge_qwen3_asr.patch"
    fi
    cd verl
    pip install -e .
    pip install -r requirements-npu.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/
    # 恢复 vLLM 所需的 Triton 版本
    pip install triton-ascend==3.6.0.post3 --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    # 安装 Ascend 950 对应的 FLA NPU 后端（FSDP 和 Megatron 均需要）
    pip install --upgrade --no-deps \
        "flash-linear-attention-npu-a5==26.11.0.dev20261126" \
        --index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly


.. code:: bash

   # 在当前 shell 中加载 CANN 和 ATB 环境
   source "${CANN_ENV:-/usr/local/Ascend/cann-9.3.0/set_env.sh}"
   source /usr/local/Ascend/nnal/atb/set_env.sh
   # 如果 te、superkernel、asc-op-compile-base 或 mindstudio-* 缺少依赖，请在当前环境中单独排查。
   python -m pip check
   pip show vllm vllm-ascend torch torch-npu triton-ascend flash-linear-attention-npu-a5
   python -c "import torch, torch_npu; assert torch.npu.is_available()"

日志过滤
^^^^^^^^^^^^^^^^^^^^^^^^
训练或推理均可按需使用以下变量过滤 Transformers 告警。应先验证环境，排查依赖或导入失败时先保持默认日志级别，避免隐藏有用的告警。

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error
