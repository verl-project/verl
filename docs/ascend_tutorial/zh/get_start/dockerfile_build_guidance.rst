昇腾镜像说明
===================================

Last updated: 12/22/2026.


镜像获取与公开镜像地址
--------------------------

昇腾每天基于 `Dockerfile <https://github.com/verl-project/verl/tree/main/docker/ascend>`_ 构建 A2、A3 和 950 镜像，并发布到 ``quay.io/ascend/verl``。

* `最新每日构建镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_\ （例如 ``latest-vllm-a3-ubuntu``）
* `按日期归档的镜像 <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_\ （例如 ``nightly-YYYYMMDD-vllm-a3-ubuntu``，保留 30 天）
* `全部标签（含发布版本） <https://quay.io/repository/ascend/verl?tab=tags>`_

最新构建镜像名格式：latest-{推理后端}-{适用产品信息}-{操作系统}-{其他字段}

A3 vLLM 的最新镜像也可从国内 SWR 仓库拉取。

.. code-block:: bash
   :name: docker-image-vllm-a3

   export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-vllm-a3-ubuntu
   docker pull "$IMAGE"

verl release版本镜像名格式：{verl release版本号}-{CANN版本}-{TorchNPU版本}[-{适用产品信息}-{操作系统}]-{Python版本}[-{推理后端}-{其他字段}]

verl v0.9.1 的 vLLM 镜像使用 CANN 9.1.0、Python 3.12 和 vLLM 0.23.0，支持 ``linux/amd64`` 和 ``linux/arm64``。对应镜像名如下：

* A2：``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12-vllm``
* A3：``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12-vllm``
* Ascend 950PR&950DT系列产品：``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12-vllm``



镜像硬件支持
-----------------------------------

.. important::

   SGLang 1.0.0 镜像仅支持 A3 和 A5（950），不支持 A2（910B）。
   A2 使用 vLLM 时请选择 ``latest-vllm-910b-ubuntu``。如需 SGLang，
   请拉取包含 SGLang 0.5.10 的 verl v0.9.1 发布镜像：

   .. code-block:: bash

      docker pull quay.io/ascend/verl:verl-sglang-8.5.0-910b-ubuntu22.04-py3.11-v0.9.1

Atlas A2训练系列产品
  对应 ``Dockerfile.ascend_9.3.0_a2`` / ``latest-vllm-910b-ubuntu``

Atlas A3训练系列产品
  * ``Dockerfile.ascend_9.3.0_a3`` / ``latest-vllm-a3-ubuntu``
  * ``Dockerfile.ascend.sglang_9.1.0_a3`` / ``latest-sglang-a3-ubuntu``

Ascend 950PR&950DT系列产品
  * ``Dockerfile.ascend_9.3.0_a5`` / ``latest-vllm-950-ubuntu``
  * ``Dockerfile.ascend.sglang_9.1.0_a5`` / ``latest-sglang-950-ubuntu``

构建前需按对应的 CANN 版本核对最低驱动/固件版本要求。


当前 A2/A3/950 vLLM 的 Megatron 构建环境以 ``scripts/install_vllm_mcore_npu.sh`` 为基准：
Megatron-LM 使用 ``core_v0.18.2``，MindSpeed 使用 ``26.3.0_core_r0.18.0``，
MegatronAdaptor 使用 ``26.3.0_core_r0.18.0``，
Megatron-Bridge 使用 ``v0.5.0``；MindSpeed-Bridge 使用 ``26.3.0_v0.5.0``，
TransformerEngineNPU 使用 ``26.3.0_release_v2.17``；MindSpeed-Ops 使用 ``26.3.0``。

下表列出本分支 latest Dockerfile 的目标版本；镜像需要重新构建并验证。
``_v0.9.1`` 构建入口及对应镜像标签保留原依赖，安装 verl ``release/v0.9.1`` 源码；现有已发布镜像及历史 release 版本保持原样。

当前 A2/A3/950 vLLM latest Dockerfile 使用克隆仓库中的 ``requirements-npu.txt``，在安装 verl 后补装 ``triton-ascend==3.6.0.post3``。
例如，可在仓库根目录运行构建：``docker build -f docker/ascend/Dockerfile.ascend_9.3.0_a2 .``。

.. note::

   CANN 9.3.0 的 A2/A3/950 vLLM Dockerfile 会向 Megatron-Bridge ``v0.5.0`` 应用
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_。
   当 Transformers 已提供原生 Qwen3-ASR 配置时，补丁会跳过 Megatron-Bridge 内置的
   AutoConfig、AutoModel 和 AutoProcessor 注册，避免导入时出现 ``qwen3_asr`` 重复注册错误；
   否则保留原有的内置注册逻辑。

   构建时须以仓库根目录作为 Docker 构建上下文，以便 Dockerfile 复制该补丁。
   补丁在镜像构建时自动应用，使用构建后的容器无需再次手动应用。

vLLM 后端当前 Dockerfile 目标组件版本
----------------------------------------------------------------

========================== ==================== ======================================
组件                       A2/A3版本            Ascend 950PR&950DT系列产品
========================== ==================== ======================================
基础镜像                   Ubuntu 22.04         Ubuntu 22.04
Python                     3.12                 3.12
CANN                       9.3.0                9.3.0
torch                      2.13.0               2.13.0
torch_npu                  2.13.0.post1         2.13.0.post1
torchvision                0.28.0               0.28.0
torchaudio                 2.11.0               2.11.0
transformers               5.19.0               5.19.0
xgrammar                   0.2.8                0.2.8
vLLM                       0.34.0               0.34.0
vLLM-ascend                0.34.0rc1            0.34.0rc1
Megatron-LM                core_v0.18.2         core_v0.18.2
MindSpeed                  26.3.0_core_r0.18.0  26.3.0_core_r0.18.0
Megatron-Bridge            0.5.0                0.5.0
triton-ascend              3.6.0.post3          3.6.0.post3
flash-linear-attention-npu 26.11.0.dev20261126  26.11.0.dev20261126
========================== ==================== ======================================


SGLang 镜像版本
----------------------

A3 和 A5 的最新镜像使用 SGLang ``1.0.0``、CANN ``9.1.0``、Python ``3.12``、
torch ``2.10.0``、torch_npu ``2.10.0.post7`` 和 sgl-kernel-npu ``2026.11.0.post8``。

A2 和 A3 的 verl v0.9.1 发布镜像使用 SGLang ``0.5.10``、CANN ``8.5.0``、Python ``3.11``、
torch ``2.8.0``、torch_npu ``2.8.0.post2`` 和 sgl-kernel-npu ``2026.02.01``。


.. _ascend-dockerfile-list:

Dockerfile构建镜像脚本清单
---------------------------

**通用镜像**

============== ==================== ============== ==============================================================
设备类型         CANN基础镜像版本     推理后端        参考文件
============== ==================== ============== ==============================================================
A2              9.3.0                  vLLM            `Dockerfile.ascend_9.3.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a2>`_
A3              9.3.0                  vLLM            `Dockerfile.ascend_9.3.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a3>`_
950PR&950DT     9.3.0                  vLLM            `Dockerfile.ascend_9.3.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a5>`_
A2              9.2.1                  vLLM            `Dockerfile.ascend_9.2.1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a2>`_
A3              9.2.1                  vLLM            `Dockerfile.ascend_9.2.1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a3>`_
950PR&950DT     9.2.1                  vLLM            `Dockerfile.ascend_9.2.1_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a5>`_
A2              9.1.0                  vLLM            `Dockerfile.ascend_9.1.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a2>`_
A3              9.1.0                  vLLM            `Dockerfile.ascend_9.1.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a3>`_
950PR&950DT     9.1.0                  vLLM            `Dockerfile.ascend_9.1.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a5>`_
A3              9.1.0                  SGLang          `Dockerfile.ascend.sglang_9.1.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_9.1.0_a3>`_
950PR&950DT     9.1.0                  SGLang          `Dockerfile.ascend.sglang_9.1.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_9.1.0_a5>`_
A2              8.5.0                  vLLM            `Dockerfile.ascend_8.5.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a2>`_
A3              8.5.0                  vLLM            `Dockerfile.ascend_8.5.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a3>`_
A2              8.3.RC1                vLLM            `Dockerfile.ascend_8.3.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a2>`_
A3              8.3.RC1                vLLM            `Dockerfile.ascend_8.3.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a3>`_
A2              8.3.RC1                SGLang          `Dockerfile.ascend.sglang_8.3.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.3.rc1_a2>`_
A3              8.3.RC1                SGLang          `Dockerfile.ascend.sglang_8.3.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.3.rc1_a3>`_
A2              8.2.RC1                vLLM            `Dockerfile.ascend_8.2.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a2>`_
A3              8.2.RC1                vLLM            `Dockerfile.ascend_8.2.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a3>`_
============== ==================== ============== ==============================================================


**verl release版本镜像**

============== ==================== ============== ============== ==============================================================
设备类型         CANN基础镜像版本     推理后端        verl版本       参考文件                                
============== ==================== ============== ============== ==============================================================
A2              8.5.0                SGLang        v0.9.1         `Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1>`_
A3              8.5.0                SGLang        v0.9.1         `Dockerfile.ascend.sglang_8.5.0_a3_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.5.0_a3_v0.9.1>`_
A2              9.1.0                vLLM          release/v0.9.1 `Dockerfile.ascend_9.1.0_a2_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a2_v0.9.1>`_
A3              9.1.0                vLLM          release/v0.9.1 `Dockerfile.ascend_9.1.0_a3_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a3_v0.9.1>`_
950PR&950DT     9.1.0                vLLM          release/v0.9.1 `Dockerfile.ascend_9.1.0_a5_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a5_v0.9.1>`_
A2              9.0.0                vLLM          release/v0.8.0 `Dockerfile.ascend_9.0.0_a2_v0.8.0 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.0.0_a2_v0.8.0>`_
A3              9.0.0                vLLM          release/v0.8.0 `Dockerfile.ascend_9.0.0_a3_v0.8.0 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.0.0_a3_v0.8.0>`_
A2              8.5.0                vLLM          release/v0.7.1 `Dockerfile.ascend_8.5.0_a2_v0.7.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a2_v0.7.1>`_
A3              8.5.0                vLLM          release/v0.7.1 `Dockerfile.ascend_8.5.0_a3_v0.7.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a3_v0.7.1>`_
============== ==================== ============== ============== ==============================================================


**模型定制镜像**

============== ==================== ============== ============== ==============================================================
设备类型         CANN基础镜像版本     推理后端        模型           参考文件                            
============== ==================== ============== ============== ==============================================================
A2              8.5.2                vLLM          Qwen3.5        `Dockerfile.ascend_8.5.2_a2_qwen3-5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.2_a2_qwen3-5>`_
A3              8.5.2                vLLM          Qwen3.5        `Dockerfile.ascend_8.5.2_a3_qwen3-5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.2_a3_qwen3-5>`_
============== ==================== ============== ============== ==============================================================



**说明：**

* 推理后端为 ``vLLM`` 镜像中，vLLM、vLLM-ascend、MindSpeed、Megatron-LM、MegatronAdaptor、Megatron-Bridge、TransformerEngineNPU、MindSpeed-Ops、MindSpeed-Bridge、verl 为源码安装，源码位于镜像根目录 ``/`` 下。
* 推理后端为 ``SGLang`` 镜像中，SGLang、MindSpeed、Megatron-LM、MegatronAdaptor、Megatron-Bridge、TransformerEngineNPU、MindSpeed-Ops、MindSpeed-Bridge、verl 为源码安装，源码位于镜像根目录 ``/`` 下。


.. note::

   本文描述当前 checkout 中的 Dockerfile，不代表任意运行中容器的包清单。旧镜像可能不含当前安装脚本
   或 Dockerfile，需使用与本文档匹配的源码。上文 v0.9.1 发布镜像保留 vLLM 0.23.0，
   当前 latest 目标版本表使用 vLLM 0.34.0，v0.10.0 镜像保持 vLLM 0.30.0。``vllm-ascend`` 是单独的必要组件，
   Triton 不能替代它，安装后通过 ``pip show vllm-ascend`` 检查。

   进入容器后，source 已安装 CANN 的 ``set_env.sh``，并执行
   ``python -c "import torch, torch_npu; assert torch.npu.is_available()"`` 验证。
   若 CANN 来自宿主机而非镜像，还需将其安装目录与驱动一起挂载进容器。
   详情参见 `运行环境与源码前提 <install_guidance.rst>`_。

镜像构建命令示例
--------------------

在 verl 仓库根目录执行以下命令，以便 Docker 读取构建所需的补丁。
Dockerfile 将 verl 上游默认分支的源码及其子模块克隆到镜像的 ``/verl``，再从该目录安装 verl。

.. code-block:: bash
   :name: docker-build-vllm-a3

   docker build \
       -f docker/ascend/Dockerfile.ascend_9.2.1_a3 \
       --build-arg PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}" \
       -t "${IMAGE:-verl-ascend:9.2.1-a3}" .

.. code:: bash

   # 从仓库根目录构建 latest vLLM 镜像
   # {verl-root-path} 为 verl 源码仓库在本机的绝对路径；如尚未获取，可先执行 git clone https://github.com/verl-project/verl.git
   cd {verl-root-path}
   docker build -f docker/ascend/Dockerfile.ascend_9.3.0_a2 -t verl-ascend:9.3.0-a2 .

   # 发布版和 SGLang 镜像保留原有构建上下文
   cd {verl-root-path}/docker/ascend
   # vLLM (verl release/v0.9.1)
   docker build -f Dockerfile.ascend_9.1.0_a2_v0.9.1 -t verl-ascend:v0.9.1-9.1.0-a2 .
   # SGLang (verl v0.9.1)
   docker build -f Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1 -t verl-ascend-sglang:v0.9.1-8.5.0-a2 .

   # Query local images after build
   docker images

**说明：**

* 以 vLLM 的镜像为例，``Dockerfile.ascend_9.3.0_a2`` 为 Dockerfile 文件名，``verl-ascend:9.3.0-a2`` 中，verl-ascend 为自定义的镜像名称，9.3.0-a2 为自定义的镜像标签
* 构建 verl v0.9.1 镜像时，请使用带 ``_v0.9.1`` 后缀的 Dockerfile；A3 和 950PR&950DT 分别使用清单中对应的 ``a3`` 和 ``a5`` 文件。

容器启动命令模板
----------------

.. code:: bash

   docker run -dit \
       --ipc=host \
       --network host \
       --name {your_docker_name} \
       --privileged \
       -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
       -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
       -v /usr/local/sbin:/usr/local/sbin \
       -v /usr/sbin:/usr/sbin \
       -v /home:/home \
       -v /data:/data \
       {image_name}:{tag} \
       /bin/bash

**说明：**

* ``-v`` 的宿主机路径需确认已存在，docker 会在宿主机静默创建不存在的空目录并用它覆盖容器内同名路径；请把 ``-v /data:/data`` 换成目标机真实存在的数据目录
* 如需挂载其他本地路径到容器，请自行添加 ``-v <宿主机路径>:<容器内路径>``
* 建议将 ``{your_docker_name}`` 替换为具有实际意义的容器名称
* ``--privileged`` 参数授予容器扩展权限，请根据实际安全需求评估是否必要
* ``{image_name}:{tag}`` 请换成容器构建时对应的镜像名称与标签

启动容器
--------

.. code:: bash

   docker start {your_docker_name}

进入正在运行的容器
------------------

.. code:: bash

   docker exec -it {your_docker_name} bash


声明
--------------------
verl中提供的ascend相关Dockerfile、镜像皆为参考样例，可用于尝鲜体验，如在生产环境中使用请通过官方正式途径沟通，谢谢。
