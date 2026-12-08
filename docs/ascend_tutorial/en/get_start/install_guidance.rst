Ascend Installation Guide
==========================

Last updated: 11/17/2026.

.. contents:: Table of Contents
   :local:
   :depth: 2

Key Updates
-----------

-  2026/11/03: This branch targets vLLM / vLLM-Ascend ``0.30.0`` and
   aligns torch_npu to ``2.10.0.post7``, transformers to ``5.14.1``, and xgrammar to ``>=0.2.1,<1.0.0``.
   triton-ascend uses ``3.6.0.post2``; Megatron-LM uses ``core_v0.18.2``; MindSpeed remains at ``core_r0.18.0``.
-  2026/08/29: Updated MindSpeed / Megatron-LM from ``core_r0.16.0`` to
   ``core_r0.18.0``. Deprecated mbridge in favor of Megatron-Bridge, with
   Megatron-Bridge version ``0.5.0``.
-  2026/08/03: Updated vLLM / vLLM-Ascend from ``0.18.0`` to ``0.23.0``, and
   synchronized the vLLM base environment versions to torch ``2.10.0``,
   torch_npu ``2.10.0.post2``.
-  2026/05/13: Per `PR
   #6291 <https://github.com/verl-project/verl/pull/6291>`__, updated vLLM /
   vLLM-Ascend from ``0.13.0`` to ``0.18.0``, and synchronized the vLLM base
   environment versions to torch ``2.9.0``, torch_npu
   ``2.9.0.post2``.
-  2025/12/11: verl existing scenarios now support automatic NPU device type
   detection. In principle, GPU scripts running on Ascend no longer need to
   explicitly set ``trainer.device=npu``; new features can still prioritize a
   specific device type by setting ``trainer.device``.

..

   [Note] The prerequisite for automatic NPU device type detection is that the
   runtime environment contains the ``torch_npu`` package. If ``torch_npu`` is
   not present in the environment, you still need to explicitly specify
   ``trainer.device=npu``.

Hardware Support
-----------------

Atlas A2 training products

Atlas A3 training products

..

   [Note] For software installation on Ascend 950PR&950DT products,
   refer to `Installation Guide (Ascend 950PR&950DT products) <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance_950.html>`_.


Framework Backend Support
--------------------------

Currently, the following common training and inference backends are supported for deployment on NPU. You can directly obtain published images from our `Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/dockerfile_build_guidance.html>`_ or perform a custom installation according to the instructions below.

.. list-table::
   :header-rows: 1

   * - Inference Engine
     - Training Engine
   * - vLLM
     - FSDP/FSDP2/Megatron
   * - SGLang
     - FSDP/FSDP2/Megatron

Runtime and Source Prerequisites
--------------------------------

Use a checkout that matches this documentation. Container images can contain an
older checkout: clone or mount the required source revision and run commands from
its repository root. Initialize recipe examples with
``git submodule update --init --recursive``.

Install the driver and firmware on the host. Containers must expose the required
NPU devices and driver libraries; install or mount a compatible CANN runtime
inside the container. Source the installed CANN ``set_env.sh`` in every shell
before starting Python or Ray, adjusting the installation path if necessary:

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   npu-smi info
   # After installing the matching torch / torch_npu pair:
   python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__); assert torch.npu.is_available()"

Missing ``libhccl.so`` means the CANN libraries or their environment are missing.
An undefined symbol in ``libtorch_npu.so`` can indicate mismatched torch and
torch_npu builds. Fix the installation before training; disabling backend autoload
does not make NPU execution work. Use separate environments for the vLLM and
SGLang combinations below.

The version tables describe source refs and target dependencies, not an inventory
of an arbitrary existing container. In particular, ``26.2.0_*`` entries for the
Ascend adapters are Git branches/tags, not necessarily the versions printed by
``pip show``. Verify the source ref with ``git -C <component-dir> describe --always --tags``
and ``git -C <component-dir> rev-parse HEAD`` as well as the installed package version.

The yum commands below target openEuler/RHEL-like hosts. On Ubuntu, use the CANN
installer and prerequisites for Ubuntu from the official download page; do not
run yum or install a host driver inside an application container. Install the
Python version in the selected backend's table separately from the system Python.

For restricted networks, download the selected source revision (including Git
submodules), wheels and datasets on a connected machine and transfer them to the
same environment that will run the commands. Existing local checkouts can be
reused after checking their revision. Configure your proxy and trusted CA bundle
for Git/pip if required; certificate errors should be fixed by correcting the
system clock and CA configuration.

Deployment Guide
----------------

1. Docker Image Acquisition, Build, and Usage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We recommend using the prebuilt images available from
`quay.io/ascend/verl <https://quay.io/repository/ascend/verl?tab=tags&tag=latest>`_ to reduce environment setup and dependency installation work.
If you need a custom environment, you can build an image from the Dockerfile. For details on obtaining, building, and using images, refer to the
`Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/dockerfile_build_guidance.html>`_.

For A2, use the 910b tag listed in the image guide. For example, the verl v0.9.1 image for A3 includes CANN 9.1.0 and vLLM 0.23.0:

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12-vllm


2. Custom Installation - vLLM + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

========================== ======================================== ============================================================
Dependency                 Version                                  Description
========================== ======================================== ============================================================
HDK                        ``26.2.rc1``                             NPU hardware driver and firmware
CANN                       ``9.2.1``                                CANN software that helps developers build and run AI services on the Ascend software and hardware platform
Python                     ``>=3.10, <3.13``, recommended ``3.12``
torch                      ``2.10.0``                               PyTorch deep learning framework base package
torch_npu                  ``2.10.0.post7``                         NPU PyTorch adaptation plugin
torchvision                ``0.25.0``                               PyTorch image processing library
torchaudio                 ``2.10.0``                               PyTorch audio processing library
triton-ascend              ``3.6.0.post2``                          NPU Triton adaptation; for the installation command, refer to the script `Installation Script <https://github.com/verl-project/verl/blob/release/v0.10.0/scripts/install_vllm_mcore_npu.sh>`_
flash-linear-attention-npu ``26.9.1``                               FLA NPU backend used by vLLM-Ascend
transformers               ``5.14.1``                               Hugging Face large model library, providing model architecture and pretrained weights
xgrammar                   ``>=0.2.1,<1.0.0``                       vLLM structured output dependency
vLLM                       ``0.30.0``                               High-performance LLM inference and serving engine
vLLM-Ascend                ``0.30.0``                               NPU vLLM backend adaptation
Megatron-LM                ``core_v0.18.2``                         Large-scale distributed training framework
MindSpeed                  ``26.2.0_core_r0.18.0``                  Megatron-LM adaptation and optimization component for Ascend NPU
========================== ======================================== ============================================================

.. note::

   MegatronAdaptor uses ``26.2.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.2.0_v0.5.0``.
   TransformerEngineNPU uses ``26.2.0_release_v2.17``.
   MindSpeed-Ops uses ``26.2.0``.

   The ``flash-linear-attention-npu`` entry refers to the package for your hardware,
   with version ``26.9.1`` for both: ``flash-linear-attention-npu-a2`` for A2
   and ``flash-linear-attention-npu-a3`` for A3.
   It provides the FLA NPU backend for vLLM-Ascend and is required for both
   FSDP and Megatron installations.

   torch, torch_npu, torchvision, torchaudio, triton-ascend, and transformers follow the
   `vLLM-Ascend 0.30.0 requirements <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/requirements.txt>`_.
   xgrammar follows the `vLLM 0.30.0 dependency range <https://github.com/vllm-project/vllm/blob/v0.30.0/requirements/common.txt>`_.
   triton-ascend provides the Triton implementation; do not install the separate triton package.
   vLLM and SGLang share ``requirements-npu.txt``. After all dependencies are installed, vLLM installs ``triton-ascend==3.6.0.post2``; SGLang retains its original dependency versions.


Pre-installation Preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is the heterogeneous computing architecture on NPU. Below are the A3 installation instructions for the arm platform. Follow these commands to download and install HDK and CANN, or download and install from the `CANN Community <https://www.hiascend.com/en/cann/download>`_ based on your system hardware model.

.. code:: bash

   # Configure user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies & configure source
   sudo yum makecache
   sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r)
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # Install NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-26.2.rc1
   # Install Toolkit; use --install-path to customize the installation path
   sudo yum install -y Ascend-cann-toolkit-9.2.1
   sudo yum install -y Ascend-cann-A3-ops-9.2.1
   # Post-install verification
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import acl;print(acl.get_soc_name())"

Source Installation
^^^^^^^^^^^^^^^^^^^^

We provide a conda-based one-stop `Installation Script <https://github.com/verl-project/verl/blob/release/v0.10.0/scripts/install_vllm_mcore_npu.sh>`_ that installs the environment step by step. If you encounter an installation error midway, check the error message of the current step for the cause, or leave us a message by opening an issue, and we will resolve it as soon as possible.

.. note::

   When the Megatron backend is enabled, the script automatically applies
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/release/v0.10.0/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_
   to Megatron-Bridge ``v0.5.0``. With the Transformers ``5.14.1`` environment
   used here, the patch preserves any native Qwen3-ASR registration and skips
   the vendored AutoConfig, AutoModel, and AutoProcessor registrations when the
   configuration is already registered. This prevents duplicate ``qwen3_asr``
   registration errors when importing Megatron-Bridge. Keep the patch file in
   the cloned verl repository when running the installation script.

   The script also installs the FLA NPU backend required by vLLM-Ascend (version ``26.9.1``).
   Set ``FLA_NPU_DEVICE`` before running it: ``a2`` for A2 or ``a3`` for A3,
   selecting ``flash-linear-attention-npu-a2`` or ``flash-linear-attention-npu-a3`` respectively.
   This dependency is installed for both FSDP and Megatron.

.. code:: bash

   # Note: On x86 platforms, pip requires an additional source. The command is as follows:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you customized the CANN path, modify the following enable commands accordingly.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-vllm-npu python=3.12 -y
   conda activate verl-vllm-npu
   git clone --recursive --branch release/v0.10.0 https://github.com/verl-project/verl.git
   # Select a2 or a3 for your hardware; this example uses A3.
   export FLA_NPU_DEVICE=a3
   bash verl/scripts/install_vllm_mcore_npu.sh
   # If you only need the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_vllm_mcore_npu.sh

Log Filtering
^^^^^^^^^^^^^

If transformers emits a large number of deprecated alias warnings, you can add an environment variable to filter out redundant logs.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error

3. Custom Installation - SGLang + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

============== ======================================== ===================
Dependency     Version                                  Description
============== ======================================== ===================
HDK            ``25.5.0``                               NPU hardware driver and firmware
CANN           ``>=8.5.0``                              CANN software that helps developers build and run AI services on the Ascend software and hardware platform
Python         ``3.11``                                 Python version
torch          ``2.8.0``                                PyTorch deep learning framework base package
torch_npu      ``2.8.0.post2``                          NPU PyTorch adaptation plugin
SGLang         ``v0.5.10``                              High-performance LLM inference engine
triton         ``3.5.0``                                Triton, used for writing custom operators
triton-ascend  ``3.2.2``                                NPU Triton adaptation; for the installation command, refer to the script `Installation Script <https://github.com/verl-project/verl/blob/release/v0.10.0/scripts/install_sglang_mcore_npu.sh>`_
transformers   ``5.10.4``                               Hugging Face large model library, providing model architecture and pretrained weights
Megatron-LM    ``core_r0.18.0``                         Large-scale distributed training framework
MindSpeed      ``core_r0.18.0``                         Megatron-LM adaptation and optimization component for Ascend NPU
============== ======================================== ===================

The Ascend Megatron dependency combination is based on ``install_sglang_mcore_npu.sh``:
Megatron-LM, MindSpeed, and MegatronAdaptor use ``core_r0.18.0``,
Megatron-Bridge uses ``v0.5.0``; MindSpeed-Bridge uses the repository default branch,
with no pinned tag or commit currently. The SGLang installation script and the current CI image build file use the same combination.


Pre-installation Preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is the heterogeneous computing architecture on NPU. Below are the A3 installation instructions for the arm platform. Follow these commands to download and install HDK and CANN, or download and install from the `CANN Community <https://www.hiascend.com/en/cann/download?versionId=680&ids=d803%2Ch0501%2Ch0601%2Ch0702>`_ based on your system hardware model.

.. code:: bash

   # Configure user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies & configure source
   sudo yum makecache
   sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r)
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # Install NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-25.5.0
   # Install Toolkit; use --install-path to customize the installation path
   sudo yum install -y Ascend-cann-toolkit-8.5.0
   sudo yum install -y Ascend-cann-A3-ops-8.5.0
   # Post-install verification
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   python3 -c "import acl;print(acl.get_soc_name())"

Source Installation
^^^^^^^^^^^^^^^^^^^^

We provide a conda-based one-stop `Installation Script <https://github.com/verl-project/verl/blob/release/v0.10.0/scripts/install_sglang_mcore_npu.sh>`_ that installs the environment step by step. If you encounter an installation error midway, check the error message of the current step for the cause, or leave us a message by opening an issue, and we will resolve it as soon as possible.

.. note::

   This script installs packages into the environment you activate beforehand;
   it does not create or activate conda environments itself. Install conda first,
   or use an existing Python 3.11 environment. The bundled sgl-kernel-npu release
   is built for Python 3.11, torch 2.8.0 and CANN 8.5.0. Its URL selects A3
   (``-a3-${ARCH}.zip``) by default. On A2, select the corresponding ``910b``
   asset (``-910b-${ARCH}.zip``) from the
   `2026.02.01 release <https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.02.01>`_
   before running the script, or use the A2 SGLang image.
   ``requirements-npu.txt`` supplies ``triton-ascend==3.2.2`` for this route;
   do not substitute the vLLM route's versions into this environment.

.. code:: bash

   # Note: On x86 platforms, pip requires an additional source. The command is as follows:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you customized the CANN path, modify the following enable commands accordingly.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-sgl-npu python=3.11 -y
   conda activate verl-sgl-npu
   git clone --recursive --branch release/v0.10.0 https://github.com/verl-project/verl.git
   # Install the matching base packages before resolving SGLang dependencies.
   pip install torch==2.8.0 torch_npu==2.8.0.post2 torchvision==0.23.0
   # A2 only: replace the installer's A3 wheel URL before running it.
   # sed -i 's/-cann8.5.0-a3-/-cann8.5.0-910b-/g' verl/scripts/install_sglang_mcore_npu.sh
   bash verl/scripts/install_sglang_mcore_npu.sh
   # If you only need the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_sglang_mcore_npu.sh

SGLang Usage Precautions
^^^^^^^^^^^^^^^^^^^^^^^^^

To support the SGLang backend on NPU, the following environment variables must be set:

.. code:: bash

   # Support multi-process on a single NPU card
   export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
   export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

   # Workaround: Ray cannot identify device availability using is_npu_available on the device side
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # Define based on the current device and the required number of cards
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   # in A3
   # export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

   # Required when enabling inference EP
   export SGLANG_DEEPEP_BF16_DISPATCH=1

Appendix
--------

Unsupported Ecosystem Libraries on Ascend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following ecosystem libraries are currently not supported on Ascend in verl:

+------------------+--------------------------------------------------+
| Software         | Description                                      |
+==================+==================================================+
| ``flash_attn``   | Does not support enabling flash attention        |
|                  | acceleration through a standalone ``flash_attn`` |
|                  | package; supported through transformers.         |
+------------------+--------------------------------------------------+
