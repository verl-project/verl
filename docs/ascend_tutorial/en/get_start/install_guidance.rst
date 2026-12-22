Ascend Installation Guide
=========================

Last updated: 12/22/2026.

.. contents:: Contents
   :local:
   :depth: 2

Key Updates
-----------

-  2026/11/03: This branch adjusts the target versions of vLLM / vLLM-Ascend to ``0.30.0``,
   aligns torch_npu with ``2.10.0.post7``, aligns transformers with ``5.16.1``, aligns xgrammar with ``>=0.2.1,<1.0.0``,
   and uses ``3.6.0.post2`` for triton-ascend; Megatron-LM uses ``core_v0.18.2``; MindSpeed remains ``core_r0.18.0``.
-  2026/08/29: This branch updated MindSpeed / Megatron-LM from ``core_r0.16.0`` to
   ``core_r0.18.0``\ . It deprecated mbridge and switched to Megatron-Bridge, with the Megatron-Bridge version being ``0.5.0``\ .
   It updated torch_npu to ``2.10.0.post4``\ .
-  2026/08/03: This branch updated vLLM / vLLM-Ascend from ``0.18.0`` to ``0.23.0``\ , and adjusted the corresponding basic environment versions for vLLM
   to torch ``2.10.0``\  and torch_npu ``2.10.0.post2``\ .
-  2026/05/13: According to `PR
   #6291 <https://github.com/verl-project/verl/pull/6291>`__\ , this branch updated vLLM /
   vLLM-Ascend from ``0.13.0`` to ``0.18.0``\ , and adjusted the corresponding basic environment versions for vLLM
   to torch ``2.9.0``\  and torch_npu
   ``2.9.0.post2``\ .
-  2025/12/11: Existing verl scenarios currently support automatic identification of NPU device types. In principle, GPU
   scripts no longer need to explicitly set
   ``trainer.device=npu``\  when running on Ascend. New features can still set ``trainer.device``
   to prioritize specifying the device type.

..

   [Note] The prerequisite for automatically recognizing the NPU device type is that the environment where the program runs contains
   the ``torch_npu`` package. If the environment does not contain ``torch_npu``, you must explicitly specify
   ``trainer.device=npu``.

Hardware Support
----------------

Atlas A2 training products

Atlas A3 training products

..

   [Note] For software installation of Ascend 950PR&950DT products, refer to `Installation Guide (Ascend 950PR&950DT products) <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance_950.html>`_.


Framework Backend Support
--------------------------

The current NPU supports the deployment of the following common training and inference backends. You can directly obtain the published images using our `Ascend image guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/dockerfile_build_guidance.html>`_, or perform a custom installation according to the following sections.

.. list-table::
   :header-rows: 1

   * - Inference engine
     - Training engine
   * - vLLM
     - FSDP/FSDP2/Megatron
   * - SGLang
     - FSDP/FSDP2/Megatron

Runtime Environment and Source Code Prerequisites
--------------------------------------------------

Use the source code that matches this document. The checkout inside the image may be outdated. You need to clone or mount the required version, and run commands in the repository root directory. For the recipe example, first run
``git submodule update --init --recursive``.

The driver and firmware are installed on the host machine. The container must map NPU devices and driver libraries, and install or mount compatible CANN within the container.
Before starting Python or Ray each time, source the ``set_env.sh`` script of the installed CANN in the current shell,
adjusting the path according to the actual installation location:

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   npu-smi info
   # Verify after installing the matching torch / torch_npu:
   python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__); assert torch.npu.is_available()"

A missing ``libhccl.so`` indicates that the CANN library or environment variables are not fully configured; the undefined symbol in ``libtorch_npu.so``
may also be caused by a build mismatch between torch and torch_npu. After fixing the installation, retrain the model. Disabling backend auto-loading does not allow NPU training to run normally.
The dependency combinations of vLLM and SGLang should be installed in separate environments.

The version table describes the target dependencies and source code refs. It does not represent the package manifest of any existing container. For the Ascend adaptation component, ``26.2.0_*`` is a Git branch or tag. It may not equal the release package version displayed by ``pip show``. In addition to the package version, verify the source code version by running ``git -C <component-dir> describe --always --tags`` and ``git -C <component-dir> rev-parse HEAD``.

The following yum commands apply to openEuler/RHEL host machines. For Ubuntu, use the corresponding installation packages and prerequisites according to the official download page,
and do not run yum or install host machine drivers inside the application container. Prepare the Python version required by the backend version table separately; do not rely on the system Python version.

If the network is restricted, download the selected version of the source code (including Git submodules), wheels, and datasets on a networked machine. Then, transfer them to the environment where you run the commands.
You can reuse existing local repositories after verifying the version. Configure the proxy and trusted CA for Git/pip as needed; resolve certificate errors by calibrating the system clock and configuring CA certificates.

Deployment Guide
----------------

1. Obtaining, building, and using Docker images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We recommend using the existing image provided by `quay.io/ascend/verl <https://quay.io/repository/ascend/verl?tab=tags&tag=latest>`_ first to reduce environment configuration and dependency installation effort.
If you need a custom environment, you can also build the image yourself based on the Dockerfile. For methods to obtain, build, and use the image, refer to
`Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/dockerfile_build_guidance.html>`_\ .

The SGLang 1.0.0 images do not support A2 (910B). On A2, use ``latest-vllm-910b-ubuntu``
for vLLM or the verl v0.9.1 release image with SGLang 0.5.10.

The following example pulls the verl v0.9.1 image for A3 with CANN 9.1.0 and vLLM 0.23.0:

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12-vllm


2. Custom Installation - vLLM + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

============================ =========================================== ==================================================================================================================================================================================
Dependencies                 Version                                     Description                                                                                                                                                                       
============================ =========================================== ==================================================================================================================================================================================
HDK                          ``26.2.rc1``                                NPU Hardware Driver and Firmware                                                                                                                                                  
CANN                         ``9.2.1``                                   CANN software helps developers develop and run AI services on the Ascend software and hardware platform.                                                                          
Python                       ``>=3.10, <3.13``\ , recommended ``3.12``                                                                                                                                                                                     
torch                        ``2.10.0``                                  PyTorch deep learning framework base package                                                                                                                                      
torch_npu                    ``2.10.0.post7``                            NPU PyTorch adaptation plugin                                                                                                                                                     
torchvision                  ``0.25.0``                                  PyTorch image processing library                                                                                                                                                  
torchaudio                   ``2.10.0``                                  PyTorch audio processing library                                                                                                                                                  
triton-ascend                ``3.6.0.post2``                             For NPU Triton adaptation, refer to the `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ for the installation command.  
flash-linear-attention-npu   ``26.10.0``                                 FLA NPU backend used by vLLM-Ascend                                                                                                                                               
transformers                 ``5.16.1``                                  The Hugging Face large model library provides model architectures and pre-trained weights.                                                                                        
xgrammar                     ``>=0.2.1,<1.0.0``                          vLLM structured output dependencies                                                                                                                                               
vLLM                         ``0.30.0``                                  High-performance LLM inference and serving engine                                                                                                                                 
vLLM-Ascend                  ``0.30.0``                                  NPU vLLM Backend Adaptation                                                                                                                                                       
Megatron-LM                  ``core_v0.18.2``                            Large-scale distributed training framework                                                                                                                                        
MindSpeed                    ``26.2.0_core_r0.18.0``                     Adaptation and optimization components for Megatron-LM on Ascend NPU                                                                                                              
============================ =========================================== ==================================================================================================================================================================================

.. note::

   MegatronAdaptor uses ``26.2.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.3.0_v0.5.0``.
   TransformerEngineNPU uses ``26.2.0_release_v2.17``.
   MindSpeed-Ops uses ``26.2.0``.

   The ``flash-linear-attention-npu`` in the table is installed based on the hardware model, and the version is ``26.10.0``:
   For A2, use ``flash-linear-attention-npu-a2``; for A3, use ``flash-linear-attention-npu-a3``.
   This component provides the FLA NPU backend for vLLM-Ascend, and must be installed for both FSDP and Megatron installation methods.

This table aligns torch, torch_npu, torchvision, torchaudio, triton-ascend, and transformers according to the `vLLM-Ascend 0.30.0 installation dependencies <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/requirements.txt>`_; xgrammar uses the `vLLM 0.30.0 dependency range <https://github.com/vllm-project/vllm/blob/v0.30.0/requirements/common.txt>`_.
   This setup uses the Triton implementation provided by triton-ascend; you do not need to install the triton package separately.
   vLLM and SGLang share ``requirements-npu.txt``; vLLM additionally installs ``triton-ascend==3.6.0.post2`` after all dependencies are installed, and SGLang keeps the original dependency version.


Pre-installation Preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture for NPUs. The following are the installation instructions for the A3 on the ARM platform. Follow the instructions below to download and install HDK and CANN,
or download and install them from the `CANN community <https://www.hiascend.com/cann/download>`_ based on your system hardware model.

.. code:: bash

   # Configure the user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies and configure the source
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make cmake patch python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # Install the NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-26.2.rc1
   # Install the Toolkit. You can specify --install-path for a custom path.
   sudo yum install -y Ascend-cann-toolkit-9.2.1
   sudo yum install -y Ascend-cann-A3-ops-9.2.1
   # Before installing nnal, enable the CANN environment first (set ASCEND_TOOLKIT_HOME)
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   sudo -E yum install -y Ascend-cann-nnal-9.2.1
   # Verify after installation
   python3 -c "import acl;print(acl.get_soc_name())"

Source Code Installation
^^^^^^^^^^^^^^^^^^^^^^^^

We provide a one-click deployment `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ based on conda. The script installs the environment step by step. If you encounter an installation error during the process, check the cause based on the error message for the current step. Alternatively, submit an issue to us, and we will resolve it as soon as possible.

.. note::

   When the Megatron backend is enabled, the installation script automatically applies
   the `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_ to Megatron-Bridge ``v0.5.0``.
   In the Transformers ``5.16.1`` environment used in this document, the patch preserves the existing native Qwen3-ASR registration,
   and skips the built-in AutoConfig, AutoModel, and AutoProcessor registrations when the configuration is already registered,
   preventing the ``qwen3_asr`` duplicate registration error when importing Megatron-Bridge.
   When running the installation script, keep the patch file in the cloned verl repository.
   The commands in this section depend on conda. Install conda first (or prepare an existing Python 3.12 environment), and then run
   ``conda create -n verl-vllm-npu python=3.12 -y``.

   The installation script also installs the FLA NPU backend (version ``26.10.0``) required by vLLM-Ascend.
   Before running the script, set ``FLA_NPU_DEVICE``: use ``a2`` for A2 and ``a3`` for A3,
   to install ``flash-linear-attention-npu-a2`` or ``flash-linear-attention-npu-a3``, respectively.
   Both the FSDP and Megatron installation methods install this dependency.

.. code:: bash

   # Note: When installing on the x86 platform, you need to configure an additional source for pip. The command is as follows:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you have customized the CANN path, modify the following enable command based on the custom path.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-vllm-npu python=3.12 -y
   conda activate verl-vllm-npu
   git clone --recursive https://github.com/verl-project/verl.git
   # Select a2 or a3 based on the actual hardware. The following uses A3 as an example.
   export FLA_NPU_DEVICE=a3
   bash verl/scripts/install_vllm_mcore_npu.sh
   # If you only need to use the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_vllm_mcore_npu.sh

Log Filtering
^^^^^^^^^^^^^^^^^^^^^^^^
When using transformers, if a large number of deprecation alias warnings appear, you can add an environment variable to filter redundant logs.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error

3. Custom installation - SGLang + FSDP/Megatron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

=============== ==================================== =================================================================================================================================================================================
Dependencies    Version                              Description                                                                                                                                                                      
=============== ==================================== =================================================================================================================================================================================
HDK             ``25.5.0``                           NPU Hardware Driver and Firmware                                                                                                                                                 
CANN            ``>=8.5.0``                          CANN software helps developers develop and run AI services on the Ascend software and hardware platform.                                                                         
Python          ``>=3.12``\ , recommended ``3.12``                                                                                                                                                                                    
torch           ``2.8.0``                            PyTorch deep learning framework base package                                                                                                                                     
torch_npu       ``2.8.0.post2``                      NPU PyTorch adaptation plugin                                                                                                                                                    
SGLang          ``v0.5.10``                          High-performance LLM inference engine                                                                                                                                            
triton          ``3.5.0``                            Triton, for writing custom operators                                                                                                                                             
triton-ascend   ``3.2.2``                            For NPU Triton adaptation, refer to the `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__ for installation commands.  
transformers    ``5.10.4``                           The Hugging Face large model repository provides model architectures and pre-trained weights.                                                                                    
Megatron-LM     ``core_r0.18.0``                     Large-scale distributed training framework                                                                                                                                       
MindSpeed       ``core_r0.18.0``                     Adaptation and optimization components for Megatron-LM on Ascend NPU                                                                                                             
=============== ==================================== =================================================================================================================================================================================

The Ascend Megatron dependency combination is based on ``install_sglang_mcore_npu.sh``:
Megatron-LM, MindSpeed, and MegatronAdaptor use ``core_r0.18.0``,
Megatron-Bridge uses ``v0.5.0``; MindSpeed-Bridge uses the default branch of the repository,
and currently does not use a fixed tag or commit. This script installs SGLang 0.5.10 and uses different dependencies from the SGLang 1.0.0 images.


Pre-installation Preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture on NPUs. The following are the A3 installation instructions for the ARM platform. Refer to the following instructions to download and install HDK and CANN. Alternatively, download and install them from the `CANN community <https://www.hiascend.com/cann/download?versionId=680&ids=d803%2Ch0501%2Ch0601%2Ch0702>`_ based on your system hardware model.

.. code:: bash

   # Configure the user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies and configure the repository
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make cmake patch python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # Install the NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-25.5.0
   # Install the Toolkit. You can specify --install-path to customize the installation path.
   sudo yum install -y Ascend-cann-toolkit-8.5.0
   sudo yum install -y Ascend-cann-A3-ops-8.5.0
   # Before installing nnal, enable the CANN environment (set ASCEND_TOOLKIT_HOME)
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   sudo -E yum install -y Ascend-cann-nnal-8.5.0
   # Verify after installation
   python3 -c "import acl;print(acl.get_soc_name())"

Source Code Installation
^^^^^^^^^^^^^^^^^^^^^^^^

We provide a conda-based one-click deployment `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_sglang_mcore_npu.sh>`__. The script installs the environment step by step. If you encounter an installation error during the process, check the cause based on the error message of the current step. Alternatively, leave us a message through an issue. We will resolve it as soon as possible.

.. note::

   The script only installs packages in a pre-activated environment and does not create or activate a conda environment. Install conda first,
   or use an existing Python 3.11 environment. The pre-compiled sgl-kernel-npu package used by the script corresponds to Python 3.11,
   torch 2.8.0, and CANN 8.5.0, and the download URL defaults to A3 (``-a3-${ARCH}.zip``).
   Before running the script, A2 users need to select from
   `2026.02.01 release <https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.02.01>`_
   the corresponding ``910b`` package (``-910b-${ARCH}.zip``), or use the verl v0.9.1 SGLang image for A2.
   For other Python configurations (for example, 3.12), you need to separately select or compile a wheel that matches the interpreter, torch, and CANN.
   This path installs ``triton-ascend==3.2.2`` through ``requirements-npu.txt``,
   and you should not directly replace it with the vLLM path dependency version.

.. code:: bash

   # Note: When installing on the x86 platform, pip requires an additional source. Use the following command:
   # pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
   # Enable the CANN environment. If you have customized the CANN path, modify the following enable command according to your custom path.
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   conda create -n verl-sgl-npu python=3.11 -y
   conda activate verl-sgl-npu
   git clone --recursive https://github.com/verl-project/verl.git
   # Before resolving SGLang dependencies, install the matching base packages.
   pip install torch==2.8.0 torch_npu==2.8.0.post2 torchvision==0.23.0
   # For A2 only: Before execution, replace the A3 wheel URL in the script with the next line (uncomment and execute).
   # sed -i 's/-cann8.5.0-a3-/-cann8.5.0-910b-/g' verl/scripts/install_sglang_mcore_npu.sh
   bash verl/scripts/install_sglang_mcore_npu.sh
   # If you only need to use the FSDP backend
   # USE_MEGATRON=0 bash verl/scripts/install_sglang_mcore_npu.sh

Precautions for Using SGLang
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When using the SGLang backend on the NPU, you must add the following environment variables:

.. code:: bash

   # Support multi-process on a single NPU device
   export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
   export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

   # Work around the issue where Ray cannot detect device availability through the is_npu_available interface on the device side
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

   # Define based on the current device and the required number of devices
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   # in A3
   # export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

   # Required when enabling inference EP
   export SGLANG_DEEPEP_BF16_DISPATCH=1

Appendix
----------------

Notes on ecosystem libraries that Ascend does not currently support
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following ecosystem libraries are not currently supported by Ascend in verl:

+------------------+--------------------------------------------------+
| Software         | Description                                      |
+==================+==================================================+
| ``flash_attn``   | Flash attention acceleration is not supported    |
|                  | through a standalone ``flash_attn`` package. It  |
|                  | is supported through transformers.               |
+------------------+--------------------------------------------------+
