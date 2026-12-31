Ascend Installation Guide
=========================

Last updated: 12/22/2026.

.. contents:: Contents
   :local:
   :depth: 2

Key Updates
-----------

-  2026/12/21: The latest image adjusts the target vLLM version to ``0.34.0``, aligns vLLM-Ascend
   with ``0.34.0rc1``, upgrades CANN to ``9.3.0``, and aligns torch / torch_npu with ``2.13.0`` /
   ``2.13.0.post1``, transformers with ``5.19.0``, xgrammar with ``0.2.8``,
   triton-ascend with ``3.6.0.post3``, and FLA NPU with ``26.11.0.dev20261126``.
   For training, MindSpeed / MegatronAdaptor aligns with ``26.3.0_core_r0.18.0``,
   TransformerEngineNPU aligns with ``26.3.0_release_v2.17``, MindSpeed-Ops aligns with ``26.3.0``,
   and Megatron-LM remains at ``core_v0.18.2``. The v0.10.0 image still retains the vLLM 0.30.0 dependency.
-  2026/11/03: This branch adjusts the target version of vLLM / vLLM-Ascend to ``0.30.0``,
   aligns torch_npu with ``2.10.0.post7``, transformers with ``5.16.1``, xgrammar with ``>=0.2.1,<1.0.0``,
   and uses ``3.6.0.post2`` for triton-ascend; Megatron-LM uses ``core_v0.18.2``; MindSpeed remains at ``core_r0.18.0``.
-  2026/08/29: Updated MindSpeed / Megatron-LM from ``core_r0.16.0`` to
   ``core_r0.18.0``\ . Deprecated mbridge and switched to Megatron-Bridge, with the Megatron-Bridge version being ``0.5.0``\ .
   Updated torch_npu to ``2.10.0.post4``\ .
-  2026/08/03: Updated vLLM / vLLM-Ascend from ``0.18.0`` to ``0.23.0``\ , and synchronously adjusted the corresponding basic environment versions of vLLM
   to torch ``2.10.0``\  and torch_npu ``2.10.0.post2``\ .
-  2026/05/13: Based on `PR
   #6291 <https://github.com/verl-project/verl/pull/6291>`__\ , updated vLLM /
   vLLM-Ascend from ``0.13.0`` to ``0.18.0``\ , and synchronously adjusted the corresponding basic environment versions of vLLM to torch ``2.9.0``\  and torch_npu
   ``2.9.0.post2``\ .
-  2025/12/11: Existing verl scenarios now support automatic identification of NPU device types. In principle, GPU
   scripts no longer need to explicitly set
   ``trainer.device=npu`` when running on Ascend; for new features, you can still set ``trainer.device``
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

Choose a prebuilt image for your hardware from the `latest daily builds <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_ on Quay.io.
For a specific date or release, browse the `nightly builds <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_ (kept for 30 days) or `all tags <https://quay.io/repository/ascend/verl?tab=tags>`_.

If you need a custom environment, you can also build the image yourself based on the Dockerfile. For methods to obtain, build, and use the image, refer to
`Ascend Image Guide <https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/dockerfile_build_guidance.html>`_\ .

The SGLang 1.0.0 image does not support A2 (910B). To use vLLM on A2, select ``latest-vllm-910b-ubuntu``. If you need SGLang, use the verl v0.9.1 release image that contains SGLang 0.5.10.

The following example pulls the verl v0.9.1 image for A3, which includes CANN 9.1.0 and vLLM 0.23.0:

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
CANN                         ``9.3.0``                                   CANN software helps developers develop and run AI services on the Ascend software and hardware platform.                                                                          
Python                       ``>=3.11, <3.13``\ , recommended ``3.12``                                                                                                                                                                                     
torch                        ``2.13.0``                                  PyTorch deep learning framework base package                                                                                                                                      
torch_npu                    ``2.13.0.post1``                            NPU PyTorch adaptation plugin                                                                                                                                                     
torchvision                  ``0.28.0``                                  PyTorch image processing library                                                                                                                                                  
torchaudio                   ``2.11.0``                                  PyTorch audio processing library                                                                                                                                                  
triton-ascend                ``3.6.0.post3``                             For NPU Triton adaptation, refer to the `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ for the installation command.  
flash-linear-attention-npu   ``26.11.0.dev20261126``                     FLA NPU backend used by vLLM-Ascend                                                                                                                                               
transformers                 ``5.19.0``                                  The Hugging Face large model library provides model architectures and pre-trained weights.                                                                                        
xgrammar                     ``0.2.8``                                   vLLM structured output dependencies                                                                                                                                               
vLLM                         ``0.34.0``                                  High-performance LLM inference and serving engine                                                                                                                                 
vLLM-Ascend                  ``0.34.0rc1``                               NPU vLLM Backend Adaptation                                                                                                                                                       
Megatron-LM                  ``core_v0.18.2``                            Large-scale distributed training framework                                                                                                                                        
MindSpeed                    ``26.3.0_core_r0.18.0``                     Adaptation and optimization components for Megatron-LM on Ascend NPU                                                                                                              
============================ =========================================== ==================================================================================================================================================================================

.. note::

   MegatronAdaptor uses ``26.3.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.3.0_v0.5.0``.
   TransformerEngineNPU uses ``26.3.0_release_v2.17``.
   MindSpeed-Ops uses ``26.3.0``.

   Install the ``flash-linear-attention-npu`` package in the table based on the hardware model. All versions are ``26.11.0.dev20261126``:
   Use ``flash-linear-attention-npu-a2`` for A2 and ``flash-linear-attention-npu-a3`` for A3.
   This component provides the FLA NPU backend for vLLM-Ascend. You must install it for both the FSDP and Megatron installation methods.

   This table aligns torch, torch_npu, torchvision, torchaudio, triton-ascend, and transformers with the `vLLM-Ascend 0.34.0 installation dependencies <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/requirements.txt>`_; xgrammar uses the `vLLM 0.34.0 dependencies <https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt>`_.
   This setup uses the Triton implementation provided by triton-ascend, so you do not need to install the triton package separately.
   vLLM and SGLang share ``requirements-npu.txt``; vLLM installs ``triton-ascend==3.6.0.post3`` after all dependencies are installed, while SGLang keeps the original dependency version.


Pre-installation Preparation (HDK & CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture for NPUs. The following are the installation instructions for the A3 on the ARM platform. Follow the instructions below to download and install HDK and CANN,
or download and install them from the `CANN community <https://www.hiascend.com/cann/download>`_ based on your system hardware model.

.. code:: bash

   # Configure user group
   sudo groupadd HwHiAiUser
   sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
   # Install dependencies and configure the repository
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make cmake patch python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r) 
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && sudo yum makecache
   # Install the NPU driver
   sudo yum install -y Atlas-A3-hdk-npu-driver-26.2.rc1
   # Install the Toolkit. You can specify --install-path to customize the installation path.
   sudo yum install -y Ascend-cann-toolkit-9.3.0
   sudo yum install -y Ascend-cann-A3-ops-9.3.0
   # Before installing nnal, enable the CANN environment first (set ASCEND_TOOLKIT_HOME)
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   sudo -E yum install -y Ascend-cann-nnal-9.3.0
   # Verify after installation
   python3 -c "import acl;print(acl.get_soc_name())"

Source Code Installation
^^^^^^^^^^^^^^^^^^^^^^^^

We provide a one-click deployment `installation script <https://github.com/verl-project/verl/blob/main/scripts/install_vllm_mcore_npu.sh>`__ based on conda. The script installs the environment step by step. If you encounter an installation error during the process, check the cause based on the error message for the current step. Alternatively, submit an issue to us, and we will resolve it as soon as possible.

.. note::

   When you enable the Megatron backend, the installation script automatically applies the
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_ to Megatron-Bridge ``v0.5.0``.
   In the Transformers ``5.19.0`` environment used in this document, the patch retains the existing native Qwen3-ASR registration.
   If the configuration is already registered, it skips the built-in AutoConfig, AutoModel, and AutoProcessor registrations.
   This prevents the ``qwen3_asr`` duplicate registration error when importing Megatron-Bridge.
   When running the installation script, keep this patch file in the cloned verl repository.
   The commands in this section depend on conda. Before running
   ``conda create -n verl-vllm-npu python=3.12 -y``, install conda or prepare an existing Python 3.12 environment.

   The installation script also installs the FLA NPU backend (version ``26.11.0.dev20261126``) required by vLLM-Ascend.
   Set ``FLA_NPU_DEVICE`` before running the script: use ``a2`` for A2 and ``a3`` for A3,
   which installs ``flash-linear-attention-npu-a2`` or ``flash-linear-attention-npu-a3``, respectively.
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
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

The Ascend Megatron dependency configuration is based on ``install_sglang_mcore_npu.sh``:
Megatron-LM, MindSpeed, and MegatronAdaptor use ``core_r0.18.0``,
and Megatron-Bridge uses ``v0.5.0``; MindSpeed-Bridge uses the default branch of the repository,
and currently no tag or commit is pinned. This script installs SGLang 0.5.10, and the dependency versions differ from those in the SGLang 1.0.0 image.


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

   The script only installs packages in a pre-activated environment and does not create or activate a conda environment. Install conda first, or use an existing Python 3.11 environment. The precompiled sgl-kernel-npu package used by the script corresponds to Python 3.11, torch 2.8.0, and CANN 8.5.0. The download URL defaults to A3 (``-a3-${ARCH}.zip``). Before running the script, A2 users must select the corresponding ``910b`` package (``-910b-${ARCH}.zip``) from the `2026.02.01 release <https://github.com/sgl-project/sgl-kernel-npu/releases/tag/2026.02.01>`_, or use the verl v0.9.1 SGLang release image for A2. For other Python configurations (for example, 3.12), you need to separately select or compile a wheel that matches the interpreter, torch, and CANN. This path installs ``triton-ascend==3.2.2`` through ``requirements-npu.txt`` and should not be directly replaced with the dependency version from the vLLM path.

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
