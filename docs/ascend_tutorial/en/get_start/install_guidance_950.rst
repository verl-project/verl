Ascend Installation Guide (Ascend 950PR&950DT products)
=======================================================
Last updated: 12/22/2026.


.. contents:: Contents
   :local:
   :depth: 2



Running, Compilation, and Network Prerequisites
-----------------------------------------------

The version table below describes the target source code build combinations, not a list of pre-installed packages in each container. Use the checkout that matches this document.
For driver/CANN mounting, torch/torch_npu pairing, the difference between Git refs and package versions, and restricted network configurations, refer to
`General Runtime Environment Prerequisites <install_guidance.rst>`_. ``triton-ascend`` and ``triton_ascend`` are normalized names for the same distribution
package; the Git tag ``v0.5.0`` may also produce a ``0.5.0+<commit>`` package version.
TransformerEngineNPU uses the ``transformer_engine`` module name. Verify it against the package version and source ref.

Prepare a separate Python 3.12 environment without replacing the system Python on the host machine. If uv is not installed, first install it following the
`uv installation guide <https://docs.astral.sh/uv/getting-started/installation/>`_,
and then create the common parent directory for the source code:

.. code:: bash

   export INSTALL_ROOT="${INSTALL_ROOT:-${HOME}/verl-950-build}"
   mkdir -p "$INSTALL_ROOT"
   cd "$INSTALL_ROOT"
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   python --version
   pip install "cmake>=3.26" ninja wheel pybind11 packaging "setuptools>=64" setuptools-scm

The compilation environment requires a C/C++ compiler, make, the corresponding Python development headers, and the CANN development toolkit for this hardware.
For Ubuntu, prepare ``build-essential``, ``python3-dev``, and so on. For openEuler, use the matching
``gcc``, ``gcc-c++``, ``make``, and Python development packages. The kernel headers are a prerequisite for the host machine driver and cannot be used to guarantee the Python version.
NPU kernels use CANN/AscendC, and the CUDA toolkit is not a prerequisite for building the NPU here. Before compilation, retrieve the Git submodules.
``--no-build-isolation`` uses the build packages in the current environment, and ``--no-deps`` indicates that dependencies must be installed beforehand.
The compilation time depends on the CPU and cache. Troubleshoot based on the first compilation error in the log, and do not directly attribute it to a missing package.

When GitCode/GitHub is unreachable, you can download the selected ref (including submodules) on a networked machine and transfer it. When the package source is unreachable, first prepare a wheelhouse that matches Python, the architecture, and CANN, then use
``pip install --no-index --find-links=/path/to/wheelhouse <package>``.
For TLS errors (including those from another domain after redirection), check DNS, proxy, CA, and system time. You can use ``PIP_CERT``
to specify the organization's trusted CA. Do not use skipping certificate verification as a substitute for calibrating the system clock.

Framework Backend Support
-------------------------

Currently, the NPU supports the deployment of the following common training and inference backends on Ascend 950PR&950DT products. You can directly obtain the published images by following our `Ascend Image Guide <dockerfile_build_guidance.rst>`_, or perform a custom installation based on the following instructions.

.. list-table::
   :header-rows: 1

   * - Inference engine
     - Training engine
   * - vLLM
     - FSDP/FSDP2/Megatron


Deployment Guide
----------------

1. Obtaining, building, and using Docker images
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Choose a prebuilt image for your hardware from the `latest daily builds <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_ on Quay.io.
For a specific date or release, browse the `nightly builds <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_ (kept for 30 days) or `all tags <https://quay.io/repository/ascend/verl?tab=tags>`_.

If you need to customize the environment, you can also build an image using the Dockerfile. For instructions on obtaining, building, and using the image, refer to
`Ascend Image Guide <dockerfile_build_guidance.rst>`_\ .

For example, the verl v0.9.1 image for 950 contains CANN 9.1.0 and vLLM 0.23.0:

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12-vllm


2. Custom installation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

============================ ========================= ==========================================================================================================
Dependencies                 Version                   Description                                                                                               
============================ ========================= ==========================================================================================================
HDK                          ``25.6.RC3.1``            NPU Hardware Driver and Firmware                                                                          
CANN                         ``9.3.0``                 CANN software helps developers develop and run AI services on the Ascend software and hardware platform.  
NNAL                         ``9.3.0``                 Neural network acceleration library that provides the ATB running environment                             
Python                       ``3.12``                  Python version                                                                                            
torch                        ``2.13.0``                PyTorch deep learning framework basic packages                                                            
torch_npu                    ``2.13.0.post1``          NPU PyTorch adaptation plugin                                                                             
torchvision                  ``0.28.0``                PyTorch image processing library                                                                          
torchaudio                   ``2.11.0``                PyTorch audio processing library                                                                          
triton-ascend                ``3.6.0.post3``           NPU Triton adaptation                                                                                     
flash-linear-attention-npu   ``26.11.0.dev20261126``   FLA NPU backend used by vLLM-Ascend                                                                       
transformers                 ``5.19.0``                The Hugging Face large model repository provides model architectures and pre-trained weights.             
xgrammar                     ``0.2.8``                 vLLM structured output dependencies                                                                       
vLLM                         ``0.34.0``                High-performance LLM inference and serving engine                                                         
vLLM-Ascend                  ``0.34.0rc1``             NPU vLLM Backend Adaptation                                                                               
Megatron-LM                  ``core_v0.18.2``          Large-scale distributed training framework                                                                
MindSpeed                    ``26.3.0_core_r0.18.0``   Megatron-LM adaptation and optimization components on Ascend NPU                                          
============================ ========================= ==========================================================================================================

.. note::

   MegatronAdaptor uses ``26.3.0_core_r0.18.0``.
   MindSpeed-Bridge uses ``26.3.0_v0.5.0``.
   TransformerEngineNPU uses ``26.3.0_release_v2.17``.
   MindSpeed-Ops uses ``26.3.0``.

   The ``flash-linear-attention-npu`` in the table corresponds to
   ``flash-linear-attention-npu-a5`` on Ascend 950PR&950DT products, with version
   ``26.11.0.dev20261126``.
   This component provides the FLA NPU backend for vLLM-Ascend and must be installed
   for both FSDP and Megatron installation methods.
   For installation commands, see "verl Dependency Installation" below.

   The runtime dependencies of this table are aligned with the `vLLM-Ascend 0.34.0 installation dependencies <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.34.0/requirements.txt>`_
   ; xgrammar uses the `vLLM 0.34.0 dependencies <https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt>`_.
   By using the Triton implementation provided by triton-ascend, you do not need to install the triton package separately.


The Megatron training backend also requires the following Bridge components:

.. list-table::
   :header-rows: 1

   * - Dependency
     - Version
     - Description
   * - Megatron-Bridge
     - ``v0.5.0``
     - Model construction and Hugging Face weight conversion
   * - MindSpeed-Bridge
     - ``26.3.0_v0.5.0``
     - Ascend adaptation of Megatron-Bridge


Preparations Before Installation (CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is a heterogeneous computing architecture on the NPU. The following are the installation instructions for the 950PR&DT series products on the ARM platform. Refer to the following instructions to download and install CANN. The 950 series HDK/driver is provided by the host machine image. Verify according to the actual version of the host machine. After installation, confirm that the driver version matches the CANN version,
or download and install from the `CANN community <https://www.hiascend.com/cann/download>`_ according to the system hardware model.

The following yum commands apply only to openEuler/RHEL-based **host machines** with corresponding 9.3.0 packages available,
and do not apply to Ubuntu application containers. First, configure the ascend repository using the code block below
(``sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache``),
then run ``yum list --showduplicates Ascend-cann-toolkit Ascend-cann-950-ops Ascend-cann-nnal`` to verify that all three packages provide version 9.3.0.
If the ascend repository is not configured, this command returns ``No matching Packages to list``.
If version 9.3.0 is not available, download the 9.3.0 installation package that matches your operating system and hardware from the CANN community above.
Do not use a symbolic link pointing to 9.1.0 as a replacement for the target runtime. The host machine driver should be installed outside the application container.

.. code:: bash


   # Install dependencies and configure the repository
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make python3-devel kernel-headers-$(uname -r) kernel-devel-$(uname -r)
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # Install the Toolkit. You can specify --install-path to customize the path.
   sudo yum install -y Ascend-cann-toolkit-9.3.0
   sudo yum install -y Ascend-cann-950-ops-9.3.0
   # Before installing NNAL, load the CANN environment and set ASCEND_TOOLKIT_HOME
   export CANN_ENV=/usr/local/Ascend/cann-9.3.0/set_env.sh
   test -r "$CANN_ENV"
   source "$CANN_ENV"
   sudo -E yum install -y Ascend-cann-nnal-9.3.0
   source /usr/local/Ascend/nnal/atb/set_env.sh
   # Verify the installation
   python3 -c "import acl;print(acl.get_soc_name())"


``acl.get_soc_name()`` should print the SoC name of the device. For example, some 950 systems output ``Ascend910_9392``. The specific value varies with the hardware and does not represent the CANN version. ``CANN_ENV`` must point to the installed 9.3.0 ``set_env.sh``. Verify the actual installed version before continuing. After installing PyTorch, verify ``import torch, torch_npu`` and ``torch.npu.is_available()`` in the same environment or container.

Source code installation
^^^^^^^^^^^^^^^^^^^^^^^^

Each backend in this file uses the following manual installation steps. The installation script entry point is the same as that in install_guidance.rst.

vLLM inference backend support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following commands install vLLM ``v0.34.0`` and the vLLM-Ascend ``releases/v0.34.0`` branch from source.
After installing all dependencies, run ``python -m pip check`` to check the dependencies, and then start the inference service and send test requests.

``VLLM_TARGET_DEVICE=empty`` indicates that CUDA kernels are not compiled, and the NPU backend is provided by the separately installed vLLM-Ascend; ``COMPILE_CUSTOM_KERNELS=1`` uses CANN to compile its AscendC kernels. Before obtaining the submodules and compiling, load the ATB environment for CANN and NNAL, and verify that ``npu-smi info`` works properly.


.. code:: bash

    #Install vllm
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    git checkout v0.34.0
    VLLM_TARGET_DEVICE=empty pip install -v -e .
    cd ..

    # Install vllm-ascend
    source "$CANN_ENV"
    source /usr/local/Ascend/nnal/atb/set_env.sh
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    git checkout releases/v0.34.0  # releases/v0.34.0 is a movable branch. To strictly match the version table, use the corresponding fixed tag.
    git submodule update --init --recursive
    pip install -r requirements.txt --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly --trusted-host repo.huaweicloud.com
    COMPILE_CUSTOM_KERNELS=1 pip install --no-build-isolation --no-deps -v -e .
    cd ..


Megatron Training Backend Support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   To use Megatron-Bridge ``v0.5.0`` with the Transformers ``5.19.0`` environment in this guide, apply the
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_.
   When Transformers provides the native Qwen3-ASR configuration, the patch skips the built-in AutoConfig,
   AutoModel, and AutoProcessor registration. This prevents the ``qwen3_asr`` duplicate registration error during import.
   The verl dependency installation command below applies this patch only to the existing Megatron-Bridge directory after cloning verl.
   Skip this step if you are only using FSDP. When using Megatron, place the Megatron-Bridge and verl source code directories in the same parent directory.

.. code:: bash

    # Download MindSpeed, switch to the specified commit-id, and download Megatron-related dependencies
    git clone https://gitcode.com/Ascend/MindSpeed.git
    cd MindSpeed && git checkout 26.3.0_core_r0.18.0 && cd ..
    git clone --depth 1 --branch core_v0.18.2 https://github.com/NVIDIA/Megatron-LM.git
    git clone --depth 1 --branch 26.3.0_core_r0.18.0 https://gitcode.com/ascend/MegatronAdaptor.git
    git clone --depth 1 --branch 26.3.0_release_v2.17 https://gitcode.com/ascend/TransformerEngineNPU.git
    git clone --depth 1 --branch 26.3.0 https://gitcode.com/ascend/MindSpeed-Ops.git
    git clone --depth 1 --branch 26.3.0_v0.5.0 https://gitcode.com/ascend/MindSpeed-Bridge.git
    git clone --depth 1 --branch v0.5.0 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git

    # Install Megatron and Ascend adaptation components
    pip install -e Megatron-LM
    pip install -e MegatronAdaptor
    pip install -e TransformerEngineNPU --no-build-isolation
    pip install -e MindSpeed
    pip install -e MindSpeed-Ops --no-build-isolation --no-deps
    pip install -r MindSpeed-Bridge/requirements.txt
    pip install -e MindSpeed-Bridge --no-deps
    pip install -e Megatron-Bridge --no-build-isolation --no-deps

    # MindSpeed-Bridge/requirements.txt pulls in an unpinned version of nvidia-resiliency-ext (up to 0.4.1),
    # while Megatron-LM core_v0.18.2 raises an AttributeError when accessing nvrx.__version__; uninstalling this package after installation restores the import
    pip uninstall -y nvidia-resiliency-ext

    # Restore inference dependency versions to avoid being overwritten during training dependency installation
    pip install torch==2.13.0 torch_npu==2.13.0.post1 torchvision==0.28.0 torchaudio==2.11.0 transformers==5.19.0 "xgrammar==0.2.8"

Installing verl dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When you clone the matching verl source code, you automatically obtain the tracked file ``docker/ascend/patches/megatron_bridge_qwen3_asr.patch``. You do not need to download it separately. When you copy the source code offline, retain this file. When you apply the patch commands for the adjacent directories below, all repositories must be located inside ``INSTALL_ROOT``.

The following NPU FLA package is different from the general ``flash-linear-attention`` package. Check the A5 package after installation.


.. code:: bash

    git clone --recursive https://github.com/verl-project/verl.git
    # Apply the compatibility patch only if Megatron-Bridge has been cloned
    if [ -d Megatron-Bridge ]; then
        git -C Megatron-Bridge apply --unidiff-zero \
            "$(pwd)/verl/docker/ascend/patches/megatron_bridge_qwen3_asr.patch"
    fi
    cd verl
    pip install -e .
    pip install -r requirements-npu.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/
    # Restore the Triton version required by vLLM
    pip install triton-ascend==3.6.0.post3 --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    # Install the FLA NPU backend for Ascend 950 (required by both FSDP and Megatron)
    pip install --upgrade --no-deps \
        "flash-linear-attention-npu-a5==26.11.0.dev20261126" \
        --index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly


.. code:: bash

   # Load the CANN and ATB environments in the current shell
   source "${CANN_ENV:-/usr/local/Ascend/cann-9.3.0/set_env.sh}"
   source /usr/local/Ascend/nnal/atb/set_env.sh
   # If te, superkernel, asc-op-compile-base, or mindstudio-* are missing dependencies, troubleshoot them separately in the current environment.
   python -m pip check
   pip show vllm vllm-ascend torch torch-npu triton-ascend flash-linear-attention-npu-a5
   python -c "import torch, torch_npu; assert torch.npu.is_available()"

Log filtering
^^^^^^^^^^^^^^^^^^^^^^^^
Both training and inference can use the following variables to filter Transformers warnings as needed. Verify the environment first. When troubleshooting dependency or import failures, keep the default log level to avoid hiding useful warnings.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error
