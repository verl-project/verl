Ascend Installation Guide (Ascend 950PR&950DT products)
===============================================================

Last updated: 11/17/2026.


.. contents:: Table of Contents
   :local:
   :depth: 2



Runtime, Build and Network Prerequisites
----------------------------------------

The tables below describe the target source-build combination, not packages
preinstalled in every container. Use a checkout matching this guide. Read the
`general runtime prerequisites <install_guidance.rst>`_ for driver/CANN mounts,
torch/torch_npu version checks, Git refs versus distribution versions, and
restricted-network setup. ``triton-ascend`` and ``triton_ascend`` are normalized
spellings of the same distribution name. Similarly, a Git tag ``v0.5.0`` may
produce a package version such as ``0.5.0+<commit>``. TransformerEngineNPU is
imported as ``transformer_engine``; query that distribution and its source ref.

Use a separate Python 3.12 environment rather than replacing the host's system
Python. Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_
first if it is not available, then prepare a common parent for source checkouts:

.. code:: bash

   export INSTALL_ROOT="${INSTALL_ROOT:-${HOME}/verl-950-build}"
   mkdir -p "$INSTALL_ROOT"
   cd "$INSTALL_ROOT"
   uv venv --python 3.12 --seed .venv
   source .venv/bin/activate
   python --version
   pip install "cmake>=3.26" ninja wheel pybind11 packaging "setuptools>=64" setuptools-scm

Compile inside an environment with a C/C++ compiler, make, Python development
headers and CANN development tools for the installed hardware. On Ubuntu the
host/container build prerequisites include ``build-essential`` and
``python3-dev``; on openEuler use the matching ``gcc``, ``gcc-c++``, ``make`` and
Python development packages. Kernel headers are host-driver prerequisites, not a
way to install the required Python version. NPU kernels use CANN/AscendC; a CUDA
toolkit is not the prerequisite for these NPU builds. Download Git submodules
before compiling. ``--no-build-isolation`` reuses the active environment's build
packages, and ``--no-deps`` requires dependencies to be installed beforehand.
Build time depends on CPU resources and cache state; consult the first compiler
error rather than treating every failure as a missing package.

For GitCode/GitHub restrictions, transfer the selected source refs (including
submodules) from a connected machine. For unavailable package indexes, prepare a
wheelhouse for the same Python, architecture and CANN stack, then install with
``pip install --no-index --find-links=/path/to/wheelhouse <package>``. Fix DNS,
proxy/CA settings and system time for TLS errors, including redirects to a
second hostname. Use ``PIP_CERT`` or your organization's trusted CA bundle when
required; do not bypass certificate validation to work around a wrong clock.

Framework Backend Support
--------------------------

Currently, the following common training and inference backends are supported for deployment on NPU for Ascend 950PR&950DT products. You can directly obtain published images from our `Ascend Image Guide <dockerfile_build_guidance.rst>`_ or perform a custom installation according to the instructions below.

.. list-table::
   :header-rows: 1

   * - Inference Engine
     - Training Engine
   * - vLLM
     - FSDP/FSDP2/Megatron


Deployment Guide
----------------

1. Docker Image Acquisition, Build, and Usage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We recommend using the prebuilt images available from
`quay.io/ascend/verl <https://quay.io/repository/ascend/verl?tab=tags&tag=latest>`_ to reduce environment setup and dependency installation work.
If you need a custom environment, you can build an image from the Dockerfile. For details on obtaining, building, and using images, refer to the
`Ascend Image Guide <dockerfile_build_guidance.rst>`_.

For example, the verl v0.9.1 image for 950 includes CANN 9.1.0 and vLLM 0.23.0:

.. code-block:: bash

   docker pull quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12-vllm


2. Custom Installation
~~~~~~~~~~~~~~~~~~~~~~~~

Key Version Support and Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

========================== ======================================== ============================================================
Dependency                 Version                                  Description
========================== ======================================== ============================================================
CANN                       ``9.2.1``                                CANN software that helps developers build and run AI services on the Ascend software and hardware platform
Python                     ``3.12``                                 Python version
torch                      ``2.10.0``                               PyTorch deep learning framework base package
torch_npu                  ``2.10.0.post7``                         NPU PyTorch adaptation plugin
torchvision                ``0.25.0``                               PyTorch image processing library
torchaudio                 ``2.10.0``                               PyTorch audio processing library
triton-ascend              ``3.6.0.post2``                          NPU Triton adaptation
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

   On Ascend 950PR&950DT products, the ``flash-linear-attention-npu`` entry
   refers to ``flash-linear-attention-npu-a5``, version ``26.9.1``.
   It provides the FLA NPU backend for vLLM-Ascend and is required for both
   FSDP and Megatron installations. See "verl Dependency Installation" below
   for the installation command.

   The runtime dependencies follow the
   `vLLM-Ascend 0.30.0 requirements <https://github.com/vllm-project/vllm-ascend/blob/releases/v0.30.0/requirements.txt>`_.
   xgrammar follows the `vLLM 0.30.0 dependency range <https://github.com/vllm-project/vllm/blob/v0.30.0/requirements/common.txt>`_.
   triton-ascend provides the Triton implementation; do not install the separate triton package.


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
     - ``26.2.0_v0.5.0``
     - Ascend adaptation of Megatron-Bridge


Pre-installation Preparation (CANN)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

CANN is the heterogeneous computing architecture on NPU. Below are the 950PR&DT installation instructions for the arm platform. Follow these commands to download and install HDK and CANN, or download and install from the `CANN Community <https://www.hiascend.com/en/cann/download>`_ based on your system hardware model.

The following yum commands are for openEuler/RHEL-like **hosts** with a
repository publishing the exact 9.2.1 packages. They do not apply to an Ubuntu
application container. Check package availability first with
``yum list --showduplicates Ascend-cann-toolkit Ascend-cann-950-ops``. If 9.2.1 is
not listed, download the 9.2.1 installer for your OS/hardware from the CANN
Community page above; do not substitute a 9.1.0 symlink for the target runtime.
Install host drivers outside the application container.

.. code:: bash


   # Install dependencies & configure source
   sudo yum makecache
   sudo yum install -y gcc gcc-c++ make python3-devel kernel-headers-$(uname -r) kernel-devel-$(uname -r)
   sudo curl https://repo.oepkgs.net/ascend/cann/ascend.repo -o /etc/yum.repos.d/ascend.repo && yum makecache
   # Install Toolkit; use --install-path to customize the installation path
   sudo yum install Ascend-cann-toolkit-9.2.1
   sudo yum install Ascend-cann-950-ops-9.2.1
   # Post-install verification
   export CANN_ENV=/usr/local/Ascend/cann-9.2.1/set_env.sh
   test -r "$CANN_ENV"
   source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.1/set_env.sh}"
   python3 -c "import acl;print(acl.get_soc_name())"


The ``acl.get_soc_name()`` check should print the installed device's SoC name
(for example, ``Ascend910_9392`` on some 950 systems); the exact name depends on
hardware and is not the CANN version. Adjust ``CANN_ENV`` to your installation's
9.2.1 ``set_env.sh`` and verify the actual installed version before continuing.
After installing PyTorch, verify ``import torch, torch_npu`` and
``torch.npu.is_available()`` inside the same environment/container.

Source Installation
^^^^^^^^^^^^^^^^^^^

vLLM Inference Backend Support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The commands below describe the 0.30.0 source build. Reinstalling FastAPI still leaves one of these revisions' requirements unsatisfied.
For a release combination with overlapping FastAPI requirements on the 950, follow the
`verl v0.9.1 build recipe for 950 <https://github.com/verl-project/verl/blob/e691cce10c3b4869b8502dd304564e0154bb0d50/docker/ascend/Dockerfile.ascend_9.1.0_a5_v0.9.1>`_
with its matching CANN 9.1.0, vLLM 0.23.0 and vLLM-Ascend sources.
When selecting other source revisions, check their FastAPI and Starlette requirements for overlap. After installation, run ``python -m pip check`` and send a request to the inference server.
A constraints file or ``--no-deps`` still leaves conflicting requirements in the installed package metadata.

``VLLM_TARGET_DEVICE=empty`` builds vLLM without CUDA kernels; vLLM-Ascend supplies the NPU backend and must be installed separately. ``COMPILE_CUSTOM_KERNELS=1`` compiles its AscendC kernels using CANN. Source CANN before submodule setup/build and verify ``npu-smi info``.


.. code:: bash

    # Install vllm
    git clone https://github.com/vllm-project/vllm.git
    cd vllm
    git checkout v0.30.0
    VLLM_TARGET_DEVICE=empty pip install -v -e .
    cd ..

    # Install vllm-ascend
    source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.1/set_env.sh}"
    git clone https://github.com/vllm-project/vllm-ascend.git
    cd vllm-ascend
    git checkout releases/v0.30.0
    git submodule update --init --recursive
    pip install -r requirements.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    COMPILE_CUSTOM_KERNELS=1 pip install --no-build-isolation --no-deps -v -e .
    cd ..


Megatron Training Backend Support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::

   Megatron-Bridge ``v0.5.0`` with the Transformers ``5.14.1`` environment used
   here requires
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/release/v0.10.0/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_.
   When Transformers already provides a native Qwen3-ASR configuration, the
   patch skips the vendored AutoConfig, AutoModel, and AutoProcessor
   registrations to avoid duplicate ``qwen3_asr`` registration errors during
   import. The verl dependency installation commands below apply the patch
   after cloning verl, if the Megatron-Bridge checkout exists. FSDP-only
   installations skip this step. For Megatron, keep both checkouts in the same
   parent directory.

.. code:: bash

    # Megatron
    git clone https://github.com/NVIDIA/Megatron-LM.git
    cd Megatron-LM
    git checkout core_v0.18.2
    pip install -e .
    cd ..

    # Install Ascend adapters for Megatron-LM core_v0.18.2
    git clone --depth 1 --branch 26.2.0_core_r0.18.0 https://gitcode.com/ascend/MegatronAdaptor.git
    pip install -e MegatronAdaptor
    git clone --depth 1 --branch 26.2.0_release_v2.17 https://gitcode.com/ascend/TransformerEngineNPU.git
    pip install -e TransformerEngineNPU --no-build-isolation

    # Install MindSpeed after MA and TENPU
    git clone https://gitcode.com/Ascend/MindSpeed.git
    cd MindSpeed
    git checkout 26.2.0_core_r0.18.0
    pip install -e .
    cd ..

    git clone --depth 1 --branch 26.2.0 https://gitcode.com/ascend/MindSpeed-Ops.git
    pip install -e MindSpeed-Ops --no-build-isolation --no-deps

    # Configure environment variables
    export PYTHONPATH="${INSTALL_ROOT}/Megatron-LM:${INSTALL_ROOT}/MindSpeed${PYTHONPATH:+:${PYTHONPATH}}"

    # Install Megatron-Bridge
    git clone --depth 1 --branch v0.5.0 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git
    # Megatron-Bridge is installed with --no-deps, so install its runtime dependencies first
    pip install comet-ml "flashinfer-python==0.6.8.post1" "flashinfer-cubin==0.6.8.post1" mlflow open-clip-torch timm
    pip install -e Megatron-Bridge --no-build-isolation --no-deps

    # Install MindSpeed-Bridge (26.2.0_v0.5.0)
    git clone --depth 1 --branch 26.2.0_v0.5.0 https://gitcode.com/ascend/MindSpeed-Bridge.git
    pip install -r MindSpeed-Bridge/requirements.txt
    pip install -e MindSpeed-Bridge --no-deps

    # Restore inference versions after installing training dependencies
    pip install torch==2.10.0 torch_npu==2.10.0.post7 torchvision==0.25.0 torchaudio==2.10.0 transformers==5.14.1 "xgrammar>=0.2.1,<1.0.0"

verl Dependency Installation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Cloning the matching verl revision obtains ``docker/ascend/patches/megatron_bridge_qwen3_asr.patch`` automatically; it is a tracked file, not a separate download. For an offline checkout, copy this file along with the source. Keep all repositories under ``INSTALL_ROOT`` when running the sibling-directory patch command.

The NPU FLA distribution below differs from the generic ``flash-linear-attention`` package; verify the A5 distribution is installed after setup.


.. code:: bash

    git clone --recursive --branch release/v0.10.0 https://github.com/verl-project/verl.git
    # Apply the compatibility patch only if Megatron-Bridge was cloned
    if [ -d Megatron-Bridge ]; then
        git -C Megatron-Bridge apply --unidiff-zero \
            "$(pwd)/verl/docker/ascend/patches/megatron_bridge_qwen3_asr.patch"
    fi
    cd verl
    pip install -e .
    pip install -r requirements-npu.txt --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/
    # Restore the Triton version required by vLLM
    pip install triton-ascend==3.6.0.post2 --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple/ --trusted-host triton-ascend.osinfra.cn
    # Install the FLA NPU backend for Ascend 950 (required for both FSDP and Megatron).
    pip install --no-deps "flash-linear-attention-npu-a5==26.9.1" \
        --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi


.. code:: bash

   # Activate the CANN environment first (or run in a shell that already sourced set_env.sh),
   # otherwise torch_npu import fails with libhccl.so not found.
   source "${CANN_ENV:-/usr/local/Ascend/cann-9.2.1/set_env.sh}"
   pip check
   pip show vllm vllm-ascend torch torch-npu triton-ascend flash-linear-attention-npu-a5
   python3 -c "import torch, torch_npu; assert torch.npu.is_available()"

Log Filtering
^^^^^^^^^^^^^

Optional for either training or inference: after verifying the environment, set the following variable to reduce Transformers warnings. Leave it unset while diagnosing dependency/import failures so useful warnings remain visible.

.. code:: bash

   export TRANSFORMERS_VERBOSITY=error
