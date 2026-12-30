Source Code Installation Based on the CANN Base Image
============================================================

Last updated: 11/26/2026.

This guide installs verl from source on an ARM64 host machine of Atlas A3 training products, using CANN and
NNAL/ATB from the Ubuntu 22.04 base image. For using an image with pre-installed verl and inference backend, refer to
:doc:`Ascend Image Guide <dockerfile_build_guidance>`.

1. Check the host machine
-------------------------

First, follow the :doc:`Ascend Installation Guide <install_guidance>` to prepare the driver and firmware that match CANN, and check the architecture, devices, and Docker on the host machine.

.. code-block:: bash

   uname -m
   npu-smi info
   docker version

Confirm that the architecture is ``aarch64`` and the device health status is ``OK``. The example uses eight logical devices. Mount them in pairs based on your allocated devices.

2. Select a base image based on the inference backend
------------------------------------------------------------

Execute only the set of commands for the selected backend. FSDP2 and Megatron for the same backend use the same base image.

**vLLM：**

.. code-block:: bash
   :name: container-image-vllm

   export IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.1-a3-ubuntu22.04-py3.12
   docker pull "$IMAGE"

**SGLang：**

.. code-block:: bash
   :name: container-image-sglang

   export IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-a3-ubuntu22.04-py3.11
   docker pull "$IMAGE"

3. Start the container
----------------------

The following example uses logical devices 0–7 of the host machine. Adjust all
``--device /dev/davinciN`` parameters according to the devices assigned to you; the driver and ``npu-smi`` paths should also match those on the host machine.

.. code-block:: bash

   mkdir -p "$HOME/.cache/verl-ascend"
   docker run --rm -it \
       --name verl-source-install \
       --shm-size=16g \
       --device /dev/davinci0 \
       --device /dev/davinci1 \
       --device /dev/davinci2 \
       --device /dev/davinci3 \
       --device /dev/davinci4 \
       --device /dev/davinci5 \
       --device /dev/davinci6 \
       --device /dev/davinci7 \
       --device /dev/davinci_manager \
       --device /dev/devmm_svm \
       --device /dev/hisi_hdc \
       -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
       -v /usr/local/dcmi:/usr/local/dcmi:ro \
       -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
       -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
       -v "$HOME/.cache/verl-ascend:/root/.cache" \
       --workdir /workspace \
       "$IMAGE" bash

When you exit, ``--rm`` deletes the container, but the cache on the host machine is retained. To retain the installation environment, remove ``--rm`` when creating the container.

4. Prepare system dependencies and Conda in the container
------------------------------------------------------------

Run all subsequent commands as root inside the container. First, install the compilation and download tools:

.. code-block:: bash
   :name: container-prerequisites-ubuntu

   apt-get update
   apt-get install -y gcc g++ cmake libnuma-dev wget git curl unzip build-essential ca-certificates

If Conda is already installed, load its ``etc/profile.d/conda.sh``. For a first-time installation, run the following command to install Miniforge to a new directory.

.. code-block:: bash
   :name: container-conda

   curl -fL -o Miniforge3.sh \
       "https://github.com/conda-forge/miniforge/releases/download/26.9.4-1/Miniforge3-$(uname)-$(uname -m).sh"
   bash Miniforge3.sh -b -p "$HOME/miniforge3"
   source "$HOME/miniforge3/etc/profile.d/conda.sh"
   conda --version

Confirm that the installed CANN, ATB, and devices are available in the container:

.. code-block:: bash

   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   source /usr/local/Ascend/nnal/atb/set_env.sh
   npu-smi info

5. Perform source installation and Quick Start
------------------------------------------------------------

In the ``/workspace`` directory of the container, select the training backend. FSDP2 uses ``export USE_MEGATRON=0``,
and Megatron uses ``export USE_MEGATRON=1``. In the :doc:`Ascend installation guide <install_guidance>`,
execute the complete "source installation" code block for the selected inference backend (vLLM or SGLang).

After the installation is complete, keep the Conda environment activated, navigate to ``/workspace/verl``, follow the
:doc:`Ascend quick start guide <quick_start>` to prepare Qwen3-0.6B and GSM8K, and run the training script for your selected combination.
