Ascend Image Description
===================================

Last updated: 12/22/2026.


Obtaining Images and Public Image Addresses
-------------------------------------------

Ascend builds images for A2, A3, and 950 daily using the `Ascend Dockerfiles <https://github.com/verl-project/verl/tree/main/docker/ascend>`_ and publishes them to ``quay.io/ascend/verl``.

* `Latest daily builds <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:latest->`_ (e.g., ``latest-vllm-a3-ubuntu``)
* `Nightly builds by date <https://quay.io/repository/ascend/verl?tab=tags&filter_tag_name=like:nightly->`_ (e.g., ``nightly-YYYYMMDD-vllm-a3-ubuntu``, kept for 30 days)
* `All tags, including releases <https://quay.io/repository/ascend/verl?tab=tags>`_

The latest build image name format is: latest-{inference backend}-{applicable product information}-{operating system}-{other fields}

You can also pull the latest A3 vLLM image from the domestic SWR repository.

.. code-block:: bash
   :name: docker-image-vllm-a3

   export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-vllm-a3-ubuntu
   docker pull "$IMAGE"

The verl release image name format is: {verl release version number}-{CANN version}-{TorchNPU version}[-{applicable product information}-{operating system}]-{Python version}[-{inference backend}-{other fields}]

The vLLM image for verl v0.9.1 uses CANN 9.1.0, Python 3.12, and vLLM 0.23.0, and supports ``linux/amd64`` and ``linux/arm64``. The corresponding image names are as follows:

* A2: ``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-910b-ubuntu22.04-py3.12-vllm``
* A3: ``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-a3-ubuntu22.04-py3.12-vllm``
* Ascend 950PR&950DT products: ``quay.io/ascend/verl:v0.9.1-cann9.1.0-torch_npu2.10.0.post4-950-ubuntu22.04-py3.12-vllm``



Image hardware support
-----------------------------------

.. important::

   The SGLang 1.0.0 image supports only A3 and A5 (950), and does not support A2 (910B).
   When using vLLM on A2, select ``latest-vllm-910b-ubuntu``. If you need SGLang,
   pull the verl v0.9.1 release image that contains SGLang 0.5.10:

   .. code-block:: bash

      docker pull quay.io/ascend/verl:verl-sglang-8.5.0-910b-ubuntu22.04-py3.11-v0.9.1

Atlas A2 training products
  Corresponds to ``Dockerfile.ascend_9.3.0_a2`` / ``latest-vllm-910b-ubuntu``

Atlas A3 training products
  * ``Dockerfile.ascend_9.3.0_a3`` / ``latest-vllm-a3-ubuntu``
  * ``Dockerfile.ascend.sglang_9.1.0_a3`` / ``latest-sglang-a3-ubuntu``

Ascend 950PR&950DT products
  * ``Dockerfile.ascend_9.3.0_a5`` / ``latest-vllm-950-ubuntu``
  * ``Dockerfile.ascend.sglang_9.1.0_a5`` / ``latest-sglang-950-ubuntu``

Before building, check the minimum driver and firmware version requirements according to the corresponding CANN version.


The current Megatron build environment for A2/A3/950 vLLM is based on ``scripts/install_vllm_mcore_npu.sh``:
Megatron-LM uses ``core_v0.18.2``, MindSpeed uses ``26.3.0_core_r0.18.0``,
MegatronAdaptor uses ``26.3.0_core_r0.18.0``,
Megatron-Bridge uses ``v0.5.0``; MindSpeed-Bridge uses ``26.3.0_v0.5.0``,
TransformerEngineNPU uses ``26.3.0_release_v2.17``; MindSpeed-Ops uses ``26.3.0``.

The following table lists the target versions of the latest Dockerfile in this branch. You must rebuild and verify the images.
The ``_v0.9.1`` build entry and corresponding image tags retain the original dependencies and install the verl ``release/v0.9.1`` source code. The existing published images and historical release versions remain unchanged.

The current A2/A3/950 vLLM latest Dockerfile uses ``requirements-npu.txt`` from the cloned repository and installs ``triton-ascend==3.6.0.post3`` after installing verl.
For example, run the build in the root directory of the repository: ``docker build -f docker/ascend/Dockerfile.ascend_9.3.0_a2 .``.

.. note::

   The CANN 9.3.0 A2/A3/950 vLLM Dockerfile applies
   `megatron_bridge_qwen3_asr.patch <https://github.com/verl-project/verl/blob/main/docker/ascend/patches/megatron_bridge_qwen3_asr.patch>`_ to Megatron-Bridge ``v0.5.0``.
   When Transformers provides the native Qwen3-ASR configuration, the patch skips the built-in
   AutoConfig, AutoModel, and AutoProcessor registrations in Megatron-Bridge to prevent a ``qwen3_asr`` duplicate registration error during import;
   otherwise, it retains the original built-in registration logic.

   Use the repository root directory as the Docker build context during the build so that the Dockerfile can copy the patch.
   The image build automatically applies the patch. You do not need to apply it manually when using the built container.

Current Dockerfile target component versions for the vLLM backend
-----------------------------------------------------------------

============================ ===================== =============================
Component                    A2/A3 version         Ascend 950PR&950DT products  
============================ ===================== =============================
base image                   Ubuntu 22.04          Ubuntu 22.04                 
Python                       3.12                  3.12                         
CANN                         9.3.0                 9.3.0                        
torch                        2.13.0                2.13.0                       
torch_npu                    2.13.0.post1          2.13.0.post1                 
torchvision                  0.28.0                0.28.0                       
torchaudio                   2.11.0                2.11.0                       
transformers                 5.19.0                5.19.0                       
xgrammar                     0.2.8                 0.2.8                        
vLLM                         0.34.0                0.34.0                       
vLLM-ascend                  0.34.0rc1             0.34.0rc1                    
Megatron-LM                  core_v0.18.2          core_v0.18.2                 
MindSpeed                    26.3.0_core_r0.18.0   26.3.0_core_r0.18.0          
Megatron-Bridge              0.5.0                 0.5.0                        
triton-ascend                3.6.0.post3           3.6.0.post3                  
flash-linear-attention-npu   26.11.0.dev20261126   26.11.0.dev20261126          
============================ ===================== =============================


SGLang image version
----------------------

The latest images for A3 and A5 use SGLang ``1.0.0``, CANN ``9.1.0``, Python ``3.12``,
torch ``2.10.0``, torch_npu ``2.10.0.post7``, and sgl-kernel-npu ``2026.11.0.post8``.

The verl v0.9.1 release images for A2 and A3 use SGLang ``0.5.10``, CANN ``8.5.0``, Python ``3.11``,
torch ``2.8.0``, torch_npu ``2.8.0.post2``, and sgl-kernel-npu ``2026.02.01``.


.. _ascend-dockerfile-list:

Dockerfile image build script list
----------------------------------

**General image**

============= ========================= =================== ===========================================================================================================================================
Device type   CANN Base Image Version   Inference backend   Reference files                                                                                                                            
============= ========================= =================== ===========================================================================================================================================
A2            9.3.0                     vLLM                `Dockerfile.ascend_9.3.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a2>`_                    
A3            9.3.0                     vLLM                `Dockerfile.ascend_9.3.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a3>`_                    
950PR&950DT   9.3.0                     vLLM                `Dockerfile.ascend_9.3.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.3.0_a5>`_                    
A2            9.2.1                     vLLM                `Dockerfile.ascend_9.2.1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a2>`_                    
A3            9.2.1                     vLLM                `Dockerfile.ascend_9.2.1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a3>`_                    
950PR&950DT   9.2.1                     vLLM                `Dockerfile.ascend_9.2.1_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a5>`_                    
A2            9.1.0                     vLLM                `Dockerfile.ascend_9.1.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a2>`_                    
A3            9.1.0                     vLLM                `Dockerfile.ascend_9.1.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a3>`_                    
950PR&950DT   9.1.0                     vLLM                `Dockerfile.ascend_9.1.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a5>`_                    
A3            9.1.0                     SGLang              `Dockerfile.ascend.sglang_9.1.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_9.1.0_a3>`_      
950PR&950DT   9.1.0                     SGLang              `Dockerfile.ascend.sglang_9.1.0_a5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_9.1.0_a5>`_      
A2            8.5.0                     vLLM                `Dockerfile.ascend_8.5.0_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a2>`_                    
A3            8.5.0                     vLLM                `Dockerfile.ascend_8.5.0_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a3>`_                    
A2            8.3.RC1                   vLLM                `Dockerfile.ascend_8.3.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a2>`_                
A3            8.3.RC1                   vLLM                `Dockerfile.ascend_8.3.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.3.rc1_a3>`_                
A2            8.3.RC1                   SGLang              `Dockerfile.ascend.sglang_8.3.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.3.rc1_a2>`_  
A3            8.3.RC1                   SGLang              `Dockerfile.ascend.sglang_8.3.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.3.rc1_a3>`_  
A2            8.2.RC1                   vLLM                `Dockerfile.ascend_8.2.rc1_a2 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a2>`_                
A3            8.2.RC1                   vLLM                `Dockerfile.ascend_8.2.rc1_a3 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.2.rc1_a3>`_                
============= ========================= =================== ===========================================================================================================================================


**verl release version image**

============= ========================= =================== ================ =====================================================================================================================================================
Device type   CANN Base Image Version   Inference backend   verl version     Reference files                                                                                                                                      
============= ========================= =================== ================ =====================================================================================================================================================
A2            8.5.0                     SGLang              v0.9.1           `Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1>`_  
A3            8.5.0                     SGLang              v0.9.1           `Dockerfile.ascend.sglang_8.5.0_a3_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend.sglang_8.5.0_a3_v0.9.1>`_  
A2            9.1.0                     vLLM                release/v0.9.1   `Dockerfile.ascend_9.1.0_a2_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a2_v0.9.1>`_                
A3            9.1.0                     vLLM                release/v0.9.1   `Dockerfile.ascend_9.1.0_a3_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a3_v0.9.1>`_                
950PR&950DT   9.1.0                     vLLM                release/v0.9.1   `Dockerfile.ascend_9.1.0_a5_v0.9.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.1.0_a5_v0.9.1>`_                
A2            9.0.0                     vLLM                release/v0.8.0   `Dockerfile.ascend_9.0.0_a2_v0.8.0 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.0.0_a2_v0.8.0>`_                
A3            9.0.0                     vLLM                release/v0.8.0   `Dockerfile.ascend_9.0.0_a3_v0.8.0 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.0.0_a3_v0.8.0>`_                
A2            8.5.0                     vLLM                release/v0.7.1   `Dockerfile.ascend_8.5.0_a2_v0.7.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a2_v0.7.1>`_                
A3            8.5.0                     vLLM                release/v0.7.1   `Dockerfile.ascend_8.5.0_a3_v0.7.1 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.0_a3_v0.7.1>`_                
============= ========================= =================== ================ =====================================================================================================================================================


**Custom model image**

============= ========================= =================== ========= =========================================================================================================================================
Device type   CANN Base Image Version   Inference backend   Model     Reference files                                                                                                                          
============= ========================= =================== ========= =========================================================================================================================================
A2            8.5.2                     vLLM                Qwen3.5   `Dockerfile.ascend_8.5.2_a2_qwen3-5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.2_a2_qwen3-5>`_  
A3            8.5.2                     vLLM                Qwen3.5   `Dockerfile.ascend_8.5.2_a3_qwen3-5 <https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_8.5.2_a3_qwen3-5>`_  
============= ========================= =================== ========= =========================================================================================================================================



**Description:**

* In the image with the ``vLLM`` inference backend, vLLM, vLLM-ascend, MindSpeed, Megatron-LM, MegatronAdaptor, Megatron-Bridge, TransformerEngineNPU, MindSpeed-Ops, MindSpeed-Bridge, and verl are installed from source. The source code is located in the image root directory ``/``.
* In the image with the ``SGLang`` inference backend, SGLang, MindSpeed, Megatron-LM, MegatronAdaptor, Megatron-Bridge, TransformerEngineNPU, MindSpeed-Ops, MindSpeed-Bridge, and verl are installed from source. The source code is located in the image root directory ``/``.


.. note::

   This document describes the Dockerfile in the current checkout and does not represent the package list of any running container. Old images may not contain the current installation script or Dockerfile, so you need to use the source code that matches this document. The v0.9.1 release image mentioned above retains vLLM 0.23.0, the current latest target version table uses vLLM 0.34.0, and the v0.10.0 image maintains vLLM 0.30.0. ``vllm-ascend`` is a separate required component. Triton cannot replace it. After installation, verify it by running ``pip show vllm-ascend``.

   After you enter the container, source the ``set_env.sh`` script of the installed CANN, and run
   ``python -c "import torch, torch_npu; assert torch.npu.is_available()"`` to verify.
   If CANN comes from the host machine instead of the image, mount its installation directory and the driver into the container.
   For details, see `Running Environment and Source Code Prerequisites <install_guidance.rst>`_.

Image build command samples
---------------------------

Run the following commands in the root directory of the verl repository so that Docker can read the patches required for the build.
The Dockerfile clones the source code of the verl upstream default branch and its submodules into the ``/verl`` directory of the image. It then installs verl from that directory.

.. code-block:: bash
   :name: docker-build-vllm-a3

   docker build \
       -f docker/ascend/Dockerfile.ascend_9.2.1_a3 \
       --build-arg PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}" \
       -t "${IMAGE:-verl-ascend:9.2.1-a3}" .

.. code:: bash

   # Build the latest vLLM image from the root directory of the repository
   # {verl-root-path} is the absolute path of the verl source repository on your local machine; if you have not cloned it yet, run git clone https://github.com/verl-project/verl.git first
   cd {verl-root-path}
   docker build -f docker/ascend/Dockerfile.ascend_9.3.0_a2 -t verl-ascend:9.3.0-a2 .

   # The release and SGLang images retain the original build context
   cd {verl-root-path}/docker/ascend
   # vLLM (verl release/v0.9.1)
   docker build -f Dockerfile.ascend_9.1.0_a2_v0.9.1 -t verl-ascend:v0.9.1-9.1.0-a2 .
   # SGLang (verl v0.9.1)
   docker build -f Dockerfile.ascend.sglang_8.5.0_a2_v0.9.1 -t verl-ascend-sglang:v0.9.1-8.5.0-a2 .

   # Query local images after build
   docker images

**Description:**

* Using the vLLM image as an example, ``Dockerfile.ascend_9.3.0_a2`` is the Dockerfile name. In ``verl-ascend:9.3.0-a2``, verl-ascend is the custom image name, and 9.3.0-a2 is the custom image tag.
* When building the verl v0.9.1 image, use the Dockerfile with the ``_v0.9.1`` suffix. For A3 and 950PR&950DT, use the corresponding ``a3`` and ``a5`` files in the list, respectively.

Container startup command template
----------------------------------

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

**Description:**

* Ensure that the host machine path for ``-v`` already exists. Docker silently creates non-existent empty directories on the host machine and overwrites same-named paths inside the container. Replace ``-v /data:/data`` with an actual data directory that exists on the target machine.
* If you need to mount other local paths to the container, add ``-v <host_machine_path>:<container_path>``.
* We recommend replacing ``{your_docker_name}`` with a meaningful container name.
* The ``--privileged`` parameter grants extended permissions to the container. Evaluate whether it is necessary based on your actual security requirements.
* Replace ``{image_name}:{tag}`` with the image name and tag used when building the container.

Starting the container
----------------------

.. code:: bash

   docker start {your_docker_name}

Enter the running container
---------------------------

.. code:: bash

   docker exec -it {your_docker_name} bash


Disclaimer
--------------------
The Ascend-related Dockerfiles and images provided in verl are reference samples intended for trial use. If you need to use them in a production environment, contact us through official channels. Thank you.
