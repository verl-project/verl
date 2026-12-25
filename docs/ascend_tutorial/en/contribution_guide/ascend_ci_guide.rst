NPU-CI Addition Guide
=====================

Last updated: 11/17/2026.

This guide provides instructions for adding CI test cases for Huawei Ascend devices in verl.

The verl repository uses GitHub Actions as the CI platform and ensures code quality and system stability through a layered testing architecture.
The NPU-related workflows mainly include:

* ``npu_unit_tests.yml``: Runs unit tests.
* Files ending with ``_ascend.yml``: Run end-to-end tests or specialized tests for the Ascend NPU.

Guide to adding new use cases
-----------------------------------

1. Dataset and weights
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Weights and absolute paths on the pipeline machine:

+---------------------------------------+-------------------------------------------------------------------------------------+
| Model name                            | Absolute path                                                                       |
+=======================================+=====================================================================================+
| Qwen2.5-0.5B                          | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen2.5-0.5B``                          |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen2.5-0.5B-Instruct                 | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen2.5-0.5B-Instruct``                 |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen2.5-1.5B-Instruct                 | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen2.5-1.5B-Instruct``                 |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen2.5-7B-Instruct                   | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen2.5-7B-Instruct``                   |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen2.5-VL-3B-Instruct                | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen2.5-VL-3B-Instruct``                |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-0.6B                            | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-0.6B``                            |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-8B                              | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-8B``                              |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-8B-Base                         | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-8B-Base``                         |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-30B-A3B-Instruct-2507           | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-30B-A3B-Instruct-2507``           |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-32B                             | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-32B``                             |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-VL-2B-Instruct                  | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-VL-2B-Instruct``                  |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-VL-4B-Instruct                  | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-VL-4B-Instruct``                  |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-4B-Instruct-2507                | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507``                |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3-VL-8B-Instruct                  | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3-VL-8B-Instruct``                  |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Skywork-Reward-V2-Llama-3.2-1B        | ``${HOME}/.cache/modelscope/hub/models/Skywork/Skywork-Reward-V2-Llama-3.2-1B``     |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3.5-2B                            | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3.5-2B``                            |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Qwen3.5-35B-A3B                       | ``${HOME}/.cache/modelscope/hub/models/Qwen/Qwen3.5-35B-A3B``                       |
+---------------------------------------+-------------------------------------------------------------------------------------+
| Moonlight-16B-A3B-Instruct            | ``${HOME}/.cache/modelscope/hub/models/moonshotai/Moonlight-16B-A3B-Instruct``      |
+---------------------------------------+-------------------------------------------------------------------------------------+
| deepseek-coder-1.3b-instruct          | ``${HOME}/.cache/modelscope/hub/models/deepseek-ai/deepseek-coder-1.3b-instruct``   |
+---------------------------------------+-------------------------------------------------------------------------------------+


Datasets and absolute paths on the pipeline machine:

+--------------+----------------------------------------------------------------+
| Dataset Name | Absolute Path                                                  |
+==============+================================================================+
| gsm8k        | ``${HOME}/.cache/modelscope/dataset/openai/gsm8k``             |
+--------------+----------------------------------------------------------------+
| geo3k        | ``${HOME}/.cache/modelscope/dataset/hiyouga/geometry3k``       |
+--------------+----------------------------------------------------------------+
| dapo-math-17k| ``${HOME}/.cache/modelscope/dataset/dapo-math-17k.parquet``    |
+--------------+----------------------------------------------------------------+

**Note**

   ``${HOME}`` is the home directory of the CI running user, and is ``/root`` when running as root.

   GPU examples read weights from ``~/models/``. If this path does not exist, run ``ln -sT "${HOME}/.cache/modelscope/hub/models" "${HOME}/models"``. If the directory already exists, link only the missing models to the expected location (for example, ``~/models/Qwen/Qwen3-0.6B``).

   Run the data preprocessing commands in the root directory of the verl repository.

   The following command preprocesses the raw GSM8K data. ``--local_dataset_path`` is an optional string parameter that points to a local GSM8K dataset directory loadable by ``datasets.load_dataset``. The ``main`` configuration in the directory must provide the ``train`` and ``test`` splits. When omitted, the parameter defaults to ``None``, and the script loads the same configuration through the dataset name ``openai/gsm8k``.

   ``python examples/data_preprocess/gsm8k_multiturn_sft.py --local_dataset_path ${HOME}/.cache/modelscope/dataset/openai/gsm8k``


2. Workflow YAML template
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you need to add a workflow, refer to the following template to create the ``.github/workflows/your_yml_ascend.yml`` file.

``linux-aarch64-a2-4`` is the label of this project's self-hosted GitHub Actions NPU runner. When migrating the template, replace it with the registered runner label. It is not a general GitHub-hosted runner.

The main modifications include:

* Workflow name (``name``)
* Trigger conditions (``on``)
* Running environment (``runs-on``)
* Container image (``container.image``)
* Specific execution steps (``jobs.<job_id>.steps``)

.. code-block:: yaml
   :linenos:

   name: your_yml_ascend  # Unique workflow identifier
   # Trigger condition configuration
   on:
     push:
       branches:
         - main
         - v0.*
     pull_request:
       branches:
         - main
       paths:
         - ".github/workflows/your_yml_ascend.yml"  # Must include this workflow file path
         - "path/to/affected_files"               # Relevant code paths to monitor

   # Concurrency control strategy
   concurrency:
     group: ${{ github.workflow }}-${{ github.ref }}
     cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}  # Cancel in-progress jobs only for non-main branches

   permissions:
     contents: read  # Principle of least privilege

   jobs:
     your_job_name:  # Unique job identifier
       if: github.repository_owner == 'verl-project'  # Runs only in the main repository
       runs-on: linux-aarch64-a2-4  # Example label; replace it with the runner label registered in this project, such as linux-aarch64-a3-800i-8 / linux-aarch64-a3-800i-16
       timeout-minutes: 40          # Job timeout threshold (minutes)
       container:
         # Running image. This example uses the vLLM image.
         image: swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/verl/verl:latest-cann9.0.0-torch_npu2.9.0post2-910b-ubuntu22.04-py3.11-vllm
         options: >-
           --shm-size 16GB  # Shared memory configuration
       env:
         HF_ENDPOINT: "https://hf-mirror.com"
         HF_HUB_ENABLE_HF_TRANSFER: "0"
       steps:
         - name: Check npu and CANN info
           run: |
             cat /usr/local/Ascend/ascend-toolkit/latest/"$(uname -m)"-linux/ascend_toolkit_install.info
             npu-smi info
         - name: Check initial pip list from image
           run: pip list
         - name: Checkout repository
           uses: actions/checkout@v4
           with:
             fetch-depth: 0 
             clean: true 
         - name: Install dependencies
           run: |
             pip install --no-deps -e .
             pip install mlflow pytest-asyncio
         - name: Verify environment
           run: pip list
         # The following are specific test steps (customize as needed)
         - name: Preprocess dataset
           run: python examples/data_preprocess/your_script.py --local_dataset_path ${HOME}/.cache/modelscope/dataset/your_dataset
         - name: Execute NPU test
           run: |
             ray stop --force 
             bash tests/special_npu/your_test_script.sh

**Note**


   Once new content is added to the `${HOME}/.cache/` folder, it is not deleted when the CI run finishes and the container is destroyed. Avoid adding content to this folder.


3. Add unit tests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Steps:

(1) Create or modify unit test files (for example, ``test_xxx.py``) in the ``tests/`` directory.
(2) If the test file path is not excluded by the ``--ignore-glob`` rule in ``npu_unit_tests.yml``, it is automatically executed in the following commands:

   .. code-block:: bash

      # "xxx"/"yyy" are placeholders; copy the complete --ignore-glob list from npu_unit_tests.yml
      # To be consistent with CI, call pytest.main() through scripts.ascend_pytest to avoid a destructor crash of the torch_npu logging object when the process exits.
      python -m scripts.ascend_pytest -s -x --ignore-glob="xxx" --ignore-glob="yyy" tests/ -k "not test_sender_accepts_strided_tensor"

(3) If the test path is in the ``--ignore-glob`` exclusion range, add a new step in ``npu_unit_tests.yml`` to explicitly run the test.
(4) If you add a batch of related test cases, create a separate workflow file to maintain clarity.

4. Add end-to-end test scripts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Steps:

(1) Create an end-to-end test script in the ``tests/special_npu/`` directory.
(2) In the ``.github/workflows/`` directory, find the workflow file ending with ``_ascend.yml`` that has the closest functionality, and add a step in it to call the script.
(3) If the test scenario is independent or complex, consider creating a separate workflow file.

5. Test strategy recommendations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Unit tests**: Cover core functions, classes, and methods to ensure correct logic.
* **Integration/end-to-end tests**: Cover typical training and inference pipelines to verify multi-module collaboration and hardware adaptation.
* **Resource management**: Multiple tasks in a workflow run in parallel. Set an appropriate timeout to prevent tasks from hanging for a long time. Keep the running time of a single task within 40 minutes.

By following these steps, you can systematically add NPU-related automated tests to the verl repository. This ensures that code changes are fully verified before merging.
