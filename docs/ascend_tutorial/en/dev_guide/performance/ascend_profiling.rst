Profiling Collection Guide
==================================================================================

Last updated: 12/07/2026.

This tutorial describes how to collect data on Ascend devices using the GRPO or DAPO algorithm with the FSDP or MindSpeed(Megatron) backend.

Configuration
-------------

Use two-level profile settings to control data collection.

- Global profiling control: Use the configuration items in verl/trainer/config/ppo_trainer.yaml (FSDP) to control the profiling mode and number of steps. The MindSpeed (Megatron) backend also uses verl/trainer/config/ppo_trainer.yaml (switched through model_engine=megatron); verl/trainer/config/ppo_megatron_trainer.yaml is deprecated and is provided only for backward compatibility. It is read only when --config-name ppo_megatron_trainer is explicitly passed.
- Per-role profiling control: Control profiling and other parameters through the configuration items in each role.

Global collection control
~~~~~~~~~~~~~~~~~~~~~~~~~

-  global_profiler: Sets the collection tool, training steps, and result save path. The ``profiler.all_ranks`` and ``profiler.ranks`` of each role control the rank for Ascend performance collection.

   -  tool: The name of the collection tool (string). The default value is ``null``. To collect Ascend performance data, set ``tool: npu`` under ``global_profiler`` in the YAML file, or specify ``global_profiler.tool=npu`` on the command line.

      -  nsys: The official system-level performance profiling tool from NVIDIA.
      -  npu: The native performance profiling tool for Huawei Ascend chips.
      -  torch: The built-in performance profiler of the PyTorch framework.
      -  torch_memory: The device memory trace analyzer for PyTorch (based on the device memory history snapshot feature).
      -  precision_debugger: Performs precision debugging using msprobe.

   -  steps: You can set this parameter to a list containing the collection steps, for example [2, 4], to collect step 2 and step 4. If you set it to null, no data is collected.
   -  save_path: The path for saving the collected data. The default value is "outputs/profile".

Role Profiler Control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the ``profiler`` field of each role, you can control the collection mode for that role.

-  enable: Whether to enable performance profiling for this role.
-  all_ranks: Whether to collect data from all ranks.
-  ranks: The list of ranks to collect data from. If it is empty, only rank 0 is collected by default (only when enable is True).
-  tool_config: The configuration of the performance profiling tool used by this role.

Control the specific collection behavior using the parameters in ``profiler.tool_config.npu`` of each role:

-  level: collection level - options are level_none, level0, level1, and level2

   -  level_none: Disables all level-based data collection (turns off profiler_level).
   -  level0: Collects high-level application data, low-level NPU data, and operator execution details on the NPU. level0 is the recommended default configuration, balancing data volume and analysis capabilities.
   -  level1: Builds on level0 by adding AscendCL data at the CANN layer and AI Core performance metrics on the NPU.
   -  level2: Builds on level1 by adding Runtime data at the CANN layer and AI CPU metrics.

-  contents: A list of options that control the collected content, for example
   npu, cpu, memory, shapes, module, stack.

   -  npu: Specifies whether to collect device-side performance data.
   -  cpu: Specifies whether to collect host-side performance data.
   -  memory: Specifies whether to enable memory analysis.
   -  shapes: Specifies whether to record tensor shapes.
   -  module: Specifies whether to record Python call stack information at the framework layer. Using module to record call stack information is recommended over stack because it generates lower performance overhead.
   -  stack: Specifies whether to record operator call stack information.

-  analysis: Whether to enable automatic data analysis.
-  discrete: Whether to use discrete mode.
-  schedule: Configures collection windows. When ``active > 0``, verl advances the
   schedule once per Actor/Critic update batch of the selected ``step_unit``.
   The counts below use that unit, except ``repeat``, which counts cycles:

   -  skip_first: Number of batches to skip before the first cycle.
   -  wait: Number of batches with no collection at the start of each cycle.
   -  warmup: Number of batches to trace and discard during each cycle to let the profiler stabilize.
   -  active: Number of batches to record each cycle. Set ``0`` (default) to disable scheduling. Negative values are not supported.
   -  repeat: Number of cycles to record. ``0`` (default) repeats until profiling stops.
   -  step_unit: ``mini_batch`` (default). Set ``micro_batch`` explicitly to count micro-batches instead;
      ``active > 0`` is still required.

   With ``discrete=False``, the scheduled profiler starts before log-prob computation
   and controls collection for all stages it covers, not just the update batches.
   For example, with ``wait=1``, the initial log-prob computation runs in the wait
   phase and its trace is absent. Initial ``skip_first`` or ``warmup`` phases can
   likewise prevent earlier stages from being retained. With ``discrete=True``,
   only Actor update is scheduled; log-prob stages are collected in full.

   For the Critic, scheduling is supported only with ``discrete=False``. With
   ``discrete=True``, each Critic mini-batch is collected in full and the schedule
   is ignored for both ``step_unit=mini_batch`` and ``step_unit=micro_batch``,
   even when ``active > 0`` or the engine does not support micro-batch scheduling.

   The micro-batch option is NPU-only. FSDP (including FSDP2/FSDP-turbo), TorchTitan and VeOmni notify
   the profiler after each successful training micro-batch. The training context routes
   notifications to the NPU profiler without starting it or resetting its counter.
   Megatron/MindSpeed reject enabled micro-batch scheduling, except for the
   discrete Critic stages described above.
   Tinker's split ``forward_backward`` calls use the same micro-batch counter
   with continuous profiling; gradient clearing and optimizer stepping remain separately controlled.
   For an Actor update with ``discrete=True``, adding ``step_unit=micro_batch`` to the schedule
   example below warms up the first training micro-batch and records the second.
   Indices count continuously across mini-batches and PPO epochs within the existing profiling
   scope; they do not restart at each mini-batch. For example, with three micro-batches per
   mini-batch, ``skip_first=3, wait=0, warmup=1, active=1, repeat=1`` records index 4
   (zero-based), the second micro-batch in the second mini-batch. Intervening optimizer
   and data-loading work can also fall inside a recording window.
   Forward-only calls do not advance the counter. The unit alone does not enable profiling.

-  profile_token_start: Only effective under the rollout role. It specifies the start response token for collection during the rollout decoding phase. It takes effect when the parameter is valid (starts from 0, satisfies ``profile_token_end > profile_token_start``, and the range is within the response length).
-  profile_token_end: Only effective under the rollout role. It specifies the end response token for collection during the rollout decoding phase (right boundary exclusive). It takes effect when the parameter is valid (starts from 0, satisfies ``profile_token_end > profile_token_start``, and the range is within the response length).

Example
-------

Disable collection
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

   global_profiler:
     steps: null # disable profile

End-to-end collection
~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:  # Set the profiler collection configuration parameters for the actor role
            profiler:
               enable: True
               all_ranks: False
               ranks: [0]
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]  # Control the collection list. The default is empty (only CPU activities are collected, and NPU device data is not collected). You can configure memory, shapes, module, and so on.

Separation of training and inference phases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:
            profiler:
               enable: True  # Set to True to collect data during the training phase
               all_ranks: False
               ranks: [0]  # Global Rank 0
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]
                     # Optional: Sample by mini-batch schedule; if not set, collect all mini-batches of the actor
                     schedule:
                        skip_first: 0
                        wait: 0
                        warmup: 1  # Warm up for one mini-batch
                        active: 1  # Collect the second mini-batch
                        repeat: 1  # Stop after collecting for one cycle
         rollout:
            profiler:
               enable: True  # Set to True to collect data during the inference phase
               all_ranks: False
               ranks: [0]  # Global NPU rank; mapped to the inference instance (replica) that owns this rank
               tool_config:
                  npu:
                     discrete: True  # Discrete mode must be enabled in Agent Loop mode
                     # Optional: Collect inference data in a lightweight manner by response token range; if start/stop is not set, collect the entire rollout phase
                     profile_token_start: 30
                     profile_token_end: 60
         # ref inherits the actor's profiler configuration; to separately control compute_log_prob collection for ref, set actor_rollout_ref.ref.profiler.enable=True and actor_rollout_ref.ref.profiler.ranks=[0]

Quick start
-----------

The following code block contains Hydra command-line overrides. Append them to the existing ``python -m verl.trainer.main_ppo`` command or the startup script argument list. Do not execute them as independent shell assignments, and do not add ``export`` to dotted keys. For example, pass ``global_profiler.tool=npu global_profiler.steps=[1]`` to the training entry point along with the model, data, and backend configurations.


Disable collection
~~~~~~~~~~~~~~~~~~~~

.. code:: text

            global_profiler.steps=null

End-to-end collection
~~~~~~~~~~~~~~~~~~~~~

.. code:: text

        global_profiler.tool=npu
        # Number of steps to collect
        global_profiler.steps="[1, 2, 5]"
        global_profiler.save_path=./outputs/profile
        actor_rollout_ref.actor.profiler.enable=True
        actor_rollout_ref.actor.profiler.all_ranks=False
        # Collect only rank0
        actor_rollout_ref.actor.profiler.ranks="[0]"
        # Discrete mode is recommended to store data of each stage separately
        actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
        # Control the collection list. The default is empty (only CPU activities are collected, and NPU device data is not collected). You can configure memory, shapes, module, and so on
        actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']"
        actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
        # Disable automatic data parsing
        actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False
       # Both rollout and ref inherit the actor settings. To separately control the compute_log_prob collection of ref, you can set actor_rollout_ref.ref.profiler.enable=True and actor_rollout_ref.ref.profiler.ranks=[0]



Lightweight Inference Data Collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: text

      global_profiler.tool=npu
      # Number of steps to collect
      global_profiler.steps="[1, 2, 5]"
      global_profiler.save_path=./outputs/profile
      actor_rollout_ref.actor.profiler.enable=True
      actor_rollout_ref.actor.profiler.all_ranks=False
      # Collect only rank 0
      actor_rollout_ref.actor.profiler.ranks="[0]"
      # Discrete mode is recommended to store data of each stage separately
      actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
      # Control the collection list. The default is empty (only CPU activities are collected, and NPU device data is not collected). You can configure memory, shapes, module, and so on.
      actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']"
      actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
      actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False # Disable automatic data parsing
      # Optional: Sample by mini-batch schedule. If not set, all mini-batches of the actor are collected.
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.skip_first=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.wait=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.warmup=1  # Warm up for one mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.active=1  # Collect the second mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.repeat=1  # Stop after collecting for one cycle

      actor_rollout_ref.rollout.profiler.enable=True
      actor_rollout_ref.rollout.profiler.all_ranks=False
      # Collect only rank 0
      actor_rollout_ref.rollout.profiler.ranks="[0]"
      # Optional: Collect inference data in a lightweight manner by response token range; if start/stop is not set, the entire rollout phase is collected
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
      # ref inherits the profiler configuration from actor; to separately control the compute_log_prob collection for ref, set actor_rollout_ref.ref.profiler.enable=True and actor_rollout_ref.ref.profiler.ranks=[0]

**Agent Loop mode description**:

In `Agent Loop <https://verl.readthedocs.io/en/latest/advance/agent_loop.html>`_ mode, you **must use discrete mode** to collect performance data for the Rollout phase. In this case, the inference engine backend triggers the Profiler.

1. Rank definition: The ranks in the Rollout configuration are global NPU ranks (consistent with the training role). Because each rollout instance (replica) spans ``world_size = tensor_model_parallel_size * data_parallel_size * pipeline_model_parallel_size`` NPUs, each specified rank is mapped to the instance that owns it (``replica = rank // world_size``), and profiling is performed on the entire instance. For example, when ``tp=8``, ``ranks: [0, 8]`` profiles the instances that hold global rank 0 and 8 (that is, replica 0 and replica 1).

2. Inference engine support: vLLM and SGLang engines are currently supported, and no additional setup is required. The details are as follows:

   - vLLM engine: Automatically collects performance data of the AsyncLLM scheduling stack and the inference process. It does not support setting analysis (not parsed by default; requires offline parsing) or profiler_level (level1 by default).
   - SGLang engine: Automatically collects performance data of the inference process. It does not support the memory configuration option in contents. It does not support setting analysis (parsed by default) or profiler_level (level0 by default).

**Fully Async Policy mode description**:

The Fully Async Policy has moved from the verl main repository to verl-recipe (fixed at verl v0.9.1 + V0 trainer). The collection behavior described in this document applies only to the legacy implementation. For asynchronous training in the main repository, refer to the V1 async trainer documentation.

1. In `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ mode, `global_profiler.steps` represents the `step` after each `update_weights` round, consistent with the synchronous mode, rather than the single-round `mini-batch step`.

2. Because it reuses the AgentLoop collection capability, the precautions in `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ mode are the same as those for AgentLoop.

Visualization
-------------

The collected data is stored in the save_path you set. You can visualize the data using the `MindStudio Insight <https://www.hiascend.com/document/detail/en/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/en/install_guide/mindstudio_insight_install_guide.md>`_ tool.

Additionally, in a Linux environment, the MindStudio Insight tool provides a `JupyterLab plugin <https://www.hiascend.com/document/detail/en/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/en/install_guide/mindstudio_insight_install_guide.md>`_ that offers a more intuitive and interactive interface. The advantages of the JupyterLab plugin are as follows:

- Seamless integration: You can run the MindStudio Insight tool directly in a Jupyter environment. This eliminates the need to switch platforms or copy server data, enabling immediate data collection and usage.
- Quick startup: You can quickly start the MindStudio Insight tool through the JupyterLab command line or graphical user interface.
- Smooth operation: In a Linux environment, you can start MindStudio Insight through the JupyterLab environment. Compared to full-package communication, this effectively resolves stuttering issues and significantly improves the user experience.
- Remote access: You can remotely start MindStudio Insight and use a local browser to connect to the service for direct visual analysis. This alleviates the difficulty of uploading and downloading large model training or inference data.

If the analysis parameter is set to False, you must perform offline parsing after the collection:

.. code:: python

    import torch_npu
    # Set profiler_path to the parent directory of the "localhost.localdomain_<PID>_<timestamp>_ascend_pt" directory
    torch_npu.profiler.profiler.analyse(profiler_path=profiler_path)


Advanced Guide: Fine-grained Collection
---------------------------------------

Background and Challenges
~~~~~~~~~~~~~~~~~~~~~~~~~

Although the configuration file-based collection method is convenient, it faces challenges in **Long Context** or **Large Global Batch Size** training scenarios.
Within a complete training step, model computation exhibits high-frequency and repetitive characteristics:

1. Rollout phase: Sequence generation (Generate Sequence) is an autoregressive process that involves thousands of forward computations of the Decoder model.
2. Training phase: To control the device memory peak, verl usually splits the training data into multiple micro-batches and processes them one by one.

   - compute_log_prob (Actor/Ref): It involves multiple rounds of pure forward propagation.
   - update_policy (Actor/Critic): It involves multiple rounds of forward and backward propagation.

This feature causes full Profiling to generate a massive number of duplicate operator records. The following figure shows this:

.. image:: https://raw.githubusercontent.com/mengchengTang/verl-data/master/verl_ascend_profiler.png
   :alt: Diagram of full profiling generating a massive number of duplicate operator records

Even with the ``discrete`` mode, a single stage's performance data file can still reach several TB, causing **parsing failures** or **visualization tool lag**.

Solution: Critical path sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To solve the preceding problems, you can adopt the **critical path sampling** strategy: using the APIs provided by `torch_npu.profiler <https://www.hiascend.com/document/detail/en/Pytorch/latest/apiref/customapi/docs/en/custom_APIs/torch_npu-profiler/torch_npu-profiler-profile.md>`_, directly modify the Python source code to collect only representative data fragments (for example, a specific Decode Step or the first micro-batch).

    **Important**

    1. This section involves direct modification of the source code. Back up the files before modification, and restore them after debugging is complete.
    2. When using code instrumentation for collection, you must **disable global profiling** (``global_profiler: steps: null``) in ``ppo_trainer.yaml`` or ``ppo_megatron_trainer.yaml`` to avoid Profiler conflicts.

The following is an illustration of the instrumentation location, not a complete patch that you can directly apply using ``git apply``. You must retain the omitted existing code (token count processing, collective communication, context management, and return logic, and so on). Install the selected inference engine first. The file ``sglang/python/sglang/srt/model_executor/model_runner.py`` is located in the SGLang source code repository, not in verl. Before manual instrumentation, in addition to global collection, you must also disable the built-in profiler for the corresponding role. vLLM-Ascend already has ``self.profiler``, ``self.profiler_config``, and lifecycle management. They cannot run simultaneously with the newly added ``self.profiler_npu``. Prioritize using the token interval collection supported above. You must stop the manual profiler after the collection is complete.

The ``self.step`` below is a newly added worker counter that counts the number of calls to ``train_mini_batch``. It is not an existing attribute or the global RL step. Import ``os`` and ``torch_npu`` only once at the module level, and reuse existing imports directly.

1. Add a script to control the collection granularity
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

    export PROFILE_STEP=2 # Collect the specified number of steps
    export ROLLOUT_PROFILE=true
    export UPDATE_PROFILE=true
    export WITH_MODULES=false # Collect the Python call stack
    export WITH_STACK=false # Collect the operator call stack
    export WITH_MEMORY=false # Collect memory information
    export WITH_SHAPE=true # Collect tensor shapes
    export PROFILE_RANKS=0 # Collect rank 0
    export UPDATE_PROFILE_PATH="./outputs/update_profile"
    export ROLLOUT_PROFILE_PATH="./outputs/rollout_profile"

2. Fine-grained collection in the rollout phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the vLLM or SGLang inference engine, use the `` schedule `` parameter to control the collection of forward propagation performance data for the model at a specific token.

**vLLM engine**

- **Reference versions**: vLLM v0.18.0, vLLM-Ascend v0.18.0
- **Modified file**: ``vllm-ascend/vllm_ascend/worker/worker.py``

.. code-block:: diff

  +   import os
  +   import torch_npu

      class NPUWorker(WorkerBase):

          def __init__(self, *args, **kwargs):
              # ... existing code ...

  +           # Profile collection
  +           import os
  +           self.profiler_npu = None
  +           if os.environ.get('ROLLOUT_PROFILE', "false") == "true":
  +               # Initialize profiler
  +               experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                   profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +               )
  +               self.profiler_npu = torch_npu.profiler.profile(
  +                   activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                   with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                   profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                   record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                   with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                   experimental_config=experimental_config,
  +                   # Skip the first 29 steps, warm up for 1 step, collect 30 steps, and repeat 1 time.
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # Path for saving collected data and whether to parse online
  +               )
  +               self.profiler_npu.start()
  +               # Call self.profiler_npu.stop() when collection ends (schedule completes or training/inference finishes):

              # ... existing code ...

          def execute_model(
              self,
              scheduler_output: "SchedulerOutput",
          ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
              # ... existing code ...
              # Keep the installed execute_model body and its intermediate_tensors handling.
              # Advance the manual profiler at the end of each execution; cover early returns too.

  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # Drives the schedule and performs collection on some decode steps

              # ... existing code ...

**SGLang engine**

- **Reference version**: SGLang master branch
- **Modified file**: ``sglang/python/sglang/srt/model_executor/model_runner.py``

.. code-block:: diff

      # ... existing imports ...
  +   import os
  +   import torch_npu

      class ModelRunner:

          def __init__(self, *args, **kwargs):
              # ... existing init code ...

  +           # Profile collection
  +           import os
  +           self.profiler_npu = None
  +           if os.environ.get('ROLLOUT_PROFILE', "false") == "true":
  +               # Initialize profiler
  +               experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                   profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +               )
  +               self.profiler_npu = torch_npu.profiler.profile(
  +                   activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                   with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                   profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                   record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                   with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                   experimental_config=experimental_config,
  +                   # Skip the first 29 steps, warm up for 1 step, collect 30 steps, and repeat 1 time.
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # Path for saving collected data and whether to parse online
  +               )
  +               self.profiler_npu.start()
  +               # Call self.profiler_npu.stop() when collection ends (schedule completes or training/inference finishes):

          def forward(self, forward_batch, **kwargs):
              # ... existing code ...

  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # Drives the schedule and performs collection on some decode steps

              return output

3. Fine-grained collection in the update_policy (Actor & Critic) phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Update phase includes forward and backward propagation. In the unified model engine, the mini-batch loop is driven by
``TrainingWorker.train_mini_batch`` in ``verl/workers/engine_workers.py``,
which calls ``train_batch`` for each mini-batch.

**FSDP backend**

The FSDP backend supports setting the collection granularity for mini-batches and micro-batches.
For the mini-batch level, instrument ``TrainingWorker.train_mini_batch``;
for the micro-batch level, instrument the micro-batch loop in the
``forward_backward_batch`` of the FSDP engine.

- **Modified file**: ``verl/workers/engine_workers.py``
  (``TrainingWorker.train_mini_batch``, mini-batch granularity) or
  ``verl/workers/engine/fsdp/transformer_impl.py``
  (``FSDPEngine.forward_backward_batch``, Micro-Batch granularity)

.. code-block:: diff

  +   import os
  +   import torch_npu

      class TrainingWorker(Worker, DistProfilerExtension):

          def __init__(self, config: TrainingWorkerConfig):
              # ...
  +           self.step = 1  # New per-worker train_mini_batch call counter

          def train_mini_batch(self, data: TensorDict) -> TensorDict:
             # ...

  +          if self.step == int(os.environ.get('PROFILE_STEP', 1)) and os.environ.get('UPDATE_PROFILE', "false") == "true":
  +              # Prepare the profiler
  +              experimental_config = torch_npu.profiler._ExperimentalConfig(
  +                  profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
  +              )
  +              self.prof_npu = torch_npu.profiler.profile(
  +                  activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
  +                  with_modules=os.environ.get('WITH_MODULES', "false") == "true",
  +                  profile_memory=os.environ.get('WITH_MEMORY', "false") == "true",
  +                  record_shapes=os.environ.get('WITH_SHAPE', "false") == "true",
  +                  with_stack=os.environ.get('WITH_STACK', "false") == "true",
  +                  experimental_config=experimental_config,
  +                  # Collect only the first mini-batch (including the computation of all micro-batches and one optimizer update)
  +                  schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +                  on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('UPDATE_PROFILE_PATH'), analyse_flag=True)
  +              )
  +              if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                  self.prof_npu.start()

             for batch_idx, mini_batch_td in enumerate(dataloader):
                 # ... internally calls self.train_batch(mini_batch_td), which inside the engine
                 # performs Forward & Backward for each micro-batch, and completes one optimizer update ...
                 with torch.profiler.record_function(f"mini_batch{batch_idx}"):
                     actor_output = self.train_batch(mini_batch_td)
                 # Preserve the existing self.profiler.step() and output handling below.

  +              if self.step == int(os.environ.get('PROFILE_STEP', 1)) and os.environ.get('UPDATE_PROFILE', "false") == "true":
  +                  # Drives the schedule to collect data for the mini-batch. If you want to collect for the micro-batch, move self.prof_npu.step() into the micro-batch loop.
  +                  if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                      self.prof_npu.step()
  +          # This mini-batch ends.
  +          self.step += 1


**Megatron backend**

The Megatron backend supports collection at the mini-batch granularity, and the entry point is also
``TrainingWorker.train_mini_batch``: The Megatron engine internally calls the Megatron
pipeline parallel forward/backward scheduling and executes one optimizer step.

- **Modified file**: ``verl/workers/engine_workers.py``
  (``TrainingWorker.train_mini_batch``) — This is identical to the FSDP code snippet above.
  Rename the output directory (for example, ``./outputs/megatron_actor_update_profile``)
  to distinguish traces from different backends.

4. Fine-grained collection in the compute_log_prob (Actor & Ref) phase
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This stage calculates the probability distribution of the old and new policies. Under the unified model engine, the log-prob calculations for the actor and ref
both go through ``TrainingWorker.infer_batch`` and are finally dispatched to the corresponding backend engine's
``BaseEngine.infer_batch``.

**FSDP backend**

The FSDP backend allows fine-grained control at the micro-batch level. You can instrument it within the micro-batch loop during the forward pass of the FSDP engine.

- **Modified file**: ``verl/workers/engine/fsdp/transformer_impl.py``
  (``FSDPEngine.forward_backward_batch`` / ``forward_step``)

.. code-block:: diff

      # ... Import dependencies ...
  +   import torch_npu

      class FSDPEngine(BaseEngine):

          def forward_backward_batch(self, data: TensorDict, loss_function, forward_only=False):

  +           role = "Ref" if forward_only and not self.optimizer_config else "Actor"
  +           # Prepare the profiler (configuration is the same as above, omitted)
  +           experimental_config = torch_npu.profiler._ExperimentalConfig(...)
  +           self.prof_npu = torch_npu.profiler.profile(
  +               # ...  (configuration is the same as above, omitted)
  +               # wait=0, warmup=0, active=1: directly collect the first micro-batch
  +               schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +               on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./outputs/{role}_compute_log_prob", analyse_flag=True)
  +           )

  +           # forward_backward_batch is shared by ref and actor, and distinguished by the role flag;
  +           # If you need to collect actor_compute_log_prob, change it to role == "Actor":
  +           if role == "Ref":
  +               self.prof_npu.start()

              for micro_batch in micro_batches:

                  # ... original computation logic ...
                  with torch.no_grad():
                      output = self.forward_step(micro_batch, loss_function, forward_only=True)

  +                   # Drive the schedule and collect data for the micro-batch
  +                   if role == "Ref":
  +                       self.prof_npu.step()

                  # ...


**Megatron backend**

The Megatron pipeline parallelism ``forward_backward_func`` internally manages the micro-batch scheduling of the Megatron backend. The backend does not currently support fine-grained collection at the micro-batch level through simple code instrumentation. Use the global profiler configuration for collection.
