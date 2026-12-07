Profiling采集指导
==================================================================================

Last updated: 12/07/2026.

这是一份在昇腾设备上基于FSDP或MindSpeed(Megatron)后端，使用GRPO或DAPO算法进行数据采集的教程。

配置
----

使用两级profile设置来控制数据采集。

- 全局采集控制：使用verl/trainer/config/ppo_trainer.yaml(FSDP)中的配置项控制采集的模式和步数。MindSpeed(Megatron) 后端同样使用 verl/trainer/config/ppo_trainer.yaml（通过 model_engine=megatron 切换）；verl/trainer/config/ppo_megatron_trainer.yaml 已废弃，仅供向后兼容，仅在显式传入 --config-name ppo_megatron_trainer 时才会读取。
- 角色profile控制：通过每个角色中的配置项控制采集等参数。

全局采集控制
~~~~~~~~~~~~

-  global_profiler: 设置采集工具、训练步和结果保存路径。昇腾性能采集的rank由各角色的 ``profiler.all_ranks`` 和 ``profiler.ranks`` 控制。

   -  tool: 采集工具名称（字符串），默认为 ``null``。要采集昇腾性能数据，在YAML的 ``global_profiler`` 下设置 ``tool: npu``，或在命令行指定 ``global_profiler.tool=npu``。

      -  nsys: NVIDIA官方的系统级性能分析工具。
      -  npu: 华为昇腾（Ascend）芯片的原生性能分析工具。
      -  torch: PyTorch框架内置的性能分析器。
      -  torch_memory: PyTorch的显存轨迹分析器（基于显存历史快照功能）。
      -  precision_debugger: 使用msprobe进行精度调试。

   -  steps: 此参数可以设置为包含采集步数的列表，例如 [2, 4]，表示将采集第2步和第4步。如果设置为null，则不进行采集。
   -  save_path: 保存采集数据的路径。默认值为 "outputs/profile"。

角色profiler控制
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

在每个角色的 ``profiler`` 字段中，您可以控制该角色的采集模式。

-  enable: 是否为此角色启用性能分析。
-  all_ranks: 是否从所有rank收集数据。
-  ranks: 要收集数据的rank列表。如果为空，则默认只采集 rank 0（仅在 enable 为 True 时）。
-  tool_config: 此角色使用的性能分析工具的配置。

通过每个角色的 ``profiler.tool_config.npu`` 中的参数控制具体采集行为：

-  level: 采集级别——选项有level_none、level0、level1和level2

   -  level_none: 禁用所有基于级别的数据采集（关闭profiler_level）。
   -  level0: 采集高级应用数据、底层NPU数据和NPU上的算子执行详情。在权衡数据量和分析能力后，level0是推荐的默认配置。
   -  level1: 在level0基础上增加CANN层AscendCL数据和NPU上的AI Core性能指标。
   -  level2: 在level1基础上增加CANN层Runtime数据和AI CPU指标。

-  contents: 控制采集内容的选项列表，例如
   npu、cpu、memory、shapes、module、stack。

   -  npu: 是否采集设备端性能数据。
   -  cpu: 是否采集主机端性能数据。
   -  memory: 是否启用内存分析。
   -  shapes: 是否记录张量形状。
   -  module: 是否记录框架层Python调用栈信息。相较于stack，更推荐使用module记录调用栈信息，因其产生的性能膨胀更低。
   -  stack: 是否记录算子调用栈信息。

-  analysis: 是否启用自动数据解析。
-  discrete: 是否使用离散模式。
-  schedule: 配置采集窗口。仅在 ``active > 0`` 时生效。Actor/Critic 更新时，
   verl 按选定的 ``step_unit`` 每完成一个批次便推进一次调度。
   下列批次数均按该单位计数，``repeat`` 则按周期计数：

   -  skip_first: 在第一个周期开始前跳过的批次数。
   -  wait: 每个周期开始时不采集的批次数。
   -  warmup: 每个周期中先追踪但丢弃的批次数，用于让 profiler 稳定。
   -  active: 每个周期实际记录的批次数。设为 ``0``（默认）则关闭调度，不支持负值。
   -  repeat: 记录的周期数。``0``（默认）表示持续重复直到 profiling 结束。
   -  step_unit: 默认 ``mini_batch``。显式设置 ``micro_batch`` 切换为 micro-batch 采集计数，
      仍要求 ``active > 0``。

   当 ``discrete=False`` 时，带 schedule 的 profiler 在计算 log-prob 之前启动，
   因而 schedule 会影响该 profiler 覆盖的所有阶段，而不仅是更新批次。
   例如，设置 ``wait=1`` 时，最初的 log-prob 计算处于 wait 阶段，其 trace 不会被记录。
   初始的 ``skip_first`` 或 ``warmup`` 阶段也可能使前面的阶段数据不被保留。
   当 ``discrete=True`` 时，仅Actor update使用schedule，log-prob阶段全量采集。

   对于Critic，仅在 ``discrete=False`` 时支持schedule。当 ``discrete=True`` 时，
   每个Critic mini-batch都会全量采集，即使 ``active > 0``，schedule也不会生效。

   micro-batch 选项仅用于 NPU。FSDP（含 FSDP2/FSDP-turbo）、TorchTitan 和 VeOmni 在每个训练
   micro-batch 成功结束后通知 profiler；训练上下文负责把通知交给 NPU profiler，不启动采集或重置计数。
   Megatron/MindSpeed 拒绝这个可选分支。原有采集范围和上述 Critic 离散模式限制保持不变。
   对于 ``discrete=True`` 的 Actor update，在下方 schedule 示例中增加 ``step_unit=micro_batch``，
   即改为预热第一个训练 micro-batch、记录第二个。
   索引在原有采集范围内跨 mini-batch 和 PPO epoch 连续累计，不在每个 mini-batch 开头归零。
   例如每个 mini-batch 含 3 个 micro-batch 时，设置
   ``skip_first=3, wait=0, warmup=1, active=1, repeat=1`` 会记录从 0 起算的索引 4，
   即第二个 mini-batch 中的第二个 micro-batch。采集窗口也可能包含其间的 optimizer 和数据准备工作。
   forward-only 不推进计数；单独设置粒度不会启用采集。

-  profile_token_start：仅在 rollout role 下生效，用于指定 rollout 解码阶段的采集起始 response token；参数合法时生效（从 0 开始，满足 ``profile_token_end > profile_token_start``，且区间在 response 长度内）。
-  profile_token_end：仅在 rollout role 下生效，用于指定 rollout 解码阶段的采集结束 response token（右边界不包含）；参数合法时生效（从 0 开始，满足 ``profile_token_end > profile_token_start``，且区间在 response 长度内）。

示例
----

禁用采集
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

   global_profiler:
     steps: null # disable profile

端到端采集
~~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:  # 设置 actor role 的 profiler 采集配置参数
            profiler:
               enable: True
               all_ranks: False
               ranks: [0]
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]  # 控制采集列表，默认为空（此时只采集 CPU 活动，不采集 NPU 设备数据），可配置memory、shapes、module等

训练和推理阶段分离
~~~~~~~~~~~~~~~~~~~~

.. code:: yaml

      global_profiler:
         tool: npu
         steps: [1, 2, 5]
         save_path: ./outputs/profile
      actor_rollout_ref:
         actor:
            profiler:
               enable: True  # 设置为 True 以采集训练阶段
               all_ranks: False
               ranks: [0]  # 全局 Rank 0
               tool_config:
                  npu:
                     discrete: True
                     contents: [npu, cpu]
                     # 可选：按 mini-batch schedule 抽样；不设置时采集 actor 的全部 mini-batch
                     schedule:
                        skip_first: 0
                        wait: 0
                        warmup: 1  # 预热一个 mini-batch
                        active: 1  # 采集第二个 mini-batch
                        repeat: 1  # 采集一个周期后停止
         rollout:
            profiler:
               enable: True  # 设置为 True 以采集推理阶段
               all_ranks: False
               ranks: [0]  # 全局 NPU rank；会被映射到拥有该 rank 的推理实例（replica）
               tool_config:
                  npu:
                     discrete: True  # Agent Loop 模式下必须开启离散模式
                     # 可选：轻量化采集推理数据，按 response token 区间采集；不设置 start/stop 时采集整个 rollout 阶段
                     profile_token_start: 30
                     profile_token_end: 60
         # ref 继承 actor 的 profiler 配置；如需单独控制 ref 的 compute_log_prob 采集，可设置 actor_rollout_ref.ref.profiler.enable=True 与 actor_rollout_ref.ref.profiler.ranks=[0]

快速开始
--------

以下代码块是 Hydra 命令行覆盖项，应追加到已有的 ``python -m verl.trainer.main_ppo`` 命令或启动脚本参数列表中，不能作为独立 shell 赋值执行，也不能给带点号的键添加 ``export``。例如将 ``global_profiler.tool=npu global_profiler.steps=[1]`` 与模型、数据和后端配置一起传给训练入口。


禁用采集
~~~~~~~~~~~~~~~~~~~~

.. code:: text

            global_profiler.steps=null

端到端采集
~~~~~~~~~~~~~~~~~~~~~

.. code:: text

        global_profiler.tool=npu
        # 采集步数
        global_profiler.steps="[1, 2, 5]"
        global_profiler.save_path=./outputs/profile
        actor_rollout_ref.actor.profiler.enable=True
        actor_rollout_ref.actor.profiler.all_ranks=False
        # 只采集rank0
        actor_rollout_ref.actor.profiler.ranks="[0]"
        # 推荐使用离散模式，各阶段数据分开存储
        actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
        # 控制采集列表，默认为空（此时只采集 CPU 活动，不采集 NPU 设备数据），可配置memory、shapes、module等
        actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']"
        actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
        # 禁用自动数据解析
        actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False
       # rollout 与 ref 均继承 actor 设置；如需单独控制 ref 的 compute_log_prob 采集，可设置 actor_rollout_ref.ref.profiler.enable=True 与 actor_rollout_ref.ref.profiler.ranks=[0]



轻量化采集推理数据
~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: text

      global_profiler.tool=npu
      # 采集步数
      global_profiler.steps="[1, 2, 5]"
      global_profiler.save_path=./outputs/profile
      actor_rollout_ref.actor.profiler.enable=True
      actor_rollout_ref.actor.profiler.all_ranks=False
      # 只采集rank0
      actor_rollout_ref.actor.profiler.ranks="[0]"
      # 推荐使用离散模式，各阶段数据分开存储
      actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
      # 控制采集列表，默认为空（此时只采集 CPU 活动，不采集 NPU 设备数据），可配置memory、shapes、module等
      actor_rollout_ref.actor.profiler.tool_config.npu.contents="['npu','cpu']"
      actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
      actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False # 禁用自动数据解析
      # 可选：按 mini-batch schedule 抽样；不设置时采集 actor 的全部 mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.skip_first=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.wait=0
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.warmup=1  # 预热一个mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.active=1  # 采集第二个mini-batch
      actor_rollout_ref.actor.profiler.tool_config.npu.schedule.repeat=1  # 采集一个周期后停止

      actor_rollout_ref.rollout.profiler.enable=True
      actor_rollout_ref.rollout.profiler.all_ranks=False
      # 只采集rank0
      actor_rollout_ref.rollout.profiler.ranks="[0]"
      # 可选：轻量化采集推理数据，按 response token 区间采集；不设置 start/stop 时采集整个 rollout 阶段
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_start=30
      actor_rollout_ref.rollout.profiler.tool_config.npu.profile_token_end=60
      # ref 继承 actor 的 profiler 配置；如需单独控制 ref 的 compute_log_prob 采集，可设置 actor_rollout_ref.ref.profiler.enable=True 与 actor_rollout_ref.ref.profiler.ranks=[0]

**Agent Loop模式说明**：

在 `Agent Loop <https://verl.readthedocs.io/en/latest/advance/agent_loop.html>`_ 模式下，Rollout阶段的性能数据 **必须使用离散模式** 采集，此时Profiler由推理引擎后端触发。

1. Rank定义：Rollout配置中的ranks为全局NPU rank（与训练角色一致）。由于每个rollout实例（replica）跨越 ``world_size = tensor_model_parallel_size * data_parallel_size * pipeline_model_parallel_size`` 个 NPU，每个指定的rank会被映射到拥有它的实例（ ``replica = rank // world_size``），并对整个实例进行采集；例如 ``tp=8`` 时，``ranks: [0, 8]`` 会采集持有全局rank 0和8的实例（即replica 0和replica 1）。

2. 推理引擎支持：当前支持vLLM和SGLang引擎，无需额外设置。具体说明如下：

   - vLLM引擎：自动采集AsyncLLM调度栈及推理进程性能数据。不支持设置analysis（默认不解析，需离线解析）和profiler_level（默认level1）。
   - SGLang引擎：自动采集推理进程性能数据。不支持contents中的memory配置项。不支持设置analysis（默认解析）和profiler_level（默认level0）。

**Fully Async Policy模式说明**：

Fully Async Policy 已从 verl 主仓移至 verl-recipe（固定 verl v0.9.1 + V0 trainer），本文所述采集行为仅适用于旧版实现；主仓异步训练请参考 V1 async trainer 文档。

1. 在 `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ 模式下，`global_profiler.steps` 代表每一轮`update_weights`后的`step`，这点和同步模式下保持同步，而非单轮的`mini-batch step`。

2. 因为复用AgentLoop采集能力，因此在 `Fully Async Policy <https://verl.readthedocs.io/en/latest/advance/fully_async.html>`_ 模式下的注意事项和AgentLoop相同。

可视化
------

采集后的数据存放在用户设置的save_path下，可通过 `MindStudio Insight <https://www.hiascend.com/document/detail/zh/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/zh/install_guide/mindstudio_insight_install_guide.md>`_ 工具进行可视化。

另外在Linux环境下，MindStudio Insight工具提供了 `JupyterLab插件 <https://www.hiascend.com/document/detail/zh/mindstudio/latest/GUI_baseddevelopmenttool/MindStudioInsight/docs/zh/install_guide/mindstudio_insight_install_guide.md>`_ 形态，提供更直观和交互性强的操作界面。JupyterLab插件优势如下：

- 无缝集成：支持在Jupyter环境中直接运行MindStudio Insight工具，无需切换平台，无需拷贝服务器上的数据，实现数据即采即用。
- 快速启动：通过JupyterLab的命令行或图形界面，可快速启动MindStudio Insight工具。
- 运行流畅：在Linux环境下，通过JupyterLab环境启动MindStudio Insight，相较于整包通信，有效解决了运行卡顿问题，操作体验显著提升。
- 远程访问：支持远程启动MindStudio Insight，可通过本地浏览器远程连接服务直接进行可视化分析，缓解了大模型训练或推理数据上传和下载的困难。

如果analysis参数设置为False，采集之后需要进行离线解析：

.. code:: python

    import torch_npu
    # profiler_path请设置为"localhost.localdomain_<PID>_<timestamp>_ascend_pt"目录的上一级目录
    torch_npu.profiler.profiler.analyse(profiler_path=profiler_path)


进阶指南：精细化采集
--------------------

背景与挑战
~~~~~~~~~~

上述基于配置文件的采集方式虽然便捷，但在 **长序列 (Long Context)** 或 **大全局批量 (Large Global Batch Size)** 的训练场景中面临挑战。
在一个完整的训练步 (Step) 内，模型计算呈现出高频次、重复性的特征：

1. Rollout阶段：序列生成 (Generate Sequence) 是一个自回归过程，涉及成千上万次Decoder模型的前向计算。
2. Training阶段：为了控制显存峰值，verl通常将训练数据拆分为多个micro-batch（微批次），逐个计算。

   - compute_log_prob (Actor/Ref)：涉及多轮纯前向传播。
   - update_policy (Actor/Critic)：涉及多轮前向与反向传播。

这种特性会导致全量Profiling产生海量且重复的算子记录。如下图所示：

.. image:: https://raw.githubusercontent.com/mengchengTang/verl-data/master/verl_ascend_profiler.png
   :alt: 全量Profiling产生海量重复算子记录示意图

即使使用了 ``discrete`` 模式，单个阶段的性能数据文件仍可能达到数TB，导致 **解析失败** 或 **可视化工具卡顿**。

解决方案：关键路径采样
~~~~~~~~~~~~~~~~~~~~~~

为了解决上述问题，我们可以采用 **关键路径采样** 策略：基于 `torch_npu.profiler <https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu-profiler/torch_npu-profiler-profile.md>`_ 提供的API接口，直接修改Python源码，仅采集具有代表性的数据片段（如特定 Decode Step 或首个 micro-batch）。

    **重要提示**

    1. 本章节涉及直接修改源码。建议修改前备份文件，调试完成后恢复。
    2. 使用代码插桩采集时，请务必在 ``ppo_trainer.yaml`` 或 ``ppo_megatron_trainer.yaml`` 中**禁用全局采集** (``global_profiler: steps: null``)，以避免Profiler冲突。

下文是插桩位置示意，不是可直接 ``git apply`` 的完整补丁。省略的现有代码（token 数处理、集合通信、上下文管理和返回逻辑等）必须保留。先安装所选推理引擎；``sglang/python/sglang/srt/model_executor/model_runner.py`` 位于 SGLang 源码仓库，而非 verl 中。手动插桩前除全局采集外，还需关闭对应角色内置 profiler。vLLM-Ascend 已有 ``self.profiler``、``self.profiler_config`` 及生命周期管理，不能与新增的 ``self.profiler_npu`` 同时运行；优先使用上文支持的 token 区间采集。手动 profiler 在采集完成后必须 stop。

下方 ``self.step`` 是新增的 worker 计数器，统计 ``train_mini_batch`` 调用次数，不是已有属性或全局 RL step。``os``、``torch_npu`` 应在模块级仅导入一次，已有导入直接复用。

1. 添加脚本控制采集粒度
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

    export PROFILE_STEP=2 # 采集指定步数
    export ROLLOUT_PROFILE=true
    export UPDATE_PROFILE=true
    export WITH_MODULES=false # 采集python调用栈
    export WITH_STACK=false # 采集算子调用栈
    export WITH_MEMORY=false # 采集内存
    export WITH_SHAPE=true # 采集张量形状
    export PROFILE_RANKS=0 # 采集rank0
    export UPDATE_PROFILE_PATH="./outputs/update_profile"
    export ROLLOUT_PROFILE_PATH="./outputs/rollout_profile"

2. Rollout阶段精细化采集
~~~~~~~~~~~~~~~~~~~~~~~~~

对于vLLM或SGLang推理引擎，我们可以通过控制 ``schedule`` 参数来控制采集模型在特定token的前向传播性能数据。

**vLLM引擎**

- **参考版本**：vLLM v0.18.0, vLLM-Ascend v0.18.0
- **修改文件**：``vllm-ascend/vllm_ascend/worker/worker.py``

.. code-block:: diff

  +   import os
  +   import torch_npu

      class NPUWorker(WorkerBase):
  
          def __init__(self, *args, **kwargs):
              # ... existing code ...
  
  +           # profile采集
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
  +                   # 跳过前29步，warmup一步，采集30步，重复1次。
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # 采集数据保存路径，是否在线解析
  +               )
  +               self.profiler_npu.start()
  +               # 采集结束（schedule 完成或训练/推理收尾）时调用：self.profiler_npu.stop()
  
              # ... existing code ...
  
          def execute_model(
              self,
              scheduler_output: "SchedulerOutput",
          ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
              # ... existing code ...
              # Keep the installed execute_model body and its intermediate_tensors handling.
              # Advance the manual profiler at the end of each execution; cover early returns too.
              
  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # 驱动 schedule，对部分decode step进行采集
              
              # ... existing code ...

**SGLang引擎**

- **参考版本**：SGLang master分支
- **修改文件**：``sglang/python/sglang/srt/model_executor/model_runner.py``

.. code-block:: diff

      # ... existing imports ...
  +   import os
  +   import torch_npu

      class ModelRunner:
  
          def __init__(self, *args, **kwargs):
              # ... existing init code ...
              
  +           # profile采集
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
  +                   # 跳过前29步，warmup一步，采集30步，重复1次。
  +                   schedule=torch_npu.profiler.schedule(wait=29, warmup=1, active=30, repeat=1),
  +                   on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('ROLLOUT_PROFILE_PATH'), analyse_flag=True)  # 采集数据保存路径，是否在线解析
  +               )
  +               self.profiler_npu.start()
  +               # 采集结束（schedule 完成或训练/推理收尾）时调用：self.profiler_npu.stop()
  
          def forward(self, forward_batch, **kwargs):
              # ... existing code ...

  +           if self.profiler_npu is not None:
  +               self.profiler_npu.step()  # 驱动 schedule，对部分decode step进行采集

              return output

3. update_policy (Actor & Critic) 阶段精细化采集
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Update阶段包含前向和反向传播。统一模型引擎下，mini-batch循环由
``verl/workers/engine_workers.py`` 中的 ``TrainingWorker.train_mini_batch``
驱动，它会对每个mini-batch调用 ``train_batch``。

**FSDP后端**

FSDP后端支持设置对mini-batch和micro-batch的粒度进行采集。
mini-batch级别请插桩 ``TrainingWorker.train_mini_batch``；
micro-batch级别请插桩FSDP引擎的 ``forward_backward_batch`` 中的
micro-batch循环。

- **修改文件**：``verl/workers/engine_workers.py``
  （``TrainingWorker.train_mini_batch``，mini-batch粒度）或
  ``verl/workers/engine/fsdp/transformer_impl.py``
  （``FSDPEngine.forward_backward_batch``，Micro-Batch 粒度）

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
  +              # 准备 profiler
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
  +                  # 仅采集第一个 mini-batch（包含所有 micro-batch 的计算和一次优化器更新）
  +                  schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +                  on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(os.environ.get('UPDATE_PROFILE_PATH'), analyse_flag=True)
  +              )
  +              if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                  self.prof_npu.start()

             for batch_idx, mini_batch_td in enumerate(dataloader):
                 # ... 内部调用 self.train_batch(mini_batch_td)，后者在引擎内部
                 # 对每个 micro-batch 执行 Forward & Backward，并完成一次优化器更新 ...
                 with torch.profiler.record_function(f"mini_batch{batch_idx}"):
                     actor_output = self.train_batch(mini_batch_td)
                 # Preserve the existing self.profiler.step() and output handling below.

  +              if self.step == int(os.environ.get('PROFILE_STEP', 1)) and os.environ.get('UPDATE_PROFILE', "false") == "true":
  +                  # 驱动 schedule，对 mini-batch 进行采集，如果想对 micro-batch 进行，则将self.prof_npu.step()移动到 micro-batch 循环内
  +                  if str(torch.distributed.get_rank()) in os.environ.get('PROFILE_RANKS', "0").split(','):
  +                      self.prof_npu.step()
  +          # 此 mini-batch 结束
  +          self.step += 1


**Megatron后端**

Megatron后端支持以mini-batch的粒度进行采集，入口同样是
``TrainingWorker.train_mini_batch``：Megatron引擎内部会调用Megatron的
流水并行forward/backward调度并执行一次优化器step。

- **修改文件**：``verl/workers/engine_workers.py``
  （``TrainingWorker.train_mini_batch``）—— 与上方FSDP代码片段完全一致，
  建议将输出目录改名（例如 ``./outputs/megatron_actor_update_profile``）
  以区分不同后端的trace。

4. compute_log_prob (Actor & Ref) 阶段精细化采集
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

该阶段计算新旧策略的概率分布。统一模型引擎下，actor和ref的log-prob
计算都走 ``TrainingWorker.infer_batch``，最终分发到对应后端引擎的
``BaseEngine.infer_batch`` 上。

**FSDP后端**

FSDP后端允许在micro-batch级别进行精细控制，可在FSDP引擎forward过程
的micro-batch循环内插桩。

- **修改文件**：``verl/workers/engine/fsdp/transformer_impl.py``
  （``FSDPEngine.forward_backward_batch`` / ``forward_step``）

.. code-block:: diff

      # ... 引入依赖 ...
  +   import torch_npu

      class FSDPEngine(BaseEngine):

          def forward_backward_batch(self, data: TensorDict, loss_function, forward_only=False):

  +           role = "Ref" if forward_only and not self.optimizer_config else "Actor"
  +           # 准备 profiler (配置同上，略)
  +           experimental_config = torch_npu.profiler._ExperimentalConfig(...)
  +           self.prof_npu = torch_npu.profiler.profile(
  +               # ...  (配置同上，略)
  +               # wait=0, warmup=0, active=1: 直接采集第一个 micro-batch
  +               schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
  +               on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./outputs/{role}_compute_log_prob", analyse_flag=True)
  +           )

  +           # forward_backward_batch 被 ref 和 actor 共用，通过 role 标志位区分；
  +           # 如需采集 actor_compute_log_prob，可改为 role == "Actor":
  +           if role == "Ref":
  +               self.prof_npu.start()

              for micro_batch in micro_batches:

                  # ... 原始计算逻辑 ...
                  with torch.no_grad():
                      output = self.forward_step(micro_batch, loss_function, forward_only=True)

  +                   # 驱动 schedule，对 micro-batch 进行采集
  +                   if role == "Ref":
  +                       self.prof_npu.step()

                  # ...


**Megatron后端**

Megatron后端的micro-batch调度由Megatron的流水并行
``forward_backward_func`` 内部管理，暂不支持通过简单的代码插桩进行
micro-batch 级别的精细化采集。建议使用全局profiler配置进行采集。
