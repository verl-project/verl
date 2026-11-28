NPU 常见问题解答
================

Last updated: 11/17/2026.

本文档总结了在 NPU 上执行 VERL 训练和推理时遇到的常见问题及解决方案。

环境配置问题
------------

Q1： NPU 设备不可见怎么办？
~~~~~~~~~~~~~~~~~~~~~~~~~~~

**问题现象**：torch_npu.npu.is_available() 返回 False

**解决方案**：

.. code-block:: bash

   # 检查设备可见性
   echo $ASCEND_RT_VISIBLE_DEVICES
   
   # 设置可见设备并禁用ray自动设置
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
   
   # 检查驱动状态
   npu-smi info

调试和诊断
----------

Q2： 如何启用 NPU 性能分析？
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

将以下 Hydra 配置覆盖项追加到训练命令中，其他 worker 的配置参见性能采集指南：

.. code-block:: text

   global_profiler.tool=npu \
   global_profiler.steps=[1] \
   actor_rollout_ref.actor.profiler.tool=npu \
   actor_rollout_ref.actor.profiler.enable=true \
   actor_rollout_ref.actor.profiler.all_ranks=true \
   actor_rollout_ref.actor.profiler.save_path=/path/to/output \
   actor_rollout_ref.actor.profiler.tool_config.npu.discrete=true \
   'actor_rollout_ref.actor.profiler.tool_config.npu.contents=[npu,cpu]' \
   actor_rollout_ref.actor.profiler.tool_config.npu.level=level1 \
   actor_rollout_ref.actor.profiler.tool_config.npu.analysis=true

Q3： 如何排查 NPU 训练失败的问题？
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**排查步骤**：

1. 检查环境变量配置
2. 验证设备可见性
3. 检查 CANN 版本兼容性
4. 查看日志中的具体错误信息
5. 使用最小化示例复现问题

**启用详细日志**：

.. code-block:: bash

   # VERL 框架日志
   export VERL_LOGGING_LEVEL=DEBUG
   
   # 昇腾 NPU 日志（0=DEBUG, 1=INFO, 2=WARNING, 3=ERROR）
   export ASCEND_GLOBAL_LOG_LEVEL=0
   export ASCEND_SLOG_PRINT_TO_STDOUT=1
   
   # HCCL 通信日志
   export HCCL_DEBUG=INFO

常见错误信息
------------

Q4： "torch_npu detected, but NPU device is not available or visible"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**原因**：NPU 驱动未正确安装或设备不可见

**解决方案**：检查驱动安装状态和 ASCEND_RT_VISIBLE_DEVICES 设置

Q5： "KeyError: decoder.layers.0.self_attention.q_layernorm.weight"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**原因**：MindSpeed版本过低

**解决方案**：切换MindSpeed至 2.3.0_core_r0.12.1

Q6： "AssertionError: Weight ... is too large to fit in the bucket"
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**问题现象**：在分布式训练权重同步时，出现如下错误：

.. code-block:: text

   AssertionError: Weight model.embed_tokens.weight(torch.Size([151936, 4096]), torch.float32) is too large to fit in the bucket.
   Please increase rollout.update_weights_bucket_megabytes(2048 MB).

**原因**：模型某个权重张量的大小超过了权重传输 bucket 的默认容量（2048 MB）。在 verl 框架中，模型权重通过 bucket（缓冲区）进行分块打包传输。当单个权重张量超过 bucket 大小时，断言检查失败。

**权重大小计算方法**：

权重张量的内存占用（字节）= 各维度大小的乘积 × 每个元素的字节数

其中数据类型对应的字节数为：

- ``torch.float32`` → 4 字节
- ``torch.float16`` / ``torch.bfloat16`` → 2 字节
- ``torch.int8`` → 1 字节

以本例中的 ``model.embed_tokens.weight`` 为例：

.. code-block:: text

   张量形状: torch.Size([151936, 4096])
   数据类型: torch.float32 (4 字节)
   权重大小 = 151936 × 4096 × 4 = 2,489,319,424 字节 ≈ 2374 MB

   默认 bucket 大小 = 2048 MB < 2374 MB → 触发断言失败

**解决方案**：在启动训练时增加 ``update_weights_bucket_megabytes`` 参数，使 bucket 容量大于最大权重张量的内存占用：

.. code-block:: text

   actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096

**参数值选择建议**：

1. **计算模型中最大权重张量的内存占用**：遍历模型所有参数，找出 ``nbytes`` 最大的那个，将其转换为 MB（除以 1024²）。

2. **向上取整到 2 的幂次**：为便于内存分配和管理，建议将计算结果向上取整到最近的 2 的幂次（如 2048、4096、8192 等）。例如最大权重为 2374 MB，则取 4096 MB。

3. **预留适当余量**：考虑到内存对齐和运行时开销，建议 bucket 大小至少为最大权重大小的 1.2~1.5 倍，再向上取整到 2 的幂次。

4. **注意内存限制**：bucket 大小会直接影响 worker 节点的内存占用，设置过大会导致 OOM。应在满足权重传输需求的前提下，尽量选择较小的值。

**常见模型的推荐值**：

.. list-table::
   :header-rows: 1

   * - 模型规模
     - 典型最大权重形状
     - 推荐 bucket 大小
   * - 7B (Qwen2 等)
     - [151936, 4096] float32
     - 4096 MB
   * - 14B
     - [152064, 5120] float32
     - 4096 MB
   * - 72B
     - [152064, 8192] float32
     - 8192 MB

Q7： 非共享存储下 checkpoint 文件缺失
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**原因**：每个 rank 都必须能够读取恢复状态所需的元数据和分片。分散保存在各节点本地目录中的
checkpoint，不会自动成为每个节点上都完整可读的 checkpoint。

当前 Megatron checkpoint 目录结构包括：

.. code-block:: text

   /path/to/ckpt/
   ├── ckpt_contents.json
   ├── transformer_config.json   # 保存 extra 时存在
   ├── model/dist_ckpt/          # 保存模型分片时存在
   ├── optimizer/dist_ckpt/      # 保存优化器状态时存在
   └── extra/dist_ckpt/          # 保存额外状态时存在

先读取 ``ckpt_contents.json`` 确认保存的内容与路径。Megatron 在相应的 ``dist_ckpt/``
子目录中管理 ``.metadata`` 等分布式 checkpoint 元数据，不应假定这些文件位于 checkpoint 根目录。
启用 HF 权重导出时，模型文件位于 ``model/huggingface/``。

**解决方案**：优先使用所有节点均可按相同路径访问的共享存储。使用节点本地存储时，需从保存节点
汇集全部必要分片，并同步完整的 checkpoint 目录树，包括 manifest、存在时的 transformer 配置，
以及每个已保存子目录中的元数据。仅复制根目录元数据不足以恢复 checkpoint。
应等待保存完成后再同步，并在每次保存后重新同步。

目录结构和旧 checkpoint 的迁移方法参见 `Checkpoint 管理 <../../../advance/checkpoint.rst>`_。

参考资料
--------

- `昇腾性能调优指南 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/dev_guide/performance/perf_tuning_on_ascend.html>`_
- `昇腾快速上手说明 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/get_start/quick_start.html>`_
- `NPU-CI 添加指导 <https://verl.readthedocs.io/en/latest/ascend_tutorial/zh/contribution_guide/ascend_ci_guide.html>`_
- Ascend NPU 文档: https://www.hiascend.com/document
- CANN 工具包文档: https://www.hiascend.com/software/cann

获取更多帮助
------------

如果以上 FAQ 无法解决您的问题，请：

1. 查看完整的错误日志
2. 在 GitHub Issues 中搜索类似问题
3. 提供详细的错误信息和环境配置
4. 提供最小可复现示例
