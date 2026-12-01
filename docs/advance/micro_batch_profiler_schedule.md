# 可选的 Micro-batch Profiler Schedule

Last updated: 11/30/2026.

本功能在已合入的 [PR #8687](https://github.com/verl-project/verl/pull/8687)
之上增加可选采集粒度，保留 mini-batch schedule 的配置与行为。

## 背景

在长序列训练场景中，单个训练 step 的前向、反向计算量和算子数量都较大。如果对完整 step 进行 profiling，生成的 trace 或数据库文件可能过大，导致 1) profiling 文件写入时间和磁盘占用显著增加；2) 数据解析和可视化工具加载变慢，甚至无法打开。

改动前的实现支持在 Actor/Critic update 中按 mini-batch 推进 profiler schedule。它可以只采集指定范围 mini-batch，减小 profiling 文件。但在长序列场景下，一个 mini-batch 内部还会拆分为多个用于梯度累积的 micro-batch。

本特性将 schedule 的采集粒度从 mini-batch 进一步细化到 micro-batch，使用户能够只采集指定训练 step 中的少量 micro-batch。

```text
global training step
  -> update epoch
    -> mini-batch（保留的默认 schedule 单位）
      -> micro-batch（显式选择的 schedule 单位）
```

## 配置

`schedule.step_unit` 默认是 `mini_batch`。`profiler.enable` 仍默认关闭，
`schedule.active` 仍默认 `0`。只有启用 profiler、选择训练 step，并且设置
`step_unit: micro_batch` 与 `active > 0` 时，才使用 micro-batch 分支。
不修改已有任务配置，其 mini-batch 采集行为不变。

下面只在 global step 10 采集 Actor update 中的第 5 个训练 micro-batch：

```yaml
global_profiler:
  steps: [10]
  profile_continuous_steps: false

actor_rollout_ref:
  actor:
    profiler:
      enable: true
      tool: npu
      tool_config:
        npu:
          discrete: true
          schedule:
            step_unit: micro_batch
            skip_first: 3
            wait: 0
            warmup: 1
            active: 1
            repeat: 1
```

Torch 使用相同配置，将 `tool: npu` 和 `tool_config.npu` 改为 `torch`。
Critic 使用 `critic.profiler.tool_config.<tool>.schedule`。
`step_unit` 由 verl 消费，不会传入原生 `torch.profiler.schedule`。

| 设置 | 计数来源 |
| --- | --- |
| 未配置 schedule / `active: 0` | 保留原有完整采集 |
| `active > 0`，省略 `step_unit` 或设置 `mini_batch` | 原有 mini-batch 调用 |
| `active > 0`，设置 `micro_batch` | 每个成功训练 micro-batch 的完成回调 |

## 实现与采集边界

配置判断、Engine 绑定与计数选择集中在现有 `DistProfiler` 类：

- `bind_micro_batch_callback()` 只为启用 micro-batch 分支的训练 Worker 注册回调。
  默认模式、关闭 profiler 和 forward-only Worker 均不注册。
- `step()` 默认仍代表 mini-batch；Engine 回调显式使用 `step_unit="micro_batch"`。
  与配置不匹配的调用不推进，因此保留 PPO 和 SFT 原来的调用点也不会重复计数。
- `BaseEngine` 仅提供通用回调接口，不导入 profiler。每个支持的 Engine 在成功
  forward/backward 后调用一次；推理或失败的 micro-batch 不调用。
- 原有 Actor 外层 `actor_update` 范围不变。仅在 micro-batch 模式，为 Critic 的
  `train_mini_batch` 增加外层范围，并支持独立 `train_batch`。嵌套范围复用活动
  profiler，避免每个 mini-batch 重置计数；保留上游的异步包装与异常清理。

离散模式下，未标记为 scheduled 的 logprob/ref 阶段仍完整采集。
连续模式下，schedule 仍作用于整个共享采集窗口：跳过前面的 batch 也可能丢弃前面的
logprob。窗口可能包含数据准备、optimizer 等间隔操作，不保证只含 forward/backward。

mini-batch 的 Torch 文件后缀仍为 `_mb3-4`；只有显式选择 micro-batch 的离散窗口
使用 `_micro3-4`。索引是该范围内的零基序号；动态 batching 时按 Engine 实际执行顺序。
`profile_continuous_steps` 的原语义不变：连续采集可跨相邻 global step 计数，
离散采集在每次最外层调用时重建。

## 后端范围

FSDP、AutoModel、TorchTitan、VeOmni 的显式 micro-batch 循环已接入完成回调。
Megatron/MindSpeed 的 pipeline schedule 暂无等价完成边界，只有显式开启
micro-batch 分支时才报错；原有 mini-batch schedule 与完整采集均保留。
不新增 barrier，不改变梯度累积、优化器或数据切分逻辑。

## Review 顺序与验证

在仓库根目录先查看功能差异：

```bash
git diff upstream/main...HEAD --stat
git diff upstream/main...HEAD -- verl/utils/profiler/config.py verl/utils/profiler/profile.py
git diff upstream/main...HEAD -- verl/workers/engine_workers.py verl/workers/engine
git diff upstream/main...HEAD -- verl/utils/profiler/torch_profile.py verl/utils/profiler/mstx_profile.py
```

依次确认：默认关闭与 mini-batch 兼容性；类内分支选择；Engine 边界；
嵌套范围不重启；最后核对配置、文档与测试。四份 `_generated_*.yaml` 由脚本生成。
`sft_trainer.py`、`ref.yaml`、既有 `test_torch_profile.py` 与上游一致。

新增 CPU 测试直接调用生产 profiler 类，覆盖配置、绑定、rank gate、计数去重、
异步取消，以及原生 Torch trace 中两种粒度的实际窗口。NPU 用例补充在现有
`tests/utils/test_special_mstx_profile.py`；需要 `torch_npu` 环境。

```bash
python -m pytest -q tests/utils/test_torch_profile.py tests/utils/test_micro_batch_profiler_on_cpu.py
python -m pytest -q tests/utils/test_special_mstx_profile.py  # NPU 环境
pre-commit run --all-files
```

CPU 测试不代替 GPU/NPU 实机验证。真实多 rank、动态 batching、完整 Trainer 调度及
各 Engine 的硬件执行仍需验证；本 PR 保持草稿状态。
