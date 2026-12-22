# 在昇腾 A3 上用 VeOmni 训练 Qwen4-35B-A3B GRPO

Last updated: 12/22/2026.

这份示例在一台 **16 张逻辑 NPU 可见**的 A3 上运行 10 步纯文本 GRPO。verl 负责调度训练，VeOmni 更新 actor，vLLM-Ascend 生成回答。示例直接使用 verl 主干已有的 VeOmni 引擎，依赖 [VeOmni #1616](https://github.com/ByteDance-Seed/VeOmni/pull/1616) 提供的 Qwen4 MoE 支持。无需安装 FSDP-Turbo 或给 verl 打补丁。

## 准备环境

在已加载 CANN 的[昇腾训练环境](../../get_start/install_guidance.rst)中，进入 verl 仓库根目录。使用新的 Ray 会话，确保所有 worker 的运行环境一致。下表列出 10 步实测使用的版本。

| 组件 | 实测版本 |
| --- | --- |
| Python / CANN | 3.12.13 / 9.3.0.P253 (Linux aarch64) |
| PyTorch / torch-npu | `2.13.0+cpu` / `2.13.0.post1` |
| Transformers / xgrammar | `5.26.0` / `0.2.9` |
| Ray / triton-ascend | `2.48.0` / `3.6.0.post2` |
| verl | [eb5e6920](https://github.com/verl-project/verl/commit/eb5e6920883b9936ad2eaacc03b95feb47e3ab5d) |
| VeOmni | [7780f636](https://github.com/ByteDance-Seed/VeOmni/pull/1616/commits/7780f63605e7d2a9caf47abef73ca730b2bb6b3c) |
| vLLM | [99330f37](https://github.com/vllm-project/vllm/commit/99330f377dc502ffdfeec5a9912aa884f61cf871) |
| vLLM-Ascend | [60eefc2a](https://github.com/vllm-project/vllm-ascend/commit/60eefc2ac81d8a907aa4bee3c2fc4047f2082037) |
| MindSpeed-OPS | [ad91dee6](https://gitcode.com/Ascend/MindSpeed-OPS/commit/ad91dee6f8cb639a0a2bb13a0844bf7d81f4bca9) |

使用表中配套的 vLLM 和 vLLM-Ascend 构建，包含为 A3 编译的 vLLM-Ascend 扩展。vLLM 需要能识别实际版本、返回路由专家 ID，并在休眠时保留指定权重。确保环境可以导入 `fla_npu`、MindSpeed-OPS 的 Python 包，且已加载所需自定义算子。

以下命令将实测版 VeOmni 放在单独的目录里。若使用表中较早的 verl 快照，先把配套脚本复制到下文指定的位置。启动前检查打印出的包路径。

```bash
git clone https://github.com/ByteDance-Seed/VeOmni.git ../VeOmni-qwen4
git -C ../VeOmni-qwen4 fetch origin refs/pull/1616/head
git -C ../VeOmni-qwen4 switch --detach 7780f63605e7d2a9caf47abef73ca730b2bb6b3c
export PYTHONPATH="$PWD/../VeOmni-qwen4:$PWD:${PYTHONPATH:-}"
python3 - <<'PY'
import fla_npu, mindspeed_ops, veomni, verl, vllm, vllm_ascend
print(verl.__file__, veomni.__file__, vllm.__version__, vllm_ascend.__file__)
PY
```

## 准备权重和数据

已有本地文件时，直接设置 `MODEL_PATH`、`TRAIN_FILE` 和 `TEST_FILE` 的绝对路径，跳过下载。否则在联网环境执行下面的命令，准备包含分词器和全部 safetensors 分片及索引的 [Qwen4 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) 和 [verl 格式的 AIME 数据](../../../../data/aime_variants.md)。

```bash
export RAY_DATA_HOME="$HOME/verl-data"
export MODEL_PATH="$RAY_DATA_HOME/models/Qwen4-35B-A3B"
export TRAIN_FILE="$RAY_DATA_HOME/datasets/dapo-math-17k/data/dapo-math-17k.parquet"
export TEST_FILE="$RAY_DATA_HOME/datasets/aime/aime2025.parquet"

hf download Qwen/Qwen4-35B-A3B --local-dir "$MODEL_PATH"
hf download BytedTsinghua-SIA/DAPO-Math-17k data/dapo-math-17k.parquet \
    --repo-type dataset --local-dir "$RAY_DATA_HOME/datasets/dapo-math-17k"
python3 examples/data_preprocess/aime.py --output-dir "$RAY_DATA_HOME/datasets/aime"
```

训练器会读取两份数据。`TRAIN_FILE` 使用 `math_dapo` 奖励函数。短跑关闭了测评，初始化验证数据加载器时仍需要 `TEST_FILE`。只有题目和答案两列的原始 AIME 文件需要先转换。

## 启动 Qwen4 GRPO 训练

脚本默认 `TRUST_REMOTE_CODE=False`。实测时启用了权重中的自定义代码，请先审阅权重目录里的 Python 文件，再启用该选项。先执行以下命令检查合成配置，这一步会写入运行目录，不启动训练。

```bash
export TRUST_REMOTE_CODE=True
script=examples/ascend_extras/grpo_trainer/run_qwen4_35b_veomni.sh
RUN_DIR="$(mktemp -d /tmp/q4-cfg.XXXXXXXX)" bash "$script" --cfg job
```

确认 `model_engine: veomni`、actor 侧 `R3` 和 rollout 侧 `load_format: safetensors`。每次执行都在权重目录之外使用全新的、路径较短的可写目录。在同一终端继续执行以下命令。环境不支持 NUMA 交错分配时，可去掉 `numactl --interleave=all`。

```bash
set -o pipefail
export RUN_DIR="$(mktemp -d /tmp/q4-run.XXXXXXXX)"
echo "$RUN_DIR/train.log"
TOTAL_TRAINING_STEPS=10 numactl --interleave=all bash "$script" 2>&1 | tee "$RUN_DIR/train.log"
```

在另一个终端用 `tail -n 20 -F /path/to/train.log` 持续查看日志，路径替换为启动时打印的实际值。示例默认关闭保存和续训，清理运行目录前请保留日志。

| 配置 | 取值 |
| --- | --- |
| 训练 | FSDP 16、EP 16、PLE 16、Ulysses 1 |
| 推理 | 4 个副本，每个副本 TP 4、PP 1、DP 1、EP 1 |
| 批量 | 16 题，每题采样 5 个回答，PPO mini-batch 16，每卡 micro-batch 1 |
| 长度 | 输入最多 1024、输出最多 2048 token，允许 EOS 提前结束，总上限 3072 |
| 取数 | 前 10,000 行，关闭打乱，过滤过长提示词 |

## 检查结果

确认训练正常退出后，逐步检查 10 步日志。LogP Diff 比较有效回答 token 上 rollout 与旧策略重算的对数概率，不一致计数单独比较 actor 更新和旧策略重算。

```bash
python3 - "$RUN_DIR/train.log" <<'PY'
import re
import sys
from pathlib import Path

steps = []
for line in Path(sys.argv[1]).read_text(errors="replace").splitlines():
    if "training/global_step:" not in line:
        continue
    fields = dict(re.findall(r"([\w/]+):([^\s]+)", re.sub(r"\x1b\[[\d;]*m", "", line)))
    step = int(fields["training/global_step"])
    diff = float(fields["training/rollout_logprobs_diff_mean"])
    valid = float(fields["training/rollout_probs_diff_valid"])
    mismatch = float(fields["actor/old_logprobs_mismatch_count"])
    reward = float(fields["critic/rewards/mean"])
    print(f"step={step} reward={reward:.3f} diff={diff:.7f} valid={valid:g} mismatches={mismatch:g}")
    if valid != 1 or not 0 <= diff < 0.01 or mismatch != 0:
        raise SystemExit(f"Check failed at step {step}")
    steps.append(step)
if steps != list(range(1, 11)):
    raise SystemExit(f"Expected steps 1 through 10, got {steps}")
PY
```

实测 10 步全部通过，LogP Diff 的步均值平均为 `0.008342`，最大的步均值为 `0.009531`，actor 不一致计数始终为 0。Reward 随采样结果波动。这次验证不能说明收敛情况或 AIME 准确率。

## LogP Diff 偏高时怎么排查

1. **核对两端 R3。** 训练侧设置 `actor_rollout_ref.actor.veomni.router_replay.mode=R3`，推理侧设置 `actor_rollout_ref.rollout.enable_rollout_routing_replay=True`。检查引擎是否收到 `enable_return_routed_experts=True`，并核对 `calculate_log_probs=True`。
2. **核对冻结表。** actor 冻结 BF16 的 PLE 查找表。推理端从原始 safetensors 初始化，休眠和唤醒期间保留 `*.ple.ple_embedding.ngram_embedding.*`。该版本权重对应的日志应包含 `Frozen PLE: 128 tables`。原始权重保持只读。
3. **核对输出投影精度。** VeOmni 会重新读取 `hf_config_path`。脚本在 `$RUN_DIR/actor-config` 下的 `config.json` 副本、模型配置覆盖项和 vLLM 的 HF 覆盖项中都指定 `head_dtype=float32`。投影计算精度与参数存储类型可分别设置。
