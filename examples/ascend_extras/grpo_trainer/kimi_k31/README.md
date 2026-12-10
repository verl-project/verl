# Kimi K3.1：8 层、32 专家随机权重 GRPO 用例

本用例保留 K3.1 的 KDA/DSA 混合结构，不把 `kimi_k31` 改名成 K3。
文本主干为 8 层、32 个 routed experts，原始 hidden size、词表和视觉结构保持不变。
DSA 位于第 4、8 层，`index_topk=2048`。随机权重仅用于训练、推理及同步功能验证，不能用奖励涨幅评价模型能力。

训练直接使用 FSDPTurbo 原生 `KimiK3DSAForConditionalGeneration`，DSA attention 和 Lightning Indexer 均来自 `fsdp_turbo.models.kimi.kimi_k3.dsa`。
verl 只保留 RL 的图文路由对齐、R3 显式参数传递和 indexer 冻结策略，不实现 DSA 前向或注册 DSA attention 后端。
GRPO 不对离散 Top-K 路由产生梯度，因此训练保留 indexer 权重，更新注意力和其他可训练权重；不引入额外的 indexer 训练目标。
推理使用同级 `vllm-ascend` 中的 K3.1 DSA 实现。

## 版本

- FSDPTurbo：`feat/kimi-k3-dsa-8p-acceptance` 的 `2092008ffe72780a0c3b3aeb3f32f37d13591329`，或提供相同原生 DSA 接口的兼容版本；旧 main 不包含该接口。
- vLLM-Ascend：官方 `releases/v0.30.0`，基线 `339ac7e97945561b1570fbfc5427e7ec2fd45d5c`，叠加用户提供的 K3.1 patch。
- vLLM：官方 `v0.30.0`，`ced6857afa0ea7b2e3f0846a62e1394e90f15607`。
- CANN：9.2.0；Ascend 950DT；指定容器 `fsdpturbo-kimi-k31-verl`。
- KDA 依赖：`flash-linear-attention-npu-a5==26.9.1+dev5cc6990`，与当前 `Dockerfile.a5` 一致；已有旧 K3 镜像也需检查此包。

## 生成随机权重

```bash
BASE=/mnt/share/g00815994/kimi-k31-1026
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PYTHONPATH="$BASE/FSDPTurbo:$BASE/verl:$PYTHONPATH"
cd "$BASE/verl"
python examples/ascend_extras/grpo_trainer/kimi_k31/prepare_random_model.py \
  --target "$BASE/models/kimi-k31-8layer-32expert-random" \
  --turbo "$BASE/FSDPTurbo" --verl "$BASE/verl" --layers 8 --experts 32 --seed 42
```

脚本保留原始 tokenizer/processor，只刷新配置别名及两个 RL adapter 文件，分片生成 safetensors。FSDPTurbo 模型实现通过已安装包导入，不再复制到 checkpoint。`--refresh-code` 不重写权重或模型配置，并移除旧生成的 `kimi_k31_dsa.py`。
`random_init.json` 记录随机种子、层数、专家数和权重大小。已有完整 checkpoint 不会被覆盖。

## 运行

```bash
BASE=/mnt/share/g00815994/kimi-k31-1026
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export KIMI_BACKEND_ROOT="$BASE"
export MODEL_PATH="$BASE/models/kimi-k31-8layer-32expert-random"
export NPUS_PER_NODE=8 TURBO_EP_SIZE=8 ROLLOUT_TP=8
# 184 的管理网卡；其他机器按实际接口设置。
export HCCL_SOCKET_IFNAME=enp35s0f2 GLOO_SOCKET_IFNAME=enp35s0f2
export VERL_TOTAL_TRAINING_STEPS=2 VERL_VLLM_ENFORCE_EAGER=True
bash "$BASE/verl/examples/ascend_extras/grpo_trainer/kimi_k31/run.sh"
```

默认复用现有 CountBenchQA 数据路径。可用 `TRAIN_FILE`、`TEST_FILE` 指定自己的 Parquet 文件。
首次调试使用 eager，完成两次 actor 更新及同步后再单独验证图模式。
训练日志位于 `$BASE/verl/logs`，本次构建、测试和诊断记录位于 `$BASE/.codex_cache`。

多模态数据通过 Kimi adapter 以单元素文本批次交给 processor，以保持图片占位符与媒体顺序一致。

当前官方 0.30 分支已删除旧定制 K3 的 `kimi_training_backend`、`kimi_training_causal_conv1d` 和 `kimi_kda_oproj_fp32_reduce` 配置项；本用例使用该分支原生的 KDA 接口。

0.30 的 RL 配置使用 `additional_config.rl_config.enabled=true`，该官方开关强制 `weight_nz_mode=0`；旧环境变量 `VLLM_ASCEND_ENABLE_NZ=0` 已废弃。

K3.1 的 rollout adapter 使用 vLLM 0.30 原生 `image` 模态，并将 HF 的尺寸媒体提示还原为 `<|kimi_image_placeholder|>`，由 vLLM 按真实图片大小扩展。旧定制 K3 的 `vision_chunk` 输入映射保持原样。

## 独立单机推理服务

在 184 的 `fsdpturbo-kimi-k31-verl` 容器中运行：

```bash
bash /mnt/share/g00815994/kimi-k31-1026/verl/examples/ascend_extras/grpo_trainer/kimi_k31/serve.sh
```

该脚本按最新命令使用 `--load-format dummy` 初始化权重，使用 TP=8、DP=1、EP、`FULL_DECODE_ONLY`、`max_num_seqs=24` 和显存比例 0.95，监听 21006。日志保存在 `$BASE/.codex_cache/serve-21006/server.log`，不启动训练。

KDA 的 `ascend_conv1d_weight` 是注册在 `conv1d` 子模块上的派生参数，由同层 `conv1d.weight` 加载后刷新。这样 vLLM 的逐层权重同步会同时处理源权重和派生权重，避免父层参数在 meta 状态下丢失更新；decode 使用更新后的打包卷积权重。

SFA 的混合分页缓存使用非连续 NoPE/RoPE 视图时，只归一化并旋转本轮 token，再通过分页 scatter 原地写回，避免融合算子复制整个缓存导致图捕获 OOM。


## 采样后多模态输入重建

agent loop 为评分和训练重建图片输入时，通过 processor adapter 解码 token。
Kimi adapter 保留媒体特殊 token，并把带尺寸的媒体块还原为
`<|kimi_image_placeholder|>`，交由原生 processor 按图片顺序重新编码。
直接用 `skip_special_tokens=True` 会删掉媒体标记，导致
`image placeholder count 0 != image_prompts count 1`。
重建仍保留原生图片数量检查，不补造或忽略缺失的图片占位符。


GRPO 不启用 critic 时不会生成 `values`；关闭 KL reward 时也不会生成独立的
`token_level_rewards`。V1 trainer 的优势和指标计算只读取本轮实际启用、已产生的
可选字段，未启用 KL reward 的指标继续使用 `rm_scores` 作为奖励。

## R3、sleep 与 rollout 图模式

Kimi K3/K3.1 在 RL 配置下启用 `enable_rollout_routing_replay=True` 时，
rollout 返回每个模型 token、每一 MoE 层实际执行的 expert ID 和 BF16 路由权重。
传输宽度为 `3 * top_k`：依次存放 ID、权重低字节、权重高字节；
调度器与 worker 使用同一宽度，训练端解码并校验完整多模态 token 行。
权重在捕获前按模型计算 dtype 舍入，与 MoE 实际使用的值一致。
关闭 R3 或运行其他模型时仍使用 vLLM 原有的路由捕获格式。
即使 DP=1，Kimi 的 TP/SP 也会把 token 行分到各个 TP rank；捕获端必须
先收集全部分片，再去掉全局尾部 padding，不能只保存本地分片。
v2 worker 的完整 token 数从 `ForwardContext.additional_kwargs` 或
`batch_descriptor` 读取，兼容旧版 `ctx.num_tokens`。TransferQueue 的单轮
agent 在返回前校验所有已执行 MoE 行，拒绝空洞、重复 ID 和无效权重；
首个 dense 层不参与该检查。

逐项验证时，先设置 `free_cache_engine=False`、`enable_sleep_mode=False`
并使用 eager 验证 R3，再打开 sleep/free cache，最后令
`VERL_VLLM_ENFORCE_EAGER=False` 验证 `FULL_DECODE_ONLY`。
图模式使用 0.30 的嵌套字段
`additional_config.rl_config.sleep_mode_extra_cleanup=True`，在 sleep 时清理
HCCL/attention workspace，并在 weights、KV cache 分阶段恢复后重新捕获图。
`free_cache_engine=True` 继续执行实际的权重和 KV cache 释放。

当前运行时在 full graph + sleep 组合下使用融合 prefill MM/ReduceScatter
可能触发 AICPU/KFC 507018。该组合的 Kimi O-projection prefill 使用已有
MM + ReduceScatter 路径；decode 仍执行真实图捕获和回放。eager、未启用
sleep 或没有 full graph 的模式继续保留融合 prefill。

此前功能兼容验收使用真实 actor 更新和权重同步后的概率 Pearson > 0.99、
概率绝对差均值 < 0.01。这不代表当前 log-prob 对齐目标已通过；
当前目标是有效生成 token 上的 `mean(abs(rollout_logp - actor_logp)) <= 0.01`。
逐项运行证据位于 `$BASE/.codex_cache/features-184-20261028`，
188 的图模式对照和正式回归位于 `$BASE/.codex_cache/graph-188-resume-20261028`；
未完成的阶段不能视为通过。

训练侧 `kimi_k31_r3.py` 用继承式组件适配显式传递完整模型行路由，
覆盖多模态封装、语言模型、decoder 和 packed MoE；普通残差与
attention residual 路径都将路由张量作为重计算输入。前向采用 rollout
捕获的 BF16 权重，梯度通过当前 gate 在回放 expert ID 上的评分传播。
padding 行由 `router_replay_mask` 排除，不替换真实 token 的路由。
受控模型视图刷新时必须同时复制 `kimi_k31_r3.py`。

自然 rollout 的路由只包含已执行的 `T-1` 个因果行。图片展开后按有效
模型行对齐该载荷；最后一个采样 token 尚未在 rollout 前向执行，其
HF 行与 padding 一起被 mask 排除，使用普通 gate，不伪造回放权重。

level 2 sleep 会丢弃 `weights` 池中的非模块 tensor。AllToAll 分发器的
`expert_ids_per_ep_rank` 是静态路由元数据，唤醒 weights 后必须原地重建，
以恢复内容并保留已捕获图的存储地址。只恢复 `model.named_buffers()`
无法覆盖这张表；本用例的 worker 在 weights 唤醒阶段执行该恢复。

## DSA 融合 attention 精度对照

当训练侧 `turbo_config.model.attn_implementation=flash_attention_2` 时，
FSDPTurbo 原生 DSA 直接调用其设备分发 `flash_attention_forward`；verl 不再注册全局 FA2 后端。
该后端在 NPU 上保留四维因果 + Top-K 掩码，使用 BNSD 和 `sparse_mode=0`。
不能使用 Transformers 通用 FA2 的变长序列分支处理该掩码，否则会将其
误认为二维 padding，导致错误的累计序列长度，或丢失稀疏选择。
CPU/eager 路径同样使用 FSDPTurbo 原生实现。原生 indexer 采用稳定排序处理同分 Top-K；切换前后的数值必须重新验证。对照必须统计有效生成 token 的
`mean(abs(rollout_logp - actor_logp))`，本轮目标为不高于 0.01；
单算子前后向通过不等于整模精度通过。

## 启动配置补齐（2026-10-31）

`run.sh` 和 `serve.sh` 在任何 Python/Ray/NPU 初始化之前共用
`runtime_env.sh`。它初始化 `CANN_ENV_SCRIPT`（默认已验证的
`/usr/local/Ascend/cann-9.2.0/set_env.sh`），统一插件源码路径，并将
该插件的 `custom_transformer` 目录放在 `ASCEND_CUSTOM_OPP_PATH` 首位；
已有其他 vendor 路径保留。只有目录存在时才添加路径，算子包仍需预先编译安装。
`VLLM_PLUGINS`、V2 runner、`VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1`
和缓存目录也在此统一设置。外部显式设置的这些开关保持有效。
训练入口将 CANN/OPP、PATH、LD_LIBRARY_PATH 和缓存环境传给 Ray worker。
两个入口默认使用当前已验证环境的 `enp35s0f2` 网卡；换机器时请显式设置
`HCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME`。任务端口及实际硬件拓扑仍可外部覆盖，
没有把 188 某次实验的临时 HCCL 端口写成默认值。

`serve.sh` 支持与训练相同的 `MODEL_PATH` 和插件目录选择，启动前刷新
受控模型代码，默认 `KIMI_SERVE_LOAD_FORMAT=auto` 读取真实 checkpoint；
只有显式设为 `dummy` 才跳过读取权重。端口可用 `KIMI_SERVE_PORT` 设置。
TP/DP 使用 `ROLLOUT_TP`/`ROLLOUT_DP`，上下文、KV cache、eager 和 shared-expert
DP 使用下面与训练共用的变量。独立服务也启用 RL 权重布局配置，保持 NZ 关闭。

可选择 `precision.env.sh` 集中使用之前外层命令里的 32-token 对照参数：

```bash
# 在 verl 根目录；TRAIN_FILE 应指向你准备好的仅图文数据。
entry=examples/ascend_extras/grpo_trainer/kimi_k31
export MODEL_PATH=/path/to/prepared-kimi-k31-model
export TRAIN_FILE=/path/to/image-text-only.parquet
export KIMI_RUNTIME_CONFIG="$PWD/$entry/precision.env.sh"
bash "$entry/run.sh"
# 独立推理也可使用相同配置：bash "$entry/serve.sh"
```

| 变量 | 普通训练默认 | precision.env.sh 默认 |
| --- | --- | --- |
| `VERL_KIMI_ATTN_IMPLEMENTATION` | eager | flash_attention_2，actor/ref 一致 |
| `VERL_KIMI_SHARED_EXPERT_DP` | False | True |
| `VERL_VLLM_ENABLE_SLEEP_MODE` / `VERL_VLLM_FREE_CACHE_ENGINE` | True / True | False / False |
| `VERL_MAX_RESPONSE_LENGTH` | 512 | 32 |
| `VERL_VLLM_MAX_MODEL_LEN` | prompt + response + 图像余量 | 2048 |
| `VERL_VLLM_MAX_NUM_SEQS` / `VERL_VLLM_MAX_NUM_BATCHED_TOKENS` | 32 / 4096 | 16 / 2048 |
| `VERL_VLLM_KV_CACHE_MEMORY_BYTES` | 不指定，由引擎决定 | 每 rank 2147483648 |
| `VERL_VLLM_GPU_MEMORY_UTILIZATION` | 0.6 | 0.45 |
| `VERL_PPO_MAX_TOKEN_LEN_PER_GPU` | (prompt + response) / 2 | 2048 |
| `TRAIN_BATCH_SIZE` / `ROLLOUT_N` / `PPO_MINI_BATCH_SIZE` | 16 / 4 / 16 | 8 / 2 / 8 |
| `VERL_TOTAL_TRAINING_STEPS` | 2 | 1 |

配置只为未设置的变量提供默认值，可在外部覆盖。图模式仍使用现有
sleep/workspace 清理与重新捕获流程。使用已经启动的多机 Ray 集群时，
各节点必须使用相同运行环境，已有 worker 不会因重新 source 脚本而更新。

该配置不会筛选数据，不会强制生成到 32 token，也不会禁用 optimizer 更新；
普通训练入口仍执行真实训练。历史的 forward-only 诊断器和模型抓取钩子没有
混入正式入口。之前诊断插件中的 FP32 投影、卷积激活拆分、norm 拆分属于
独立数值实验，不能通过这些环境变量自动获得，也没有纳入本次 verl 修改。
同样，FSDPTurbo 可选 FLA 导入修复以及推理侧 R3/sleep 修复仍是底座代码依赖，
不能仅靠启动参数替代。当前 log diff mean 目标尚未达成。

## R3 开关与原生 DSA 的边界

`run.sh` 的 `ROLLOUT_CONFIG` 中配置
`actor_rollout_ref.rollout.enable_rollout_routing_replay=True`。
这是 verl 编排的训推路由重放：推理侧捕获已执行专家及权重，verl 传递并对齐图文展开后的行，训练 MoE 显式接收重放载荷。
仅打开推理侧 `enable_return_routed_experts` 不等于完整 R3。
原生 DSA 负责注意力选 token，与 MoE 选专家的 R3 是两套机制。
原生训练前向可能计算 indexer KL，但当前 RL adapter 冻结 indexer，且不把该辅助值加入 RL loss；独立 FSDPTurbo 的 CE+KL 用例不受影响。

### 184 CANN compatibility for the precision profile

The 2026-11-02 paired-process control (two TP8 HCCL groups on the same eight
NPUs) passed with `/home/pkg/920_b110_20261017/cann-9.2.0/set_env.sh` and
`HCCL_OP_EXPANSION_MODE=AI_CPU`. The `/usr/local/Ascend/cann-9.2.0` path failed
that control with `libccl_kernel.so: undefined symbol: RunAicpuCommInit`.
`precision.env.sh` selects the validated existing tree when available; an
explicit `CANN_ENV_SCRIPT` always takes precedence. This does not change the
system installation. `run.sh` already uses dynamic HCCL host/NPU socket ports.
The R3 A/B test uses the same runtime settings for both modes.


### Kimi BF16 precision alignment

`precision.env.sh` enables `VERL_KIMI_PRECISION_ALIGNMENT=True`. Both `run.sh`
and `serve.sh` pass it to `additional_config.rl_config.kimi_precision_alignment`.
This requires the matching vllm-ascend Kimi precision implementation; copying
only the launcher is insufficient. Set the variable to `False` to compare the
original fused path. This option changes numerical rounding of BF16 TP output
projections, convolution activation and KDA output norm; it does not change
R3 route capture, token selection or the reported precision metrics. It is
independent of `rl_config.enable_training_consistency`, which requests FA3 and
is not suitable for this MLA/DSA path. Eager TP8/EP8 image-text RL is the
validation scope. The historical ~0.02 log difference was a text forward-only
control; the historical image-text 32-token control was ~0.03517.

## feat/kimi-k31/1029 原生训练底座

当前 RL adapter 继承 `fsdp_turbo.models.kimi.kimi_k31.dsa.KimiK31ForConditionalGeneration`，配置、MoE、decoder 和视觉类均来自同一 `kimi_k31` 目录。
`prepare_random_model.py --refresh-code` 保持现有权重和 tokenizer，仅刷新 RL loader；旧配置加载名映射到新的原生 K3.1 配置。
8 层图文/R3 验证使用 native eager indexer + FlashAttention 主注意力；可选 AscendC sparse MLA 不在该轮验证范围。
