# Low-Precision Rollout and Quantization-Aware Training

Last updated: 12/30/2026

In RL training, rollout usually dominates the step time, and for large MoE models it is bound by memory capacity and bandwidth. Running rollout in low precision:

- shrinks weight memory, leaving more room for KV cache and higher concurrency;
- reduces memory traffic during decode, improving throughput;
- uses FP8/FP4 Tensor Cores on Hopper/Blackwell to speed up prefill.

The cost is a numerical gap between the high-precision trainer and the low-precision rollout (training-inference mismatch). It makes importance sampling and off-policy correction less accurate and, in bad cases, destabilizes training. Quantization-Aware Training (QAT) narrows this gap by training the model against the same quantization the rollout uses.

## Background: model weight formats

HuggingFace checkpoints come in two flavors:

1. **High precision**: BF16 weights, no `quantization_config` in `config.json`.
2. **Low precision**: `config.json` carries a `quantization_config` describing how each layer is quantized. Models often use different formats for linear layers (attention, dense MLP, shared experts) and MoE (routed experts).

| Model | Architecture | `quant_method` | Linear | MoE (routed experts) | Not quantized |
|---|---|---|---|---|---|
| [Qwen/Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json) | 92 layers, 512 experts, top-10 | none | BF16 | BF16 | - |
| [zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json) | 78 layers, 256 experts, top-8, first 3 dense | none | BF16 | BF16 | - |
| [zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) | same as GLM-5.2 | `fp8` | FP8 E4M3, 128x128 block, FP32 scale (`weight_scale_inv`), dynamic activation | same as linear | router `mlp.gate`, `indexers_proj`, `embed_tokens`, `lm_head`, MTP `eh_proj`, norms (`modules_to_not_convert`) |
| [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) | 93 layers, 896 experts, first layer dense | `compressed-tensors` | BF16 | MXFP4 W4A16: FP4 E2M1, 1x32 group, standard MX E8M0 scale (`weight_packed` + `weight_scale`) | `self_attn`, `shared_experts`, dense `mlp`, `lm_head`, `vision_tower`, `mm_projector` (`ignore` regex) |
| [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) | 40 layers, 384 experts, top-6 | `fp8` | FP8 E4M3, 32x32 block (`wo_a` may be 128x128), UE8M0 scale (`scale_fmt: ue8m0`) | FP4 E2M1, 1x32 group, UE8M0 scale (`expert_dtype: fp4`), same layout as MXFP4 | router `ffn.gate`, indexer `wk`/`weights_proj`, `compressor` |

- GLM-5.3 uses the standard HF FineGrainedFP8 format (same as DeepSeek-V3), which both vLLM and SGLang parse.
- Kimi-K3 uses compressed-tensors: a `Linear`-targeted config group plus an `ignore` list that excludes non-expert layers yields "linear BF16 + MoE MXFP4".
- DeepSeek-V4.1-Flash's `fp8` config has private fields (`scale_fmt`, `expert_dtype`) and needs dedicated engine support.

The trainer always trains in high precision; low-precision checkpoints are dequantized before training. The rollout uses the model's own `quantization_config` if it has one; a BF16 model can run rollout in BF16 or, for higher throughput, in low precision through `rollout.quantization`.

## How it works

- **Trainer**: always trains in high precision (BF16). With QAT enabled, the forward pass uses fake-quantized weights (quantize then dequantize) and gradients flow through a straight-through estimator.
- **Rollout**: the inference engine starts with dummy weights and either the model's native
  `quantization_config` or a `rollout.quantization` override. It allocates parameters as if
  it were loading that low-precision checkpoint (for example FP8 `weight` +
  `weight_scale_inv`).
- **Weight refit export**: the training backend first exports weights under canonical
  HuggingFace names. A trainer-side `WeightQuantizer`, selected from the effective rollout
  `quantization_config`, converts each sync bucket into exactly the checkpoint tensors
  expected by the rollout engine. Standard native FP8 is quantized to the `Fp8Config`
  layout; native and overridden compressed-tensors configs use the same
  compressed-tensors exporter. FP8_BLOCK, MXFP8 and MXFP4 use the same TileLang
  quantize/pack kernels as QAT, while NVFP4 retains its global-scale-aware
  compressed-tensors path. DeepSeek-V4 is already quantized by Megatron-Bridge, so its
  exporter only normalizes the packed byte dtype. The rollout worker therefore loads
  pre-quantized tensors and is not responsible for quantization.

![weight_quant](https://github.com/verl-project/verl-data/blob/main/images/weight_quantizer_refit.png?raw=true)

This exporter/loader boundary is intended to decouple the two sides. The target architecture
is the Cartesian product of training backends `[Megatron, VeOmni, TorchTitan]` and rollout
engines `[vLLM, SGLang]`: each trainer exports canonical named tensors, each
`WeightQuantizer` defines a checkpoint wire format, and each rollout engine only implements
loading/refit for that format. The support matrix below records the combinations currently
validated; it does not imply that the full target matrix is implemented yet.

For an override-based rollout, the HuggingFace checkpoint stays in BF16; no offline
quantization or calibration step is needed. The override format is described using the open
[compressed-tensors](https://github.com/neuralmagic/compressed-tensors) schema, which can
express different schemes for linear and routed MoE layers.

## Support matrix

Trainer-side `rollout.quantization` weight refit supports Megatron, FSDP, and VeOmni, whereas ModelOpt QAT fake-quantized training is currently Megatron-only. The rollout engine can be vLLM or SGLang; TRT-LLM raises an error if `rollout.quantization` is set. The engine columns list the compressed-tensors scheme each engine implements.

verl defaults supported FP8, MXFP8 and MXFP4 Linear/MoE kernels to DeepGEMM.
The training path is moving to the same backend, so this default avoids
backend-dependent activation quantization, scale layouts and fused-MoE
epilogues drifting between training and inference. It also prevents an engine's
`auto` policy from changing kernels across versions or GPU architectures.
Explicit rollout engine kwargs take precedence and can select Linear and MoE
backends independently. The exceptions are vLLM MXFP8 Linear, for which vLLM
0.29 has no DeepGEMM kernel, and NVFP4, for which neither engine provides a
DeepGEMM implementation.

| Precision | Preset | QAT mode | GPU | vLLM Linear | vLLM MoE | SGLang Linear | SGLang MoE | vLLM status in verl | SGLang status in verl |
|---|---|---|---|---|---|---|---|---|---|
| FP8 block (E4M3, 128x128 weight blocks, dynamic 1x128 activations) | `FP8_BLOCK` | `fp8` | Hopper / Blackwell | `W8A8Fp8`<br>`linear_backend=deep_gemm`² | `W8A8Fp8MoE`<br>`moe_backend=deep_gemm` | `W8A8Fp8`<br>`fp8_gemm_runner_backend=deep_gemm` | `W8A8Fp8MoE`<br>`moe_runner_backend=deep_gemm` | ✅ Hopper / Blackwell² | ✅ Hopper |
| MXFP8 | `MXFP8` | `mxfp8` | Blackwell | `W8A8Mxfp8`<br>FlashInfer CuteDSL¹ | `W8A8Mxfp8MoE`<br>`moe_backend=deep_gemm` | native `quant_method=mxfp8`<br>`fp8_gemm_runner_backend=deep_gemm` | native `quant_method=mxfp8`<br>`moe_runner_backend=deep_gemm` | ✅ Blackwell | ✅ Blackwell |
| MXFP4 (MoE only) | `MXFP4` | `mxfp4` / `mxfp4_mxfp8` | Blackwell | ❌ (BF16 dense) | MXFP4×FP8<br>`moe_backend=deep_gemm` | ❌ (BF16 dense) | MXFP4×FP8<br>`moe_runner_backend=deep_gemm` | ✅ Blackwell (MoE only) | ✅ Blackwell (MoE only) |
| MXFP4 weight-only (MoE only, 16-bit activations) | `MXFP4` (`moe_activation=bf16`) / `MXFP4A16` | none (rollout-only) | Hopper / Blackwell | ❌ (BF16 dense) | W4A16 MXFP4<br>`moe_backend=marlin` | ❌ | ❌ | ✅ Hopper / Blackwell (MoE only) | ❌ |
| NVFP4 (MoE only, per-token activations) | `NVFP4` | `nvfp4` | Blackwell | ❌ | W4A4<br>`(moe_backend=flashinfer_trtllm)` | ❌ | ❌ | ✅ Blackwell (MoE only) | ❌ |

MXFP8, MXFP4 (`W4A8`) and NVFP4 need Blackwell (SM100) for the W8A8 / W4A8 / W4A4 paths above. On Hopper (and for weight-only 16-bit expert activations on Blackwell), set `moe: MXFP4` with `moe_activation: bf16` (or shorthand `moe: MXFP4A16`) to serve weight-only MXFP4 routed experts through vLLM's Marlin kernel (`moe_backend=marlin`, 16-bit activations without dynamic input quantization); non-LoRA FSDP and VeOmni rollout export paths stream FP32 master weights directly into the MXFP4 quantizer without an intermediate BF16 round-off when training weights are stored in FP32 (merged-LoRA FSDP converts merged DTensor weights to BF16 before quantization, and VeOmni's on-disk `hf_model` save honors its configured export dtype). The default `MXFP4` (`W4A8`) preset has no Hopper fallback: its MXFP4-weight × FP8-activation experts are served only by vLLM's DeepGEMM FP4 MoE kernel (SM100/SM120), and Marlin and Triton reject the FP8 1x128 activation scheme, so on Hopper the rollout fails at engine start.

¹ verl passes `linear_backend=deep_gemm`, but vLLM 0.29 has no DeepGEMM
MXFP8 Linear kernel and deliberately falls back to its MXFP8 auto-selection.
On Blackwell this selects FlashInfer CuteDSL. The routed MoE path does use
DeepGEMM.

² On Hopper, verl sets `VLLM_USE_DEEP_GEMM_E8M0=0` for FP32 block-scale
configs so DeepGEMM preserves their scale values. On other architectures verl
does not override the option: vLLM's default selects packed E8M0 on Blackwell.

MXFP4 (`W4A8` and `W4A16`) and NVFP4 support is scoped to routed experts. Both engines support BF16 linear + MXFP4 (`W4A8`) MoE, and vLLM additionally supports BF16 linear + MXFP4 (`W4A16`, via `moe_activation: bf16` or `moe: MXFP4A16`) MoE, BF16 linear + NVFP4 MoE, and MXFP8 linear + MXFP4 MoE with QAT mode `mxfp4_mxfp8`. SGLang does not support those mixed or weight-only overrides. FP4 linear QAT, export and refit are out of scope. verl's `MXFP4` checkpoint preset stores MXFP4 expert weights with group size 32 and E8M0 scales, and DeepGEMM dynamically quantizes expert activations to FP8 with group size 128; weight-only `MXFP4` (`moe_activation: bf16` / `MXFP4A16`) uses the same group-32 E8M0 packed weight format (`weight_packed` + `weight_scale`) with `input_activations: null` for vLLM's Marlin W4A16 MoE kernel.

## Configuration

### Rollout quantization

```yaml
actor_rollout_ref:
  rollout:
    quantization:
      linear: FP8_BLOCK   # attention, dense MLP, shared experts
      moe: FP8_BLOCK      # routed experts
      moe_activation: null  # "bf16" with moe=MXFP4 for W4A16 (or moe=MXFP4A16); "nvfp4_per_token" for NVFP4
      ignore: []          # extra layers kept in BF16: exact names or "re:<regex>"
      config_file: null   # path to a compressed-tensors quantization_config JSON
```

- When `linear`, `moe` and `config_file` are all `null` (the default), the rollout runs in the model's native precision.
- `linear` and `moe` can be set independently. Setting one of them to `null` keeps those layers in BF16, e.g. `linear: null, moe: FP8_BLOCK` quantizes only the routed experts.
- `MXFP4`, `MXFP4A16` and `NVFP4` are valid only for `moe`. Use `linear: null` for BF16 dense layers. `MXFP4` defaults to dynamic FP8 expert activations (`W4A8` on DeepGEMM); pass `moe_activation: bf16` (or shorthand `moe: MXFP4A16`) for weight-only `W4A16` experts on vLLM's Marlin kernel. `NVFP4` always quantizes expert activations per token (`moe_activation: nvfp4_per_token`, the default). vLLM also supports `linear: MXFP8, moe: MXFP4`; that mixed override is not supported by SGLang.
- The following layers are always kept in BF16: `lm_head`, embeddings, MoE routers (`mlp.gate`, `shared_expert_gate`), vision towers and MTP layers.
- `ignore` adds more layers on top of these, using HuggingFace layer names. Layers incompatible with the selected scheme are not detected automatically: list them explicitly. For example, MXFP8 on Qwen3.5 requires `["re:.*linear_attn\\.in_proj_[ab]$"]` because these projections are too small for the vLLM kernel.
- For an all-MXFP8 SGLang rollout, regex ignores must have a known SGLang module-name translation. Use an exact SGLang module name for other ignores; unsupported regex patterns are rejected before launch.

From the command line:

```bash
actor_rollout_ref.rollout.quantization.linear=FP8_BLOCK \
actor_rollout_ref.rollout.quantization.moe=FP8_BLOCK
```

For Qwen3.5 MXFP8:

```bash
actor_rollout_ref.rollout.quantization.linear=MXFP8 \
actor_rollout_ref.rollout.quantization.moe=MXFP8 \
'actor_rollout_ref.rollout.quantization.ignore=["re:.*linear_attn\\.in_proj_[ab]$"]'
```

### Custom `quantization_config`

For full control, point `config_file` at a compressed-tensors `quantization_config`. It can be either the `quantization_config` object itself or a HuggingFace `config.json` that contains one. `config_file` cannot be combined with `linear`, `moe` or `ignore`, and it is used as-is (the default ignore list is not added). Every config group must numerically match a supported preset.

Example equivalent to `linear: FP8_BLOCK, moe: FP8_BLOCK` for Qwen3.5:

```json
{
  "quant_method": "compressed-tensors",
  "format": "float-quantized",
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "weights": {"num_bits": 8, "type": "float", "symmetric": true,
                  "strategy": "block", "block_structure": [128, 128], "dynamic": false},
      "input_activations": {"num_bits": 8, "type": "float", "symmetric": true,
                            "strategy": "group", "group_size": 128, "dynamic": true},
      "format": "float-quantized"
    }
  },
  "ignore": [
    "re:.*lm_head$", "re:.*embed_tokens$", "re:.*visual\\..*", "re:^mtp\\..*",
    "re:.*mlp\\.gate$", "re:.*shared_expert_gate$",
    "re:.*linear_attn\\.in_proj_a$", "re:.*linear_attn\\.in_proj_b$"
  ]
}
```

### QAT (Megatron)

QAT is optional. Enable it on the actor and pick the mode that matches the rollout preset:

```yaml
actor_rollout_ref:
  actor:
    megatron:
      qat:
        enable: true
        mode: fp8   # FP8_BLOCK -> fp8, MXFP8 -> mxfp8, MXFP4 -> mxfp4, NVFP4 -> nvfp4
```

QAT requires a quantized rollout: set `rollout.quantization` or use a checkpoint
with a native `quantization_config` that verl supports for export and refit. verl
checks at startup that the QAT mode matches the effective rollout configuration.
Megatron QAT uses [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer) to
install and dispatch fake quantizers. FP8_BLOCK, MXFP8 and MXFP4 dispatch to
verl's TileLang kernels with fused quantize-dequantize and straight-through
gradients; parameter export invokes the same kernels without dequantization,
making their quantized values and scales bit-exact by construction. NVFP4 is
described below. Both FP4 modes apply only to routed experts.
MXFP8 and MXFP4 generate E8M0 scales with DeepSeek's upward power-of-two
rounding recipe. MXFP4 expert activations use the MXFP8 1x32 kernel
rather than FP4. Use `mxfp4_mxfp8` for the vLLM combination where dense linear
layers also use MXFP8.
Its `ignore_patterns` use Megatron module names and `fnmatch` syntax. Keep them aligned with the rollout ignore list; for Qwen3.5 MXFP8, add `*linear_attn.in_proj_a` and `*linear_attn.in_proj_b`.

#### NVFP4 QAT

`mode: nvfp4` with `rollout.quantization.moe: NVFP4` trains W4A4 routed experts against the rollout that
[NVFP4 training](nvfp4.md) uses, with the same requirements and expert tensor
parallel size 1.

- Weights: E2M1 values in groups of 16 with E4M3 scales and one global scale per expert matrix; `gate_proj`
  and `up_proj` share one. Fake quantization and the trainer-side export run the same kernel, so the rollout
  gets the weights training used.
- Activations: each token gets a global scale from its own amax, as in the rollout's MoE kernel. Fake
  quantization matches FlashInfer's per-token quantization bitwise, including
  `FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH`; set it the same way for the trainer and the rollout. The rollout
  quantizes the `down_proj` input inside the fused kernel, so that input matches only approximately.

### Engine notes

- **vLLM**: quantized FP8/MXFP8/MXFP4 rollouts default to
  `linear_backend=deep_gemm` and `moe_backend=deep_gemm` when those options are
  omitted. Set either option under `engine_kwargs.vllm` to override it
  independently. MXFP8 Linear falls back as noted above, while the MXFP4 preset
  has BF16 dense layers.
  Hopper FP8 block configs with FP32 scales explicitly disable DeepGEMM E8M0;
  all other cases retain vLLM's architecture-specific default. On AMD ROCm,
  which has no DeepGEMM, verl sets neither option and vLLM selects its AITER or
  Triton kernels.
- **SGLang**: quantized FP8/MXFP8/MXFP4 rollouts similarly default
  `fp8_gemm_runner_backend` and `moe_runner_backend` to `deep_gemm`. Explicit
  values under `engine_kwargs.sglang` take precedence.
- **vLLM MXFP4**: vLLM's compressed-tensors MXFP4 path otherwise ignores the
  requested expert activation scheme (selecting CUTLASS W4A4 on Blackwell and
  skipping Marlin dimension round-up on Hopper). verl routes `W4A8` MXFP4
  experts through the DeepGEMM FP4 backend (dynamic FP8 group-128 activations)
  and weight-only `W4A16` MXFP4 experts (`moe_activation: bf16` / `MXFP4A16`)
  through Marlin on NVIDIA GPUs.
- **vLLM NVFP4**: verl supports only W4A4 routed experts with per-token activations on FlashInfer TRT-LLM. W4A16, static activation scales, dense NVFP4 and other MoE backends are rejected.

## Example

Qwen3.5-35B-A3B on 8 GPUs with FP8 block rollout and FP8 QAT:

```bash
python3 -m verl.trainer.main_ppo \
    model_engine=megatron \
    actor_rollout_ref.model.path=Qwen/Qwen3.5-35B-A3B \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=8 \
    actor_rollout_ref.actor.megatron.qat.enable=True \
    actor_rollout_ref.actor.megatron.qat.mode=fp8 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.quantization.linear=FP8_BLOCK \
    actor_rollout_ref.rollout.quantization.moe=FP8_BLOCK \
    ...
```

## Measuring the mismatch

`scripts/rollout_logprob_diff.py` runs one rollout, recomputes the log-probs with the Megatron actor, and reports the gap (`kl`, `k3_kl`, absolute log-prob difference, etc.). Use it to check a configuration before a long run:

```bash
python scripts/rollout_logprob_diff.py --model-path ~/models/Qwen3.5-35B-A3B --ep 8 \
    --quant-linear FP8_BLOCK --quant-moe FP8_BLOCK \
    --quant-ignore 're:.*linear_attn\.in_proj_[ab]$' \
    --qat-mode fp8 \
    --qat-ignore '*linear_attn.in_proj_a' --qat-ignore '*linear_attn.in_proj_b' \
    --r3-router-replay
```

Pass `--engine sglang` for SGLang, and any extra Hydra overrides as trailing arguments. Reference `k3_kl` on
Qwen3.5-35B-A3B (EP=8; vLLM and Blackwell SGLang rollout TP=2; Blackwell
SGLang uses the default CUDA Graph configuration):

| GPU | Engine | R3 | Rollout | Backend | k3_kl |
|---|---|---|---|---|---|
| Hopper | vLLM | ✅ | BF16 | - | 0.00031 |
| Hopper | SGLang | ✅ | BF16 | - | 0.00031 |
| Hopper | vLLM | ✅ | FP8_BLOCK | DeepGEMM | 0.00225 |
| Hopper | SGLang | ✅ | FP8_BLOCK | DeepGEMM | 0.00231 |
| Hopper | vLLM | ✅ | FP8_BLOCK + FP8 QAT | DeepGEMM | 0.00187 |
| Hopper | SGLang | ✅ | FP8_BLOCK + FP8 QAT | DeepGEMM | 0.00188 |
| Blackwell | vLLM | ❌ | MXFP8 linear + MoE | FlashInfer CuteDSL / DeepGEMM | 0.00387 |
| Blackwell | vLLM | ❌ | MXFP8 linear + MoE + MXFP8 QAT | FlashInfer CuteDSL / DeepGEMM | 0.00325 |
| Blackwell | SGLang | ❌ | MXFP8 linear + MoE | DeepGEMM (Linear + MoE) | 0.00324 |
| Blackwell | SGLang | ❌ | MXFP8 linear + MoE + MXFP8 QAT | DeepGEMM (Linear + MoE) | 0.00327 |
| Blackwell | vLLM | ❌ | MXFP4 MoE | DeepGEMM (MoE; BF16 Linear) | 0.00790 |
| Blackwell | vLLM | ❌ | MXFP4 MoE + MXFP4 QAT | DeepGEMM (MoE; BF16 Linear) | 0.00140 |
| Blackwell | SGLang | ❌ | MXFP4 MoE | DeepGEMM (MoE; BF16 Linear) | 0.00571 |
| Blackwell | SGLang | ❌ | MXFP4 MoE + MXFP4 QAT | DeepGEMM (MoE; BF16 Linear) | 0.00200 |
| Blackwell | vLLM | ❌ | NVFP4 MoE | FlashInfer TRT-LLM (MoE; BF16 Linear) | 0.00966 |
| Blackwell | vLLM | ❌ | NVFP4 MoE + NVFP4 QAT | FlashInfer TRT-LLM (MoE; BF16 Linear) | 0.00766 |

## Offline evaluation: direct FP32-to-quantized checkpoint export

During RL training, `verl` streams FP32 master weights from the trainer directly into the rollout weight quantizer (`FP32 -> FP8/FP4`), whereas saving a BF16 `hf_model` and quantizing it later introduces `FP32 -> BF16 -> FP8/FP4` double rounding. Training checkpoints already store full FP32 master weights (`model_world_size_*_rank_*.pt` in FSDP/VeOmni; `optimizer/dist_ckpt` in Megatron), so saving a separate FP32 `hf_model` during training is unnecessary.

Use `verl.model_merger` with `--quant-*` (or standalone `python -m verl.workers.qat.offline_export` on an existing FP32 HF checkpoint) to stream FP32 master weights directly through the same TileLang quantizers into a self-contained pre-quantized HuggingFace checkpoint without writing an intermediate FP32 HF directory:

```bash
# One-step FSDP/VeOmni FP32 shards -> pre-quantized vLLM HF checkpoint:
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir checkpoints/exp/global_step_100/actor \
    --target_dir /path/to/eval_fp8_hf \
    --quant-linear FP8_BLOCK \
    --quant-moe FP8_BLOCK \
    --target-engine vllm

# Or directly quantize an existing FP32 HuggingFace checkpoint:
python -m verl.workers.qat.offline_export \
    --model-path /path/to/merged_fp32_hf \
    --target-dir /path/to/eval_fp8_hf \
    --quant-linear FP8_BLOCK \
    --quant-moe FP8_BLOCK \
    --target-engine vllm
```

The exporter injects `quantization_config` into `config.json`, keeps unquantized pass-through layers (`lm_head`, embeddings, norms, MoE routers, and `--quant-ignore` patterns) in `--dtype` (`bfloat16` by default), and writes `verl_serve_config.json` with rollout-aligned launch arguments (such as `--worker-extension-cls verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension`, `--linear-backend deep_gemm`, `--moe-backend deep_gemm`, and `VLLM_USE_DEEP_GEMM_E8M0=0` on Hopper `FP8_BLOCK`):

```bash
VLLM_USE_DEEP_GEMM_E8M0=0 vllm serve /path/to/eval_fp8_hf \
    --dtype bfloat16 \
    --worker-extension-cls verl.workers.rollout.vllm.utils.vllm_utils.vLLMColocateWorkerExtension \
    --linear-backend deep_gemm \
    --moe-backend deep_gemm
```

## Limitations

- SGLang MXFP8 and MXFP4 custom refit requires the default bucketed
  weight sync so all derived kernel layouts can be rebuilt after the final
  bucket. The checkpoint engine's `delta_flush` wire format is not supported.
- Native vLLM `Fp8Config` rollout is supported without a rollout override. Standard
  128x128 block-FP8 models are quantized by the trainer-side exporter; DeepSeek-V4
  keeps the private mixed FP8/FP4 layout already exported by Megatron-Bridge.
- Megatron QAT and the rollout use separate ignore lists and naming conventions. Users must keep them aligned.
