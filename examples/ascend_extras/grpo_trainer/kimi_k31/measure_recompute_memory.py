# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
"""Measure checkpoint boundary storage on the real reduced Kimi text model.

No production forward is edited. This diagnostic runs decoder forward/backward,
without rollout, FSDP/EP, optimizer step, or activation offload. Therefore its
allocator peak is a decoder diagnostic, not a complete GRPO training peak.
"""

import argparse
import gc
import json
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch
from fsdp_turbo.memory.recompute.recompute import recompute_wrapper
from torch.utils._pytree import tree_flatten
from transformers import AutoConfig


def storage_record(t):
    s = t.untyped_storage()
    return (str(t.device), s.data_ptr(), s.nbytes()), {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "bytes": s.nbytes(),
        "logical_bytes": t.numel() * t.element_size(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--tokens", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument(
        "--load-only", action="store_true", help="Strict CPU weight validation without allocating NPU memory"
    )
    p.add_argument("--wait-idle-seconds", type=int, default=0)
    p.add_argument("--share-attention-residuals", action="store_true")
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261127)
    config = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    text = config.text_config
    text.share_attention_residuals = a.share_attention_residuals
    text.use_cache = False
    for key in [
        "kda_implementation",
        "causal_conv1d_implementation",
        "situ_glu_implementation",
        "attn_res_implementation",
    ]:
        setattr(text, key, "ascendc")
    text.dsa_config["implementation"] = "ascendc"
    text.skip_kda_recompute = False
    text.use_grouped_expert_matmul = True
    config._attn_implementation = "flash_attention_2"
    text._attn_implementation = "flash_attention_2"
    print("LOADING_REAL_CHECKPOINT", a.model, flush=True)
    # Native load_state_dict invokes Kimi's existing expert packing and padded
    # A_log validation hooks; the installed HF direct loader bypasses these.
    from safetensors.torch import load_file

    torch.set_num_threads(8)
    from accelerate import init_empty_weights
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_class = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], a.model)
    with init_empty_weights():
        model = model_class(config)
    model = model.to(dtype=torch.bfloat16)
    model.to_empty(device="cpu")
    state = {}
    for shard in sorted(Path(a.model).glob("*.safetensors")):
        state.update(load_file(str(shard), device="cpu"))
    info = model.load_state_dict(state, strict=True)
    del state
    print("REAL_WEIGHTS_STRICT_LOAD_OK", str(info), flush=True)
    if a.load_only:
        (out / "strict-load.json").write_text(
            json.dumps(
                {
                    "strict_load_pass": True,
                    "model": a.model,
                    "share_attention_residuals": a.share_attention_residuals,
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
            )
        )
        return
    logical_device = 0
    if a.wait_idle_seconds:
        visible = [int(i) for i in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
        deadline = time.monotonic() + a.wait_idle_seconds
        while True:
            smi = subprocess.check_output(["npu-smi", "info"], text=True)
            free = {int(i) for i in re.findall(r"No running processes found in NPU\s+(\d+)", smi)}
            candidates = [i for i in visible if i in free]
            if candidates:
                physical = candidates[0]
                logical_device = visible.index(physical)
                print("SELECTED_IDLE_NPU", physical, "logical", logical_device, flush=True)
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("No idle NPU became available; existing jobs were left untouched")
            print("WAITING_FOR_IDLE_NPU", flush=True)
            time.sleep(15)
    device = torch.device(f"npu:{logical_device}")
    torch.npu.set_device(logical_device)
    model = model.to(device).train()
    decoder = model.language_model.model
    originals = [layer.forward for layer in decoder.layers]
    parameter_keys = {storage_record(t)[0] for t in model.parameters() if t.device.type == "npu"}
    rows = []
    for tokens in [128] + a.tokens:
        reference = None
        repeat_error = None
        for mode in ["none", "none_repeat", "recompute"]:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.npu.empty_cache()
            torch.manual_seed(1234 + tokens)
            x = (torch.randn(1, tokens, text.hidden_size, device=device, dtype=torch.bfloat16) * 0.01).requires_grad_()
            cu = torch.tensor([0, tokens], device=device, dtype=torch.int32)
            positions = torch.arange(tokens, device=device).unsqueeze(0)
            boundaries, saved = {}, {}
            counts = Counter()
            boundary_calls = []
            phase = ["forward"]

            def pack(t, phase=phase, saved=saved):
                if t.device.type == "npu" and phase[0] == "forward":
                    key, rec = storage_record(t)
                    if key not in parameter_keys:
                        saved[key] = rec
                return t.detach()

            for idx, layer in enumerate(decoder.layers):
                original = originals[idx]

                def counted(*args, _fn=original, _idx=idx, counts=counts, phase=phase, **kwargs):
                    counts[(_idx, phase[0])] += 1
                    return _fn(*args, **kwargs)

                target = recompute_wrapper(counted) if mode == "recompute" else counted

                def audited(
                    *args,
                    _fn=target,
                    _idx=idx,
                    mode=mode,
                    phase=phase,
                    boundaries=boundaries,
                    boundary_calls=boundary_calls,
                    **kwargs,
                ):  # noqa: E501
                    if mode == "recompute" and phase[0] == "forward":
                        call = []
                        leaves, _ = tree_flatten((args, kwargs))
                        for t in leaves:
                            if isinstance(t, torch.Tensor) and t.device.type == "npu":
                                key, rec = storage_record(t)
                                if key not in parameter_keys and rec["bytes"]:
                                    boundaries[key] = rec
                                    call.append(rec)
                        boundary_calls.append({"layer": _idx, "tensors": call})
                    return _fn(*args, **kwargs)

                layer.forward = audited
            torch.npu.synchronize()
            baseline = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                output = decoder(
                    inputs_embeds=x, position_ids=positions, cu_seqlens=cu, use_cache=False
                ).last_hidden_state
                loss = output.float().square().mean()
                torch.npu.synchronize()
                fwd_s = time.perf_counter() - start
                forward_allocated = torch.npu.memory_allocated()
                phase[0] = "backward"
                loss.backward()
            torch.npu.synchronize()
            elapsed = time.perf_counter() - start
            peak_allocated = torch.npu.max_memory_allocated()
            peak_reserved = torch.npu.max_memory_reserved()
            grad = x.grad.detach().cpu()
            loss_value = float(loss.detach().cpu())
            assert torch.isfinite(grad).all().item(), "nonfinite input gradient"
            assert all(torch.isfinite(q.grad).all().item() for q in decoder.parameters() if q.grad is not None), (
                "nonfinite parameter gradient"
            )
            relative_error = max_error = None
            elementwise_close = None
            if reference is None:
                reference = (loss_value, grad)
            else:
                assert abs(loss_value - reference[0]) <= max(1e-5, abs(reference[0]) * 1e-5)
                difference = grad.float() - reference[1].float()
                relative_error = float(difference.norm() / reference[1].float().norm().clamp_min(1e-20))
                max_error = float(difference.abs().max())
                elementwise_close = bool(torch.allclose(grad, reference[1], rtol=0.03, atol=1e-6))
                if mode == "none_repeat":
                    repeat_error = relative_error
                # Quantify BF16 variation against an independent uncheckpointed
                # repeat. Preserve the stricter elementwise result in the report.
                assert relative_error <= max(0.01, 3 * (repeat_error or 0)), relative_error
            layers = len(decoder.layers)
            history_versions = (layers - 2) // text.attn_res_block_size + 1 if layers > 1 else 0
            residual_copies = 0 if a.share_attention_residuals else history_versions * (history_versions + 1) // 2
            hidden_bytes = (layers + residual_copies) * tokens * text.hidden_size * 2
            measured_hidden = sum(v["bytes"] for v in boundaries.values() if v["dtype"] == "torch.bfloat16")
            if mode == "recompute":
                assert measured_hidden == hidden_bytes, (measured_hidden, hidden_bytes, boundary_calls)
                assert all(counts[(i, "backward")] > 0 for i in range(len(decoder.layers)))
            row = {
                "tokens": tokens,
                "mode": mode,
                "warmup": tokens == 128,
                "share_attention_residuals": a.share_attention_residuals,
                "checkpoint_boundary_storage_bytes": sum(v["bytes"] for v in boundaries.values()),
                "checkpoint_boundary_bf16_bytes": measured_hidden,
                "predicted_boundary_bf16_bytes": hidden_bytes if mode == "recompute" else None,
                "outer_saved_nonparameter_storage_bytes": sum(v["bytes"] for v in saved.values()),
                "saved_and_boundary_union_bytes": sum(v["bytes"] for v in {**saved, **boundaries}.values()),
                "outer_saved_storages": list(saved.values()) if mode == "recompute" else [],
                "baseline_allocated_bytes": baseline,
                "after_forward_allocated_bytes": forward_allocated,
                "forward_retained_increment_bytes": forward_allocated - baseline,
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
                "forward_seconds": fwd_s,
                "forward_backward_seconds": elapsed,
                "loss": loss_value,
                "input_grad_norm": float(grad.float().norm()),
                "input_grad_relative_l2_error": relative_error,
                "input_grad_max_abs_error": max_error,
                "input_grad_elementwise_close": elementwise_close,
                "baseline_repeat_relative_l2_error": repeat_error,
                "gradient_comparison_pass": relative_error is not None,
                "boundary_calls": boundary_calls,
                "unique_boundary_storages": list(boundaries.values()),
                "layer_calls": {str(k): v for k, v in counts.items()},
            }
            rows.append(row)
            (out / "measurements.json").write_text(json.dumps(rows, indent=2))
            print(
                "ACTIVATION_MEMORY_RESULT",
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ["boundary_calls", "unique_boundary_storages", "outer_saved_storages"]
                    }
                ),
                flush=True,
            )
            del output, loss, x, cu, positions, grad
    for layer, fn in zip(decoder.layers, originals, strict=False):
        layer.forward = fn
    (out / "PASS").write_text(
        "Real decoder forward/backward, boundary storage formula and relative-L2 gradient checks passed; inspect strict elementwise flags separately.\n"  # noqa: E501
    )
    print("ACTIVATION_MEMORY_PROBE_PASS", str(out), flush=True)


if __name__ == "__main__":
    main()
