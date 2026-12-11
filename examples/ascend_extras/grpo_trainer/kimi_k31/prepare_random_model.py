# Copyright 2026 Individual Contributor
# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a reproducible, sharded K3.1 random checkpoint without touching source weights."""

import argparse
import json
import shutil
from pathlib import Path


def refresh_model_code(target: Path, turbo: Path, verl: Path):
    """Refresh RL loader files; DSA and base model code stay in FSDPTurbo."""
    native_dsa = turbo / "fsdp_turbo/models/kimi/kimi_k31/dsa.py"
    if not native_dsa.is_file():
        raise FileNotFoundError(
            f"Native FSDPTurbo Kimi DSA is required: {native_dsa}; "
            "use feat/kimi-k31/1029 (d2293e7) or a compatible revision"
        )
    adapters = verl / "verl/workers/engine/fsdp/models"
    shutil.copy2(adapters / "configuration_kimi_k31.py", target / "configuration_kimi_k3.py")
    for name in ("modeling_kimi_k31.py", "kimi_k31_r3.py"):
        shutil.copy2(adapters / name, target / name)
    # Retire the previous generated duplicate; no weights or tokenizer files change.
    (target / "kimi_k31_dsa.py").unlink(missing_ok=True)


def prepare_view(source: Path, target: Path, turbo: Path, verl: Path, layers: int, experts: int):
    if target.resolve() == source.resolve() or source.resolve() in target.resolve().parents:
        raise ValueError("Model view must be separate from the source checkpoint")
    target.mkdir(parents=True, exist_ok=True)
    if (target / "model.safetensors.index.json").exists():
        raise FileExistsError(f"Refusing to overwrite an existing checkpoint: {target}")
    for item in source.iterdir():
        if item.is_file() and item.suffix in {".json", ".py", ".jinja", ".txt", ".model", ".tiktoken"}:
            if item.name.endswith("safetensors.index.json"):
                continue
            shutil.copy2(item, target / item.name)
    refresh_model_code(target, turbo, verl)
    config = json.loads((source / "config.json").read_text())
    config.update(model_type="kimi_k31", architectures=["KimiK31ForConditionalGeneration"])
    config.pop("quantization_config", None)
    config["auto_map"] = {
        "AutoConfig": "configuration_kimi_k3.KimiK3Config",
        "AutoModel": "modeling_kimi_k31.KimiK31ForConditionalGeneration",
        "AutoModelForCausalLM": "modeling_kimi_k31.KimiK31ForConditionalGeneration",
    }
    text = config["text_config"]
    text.update(num_hidden_layers=layers, num_experts=experts, num_nextn_predict_layers=0)
    text.pop("quantization_config", None)
    text["num_experts_per_token"] = min(text["num_experts_per_token"], experts)
    for name in ("kda_layers", "full_attn_layers"):
        text["linear_attn_config"][name] = [i for i in text["linear_attn_config"][name] if i <= layers]
    text["dsa_config"]["dsa_layers"] = [i for i in text["dsa_config"]["dsa_layers"] if i <= layers]
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return config


def write_random_weights(target: Path, seed: int, max_shard_bytes: int):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(target, trust_remote_code=True)
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    with torch.device("meta"):
        model = AutoModel.from_config(config, trust_remote_code=True)
    torch.manual_seed(seed)
    shard, shard_bytes, weight_map, total_bytes, shard_number = {}, 0, {}, 0, 0

    def flush():
        nonlocal shard, shard_bytes, shard_number
        if not shard:
            return
        shard_number += 1
        name = f"model-random-{shard_number:05d}.safetensors"
        save_file(shard, target / name, metadata={"format": "pt"})
        weight_map.update((key, name) for key in shard)
        print(f"wrote {name}: {shard_bytes / 2**30:.2f} GiB", flush=True)
        shard, shard_bytes = {}, 0

    def add(name, shape, dtype):
        nonlocal shard_bytes, total_bytes
        # Retain FP32 scalar/gate-state parameters; matrix weights are BF16.
        dtype = torch.float32 if name.endswith((".A_log", ".dt_bias")) else torch.bfloat16
        size = torch.empty((), dtype=dtype).element_size() * __import__("math").prod(shape)
        if shard_bytes + size > max_shard_bytes:
            flush()
        tensor = torch.empty(shape, dtype=dtype, device="cpu")
        if name.endswith(".A_log"):
            tensor.uniform_(1, 16).log_()
        elif name.endswith(".dt_bias"):
            tensor.fill_(-6.0)
        elif name.endswith(".bias") or "e_score_correction_bias" in name or "res_proj.weight" in name:
            tensor.zero_()
        elif "norm" in name.lower() and name.endswith(".weight") and len(shape) == 1:
            tensor.fill_(1)
        else:
            tensor.normal_(0, config.text_config.initializer_range)
        shard[name] = tensor
        shard_bytes += size
        total_bytes += size

    for name, parameter in model.named_parameters():
        shape = tuple(parameter.shape)
        if name.endswith(".experts.gate_up_proj"):
            prefix = name.rsplit(".", 1)[0]
            count, inputs, outputs = shape
            for expert in range(count):
                for projection in ("w1", "w3"):
                    add(f"{prefix}.{expert}.{projection}.weight", (outputs // 2, inputs), parameter.dtype)
        elif name.endswith(".experts.down_proj"):
            prefix = name.rsplit(".", 1)[0]
            count, inputs, outputs = shape
            for expert in range(count):
                add(f"{prefix}.{expert}.w2.weight", (outputs, inputs), parameter.dtype)
        else:
            add(name, shape, parameter.dtype)
    flush()
    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (target / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    receipt = {
        "seed": seed,
        "layers": config.text_config.num_hidden_layers,
        "experts": config.text_config.num_experts,
        "total_bytes": total_bytes,
        "shards": shard_number,
        "dsa_layers": config.text_config.dsa_config["dsa_layers"],
        "random_weights": True,
    }
    (target / "random_init.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/mnt/share/weight/Kimi-K3.1-bf16"))
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--turbo", type=Path, required=True)
    parser.add_argument("--verl", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--experts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-shard-gib", type=float, default=1)
    parser.add_argument("--config-only", action="store_true")
    parser.add_argument("--refresh-code", action="store_true")
    args = parser.parse_args()
    if args.refresh_code:
        config = json.loads((args.target / "config.json").read_text())
        if config["model_type"] != "kimi_k31":
            raise ValueError("Code refresh requires a Kimi K3.1 model view")
        refresh_model_code(args.target, args.turbo, args.verl)
    else:
        prepare_view(args.source, args.target, args.turbo, args.verl, args.layers, args.experts)
        if not args.config_only:
            write_random_weights(args.target, args.seed, int(args.max_shard_gib * 2**30))
