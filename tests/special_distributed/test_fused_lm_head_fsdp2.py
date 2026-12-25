# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run with: torchrun --standalone --nproc-per-node=2 -m pytest -sv this_file.

Verify Qwen3.5 fused LM head accuracy (triton / liger / tilelang) and FSDP2
lifecycle (independent head sharding, gradient accumulation, CPU offload,
tied embeddings, and top-k labels) against the eager logits baseline for both
HF and VeOmni backends.
"""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from verl.plugin.platform import get_platform
from verl.workers.config.model import resolve_fused_kernel_backend
from verl.workers.engine.fsdp.models.fused_kernel import patch_forward_with_backends
from verl.workers.engine.fsdp.utils.activation_offload import enable_activation_offloading
from verl.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2
from verl.workers.engine.veomni.utils.fused_kernel import patch_veomni_forward_with_backends


@pytest.fixture(scope="module", autouse=True)
def distributed():
    platform = get_platform()
    if not platform.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("requires torchrun with at least two accelerator devices")
    platform.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(platform.communication_backend_name(), timeout=timedelta(seconds=60))
    yield
    try:
        from veomni.distributed.parallel_state import clear_parallel_state

        clear_parallel_state()
    except ImportError:
        pass
    dist.destroy_process_group()


def _skip_if_backend_unavailable(backend: str) -> None:
    if backend == "liger":
        pytest.importorskip("liger_kernel")
    elif backend == "tilelang":
        pytest.importorskip("tilelang")
        if resolve_fused_kernel_backend("auto") != "tilelang":
            pytest.skip("tilelang linear_cross_entropy backend is only supported on NVIDIA CUDA and Ascend 950")


def _build_qwen3_5_config(*, tied: bool) -> Qwen3_5Config:
    text_config = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        layer_types=["full_attention"],
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            mrope_section=[4, 6, 6],
            partial_rotary_factor=1.0,
        ),
        tie_word_embeddings=tied,
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision_config = dict(
        depth=1,
        embed_dim=32,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=128,
        num_heads=4,
        deepstack_visual_indexes=[],
        patch_size=16,
        image_size=64,
        num_position_embeddings=16,
    )
    config = Qwen3_5Config(
        text_config=text_config,
        vision_config=vision_config,
        tie_word_embeddings=tied,
        image_token_id=200,
    )
    config._attn_implementation = "eager"
    return config


def _freeze_visual(module: torch.nn.Module) -> None:
    for name, param in module.named_parameters():
        if "visual" in name:
            param.requires_grad_(False)


def _make_batch(config: Qwen3_5Config, microbatch: int, *, engine: str = "hf"):
    device_name = get_platform().device_name
    inputs = (torch.arange(64, device=device_name).view(2, 32) + 17 * dist.get_rank() + microbatch) % 256
    inputs[:, 0] = config.image_token_id
    labels = torch.roll(inputs, -1, -1)
    position_ids = torch.arange(32, device=device_name).view(1, 1, 32).expand(4, 2, 32)
    forward_kwargs = dict(
        input_ids=inputs,
        position_ids=position_ids,
        pixel_values=torch.zeros(8, 3 * 2 * 16 * 16, device=device_name),
        image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]], device=device_name),
        return_dict=True,
    )
    if engine == "veomni":
        forward_kwargs["cu_seq_lens_q"] = torch.tensor([0, 32, 64], dtype=torch.int32, device=device_name)
    return forward_kwargs, labels


def _build_hf_pair(config: Qwen3_5Config, *, backend: str, tied: bool, offload: bool):
    device_name = get_platform().device_name
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(config).to(device_name)
    reference = Qwen3_5ForConditionalGeneration(config).to(device_name)
    reference.load_state_dict(model.state_dict())
    _freeze_visual(model)
    _freeze_visual(reference)

    patch_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend=backend)

    mesh = init_device_mesh(device_name, (dist.get_world_size(),))
    fsdp_kwargs = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        reshard_after_forward=True,
    )
    if offload:
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy()

    apply_fsdp2(model, fsdp_kwargs, {})
    apply_fsdp2(reference, fsdp_kwargs, {})
    assert isinstance(model.lm_head, FSDPModule) is (not tied)
    assert isinstance(model.get_input_embeddings(), FSDPModule) is (not tied)
    return model, reference


def _build_veomni_pair(
    config: Qwen3_5Config, *, backend: str, tied: bool, offload: bool, use_fused_kernels: bool = True
):
    pytest.importorskip("veomni")
    from veomni.arguments import AcceleratorConfig, FSDPConfig, MixedPrecisionConfig, OpsImplementationConfig
    from veomni.distributed import parallel_state
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models.auto import build_foundation_model

    from verl.workers.engine.veomni.transformer_impl import _get_veomni_fsdp_basic_modules

    device_name = get_platform().device_name
    accelerator = AcceleratorConfig(
        dp_replicate_size=1,
        dp_shard_size=dist.get_world_size(),
        init_device="meta",
        fsdp_config=FSDPConfig(fsdp_mode="fsdp2"),
    )
    parallel_state.init_parallel_state_from_config(accelerator, name=None)

    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    ops_impl = OpsImplementationConfig(cross_entropy_loss_implementation="eager")
    torch.manual_seed(0)
    model = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="eager",
        ops_implementation=ops_impl,
        init_device=device_name,
    )
    reference = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="eager",
        ops_implementation=ops_impl,
        init_device=device_name,
    )
    reference.load_state_dict(model.state_dict())
    _freeze_visual(model)
    _freeze_visual(reference)

    patch_veomni_forward_with_backends(
        model=model,
        use_fused_kernels=use_fused_kernels,
        fused_kernels_backend=backend,
    )

    model = build_parallelize_model(
        model,
        init_device="meta",
        weights_path=None,
        enable_reshard_after_forward=True,
        mixed_precision=MixedPrecisionConfig(enable=True),
        enable_gradient_checkpointing=False,
        enable_fsdp_offload=offload,
        basic_modules=_get_veomni_fsdp_basic_modules(model, None),
    )
    reference = build_parallelize_model(
        reference,
        init_device="meta",
        weights_path=None,
        enable_reshard_after_forward=True,
        mixed_precision=MixedPrecisionConfig(enable=True),
        enable_gradient_checkpointing=False,
        enable_fsdp_offload=offload,
        basic_modules=_get_veomni_fsdp_basic_modules(reference, None),
    )
    with torch.no_grad():
        for param, ref_param in zip(model.parameters(), reference.parameters(), strict=True):
            ref_param.to_local().copy_(param.to_local())

    assert isinstance(model.lm_head, FSDPModule) is (use_fused_kernels and not tied)
    assert isinstance(model.get_input_embeddings(), FSDPModule) is (not tied)
    return model, reference


def _run_qwen3_5_vs_eager(
    *,
    engine: str,
    backend: str,
    tied: bool = False,
    offload: bool = False,
    use_topk: bool = False,
) -> None:
    _skip_if_backend_unavailable(backend)
    config = _build_qwen3_5_config(tied=tied)
    if engine == "hf":
        model, reference = _build_hf_pair(config, backend=backend, tied=tied, offload=offload)
    else:
        model, reference = _build_veomni_pair(config, backend=backend, tied=tied, offload=offload)

    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
    optim.zero_grad(set_to_none=True)
    ref_optim.zero_grad(set_to_none=True)

    temperature = 0.7
    for microbatch in range(2):
        sync = microbatch == 1
        model.set_requires_gradient_sync(sync)
        reference.set_requires_gradient_sync(sync)
        forward_kwargs, labels = _make_batch(config, microbatch=microbatch, engine=engine)
        topk_labels = (
            (
                (labels.unsqueeze(-1) + torch.tensor([3, 7, 11], device=labels.device)) % config.text_config.vocab_size
            ).to(torch.int64)
            if use_topk
            else None
        )

        fused_kwargs = dict(shift_labels=labels, temperature=temperature)
        if use_topk:
            fused_kwargs["topk_labels"] = topk_labels
        if engine == "veomni":
            fused_kwargs["labels"] = forward_kwargs["input_ids"]
            fused_kwargs["return_log_probs"] = True

        output = model(**forward_kwargs, **fused_kwargs)
        logits = (reference(**forward_kwargs).logits / temperature).float()
        log_probs_full = logits.log_softmax(-1)
        ref_log_probs = log_probs_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        ref_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

        torch.testing.assert_close(output.log_probs, ref_log_probs, atol=2e-2, rtol=2e-3)
        torch.testing.assert_close(output.entropy.float(), ref_entropy.float(), atol=2e-2, rtol=2e-3)

        loss = -output.log_probs.mean() + 0.01 * output.entropy.mean()
        ref_loss = -ref_log_probs.mean() + 0.01 * ref_entropy.mean()
        if use_topk:
            ref_topk_log_probs = log_probs_full.gather(-1, topk_labels)
            torch.testing.assert_close(output.topk_log_probs, ref_topk_log_probs, atol=2e-2, rtol=2e-3)
            loss = loss - 0.2 * output.topk_log_probs.mean()
            ref_loss = ref_loss - 0.2 * ref_topk_log_probs.mean()

        (loss / 2).backward()
        (ref_loss / 2).backward()

    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if not param.requires_grad:
            assert param.grad is None and ref_param.grad is None, name
            continue
        assert param.grad is not None, name
        grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
        torch.testing.assert_close(grad, ref_grad, atol=1e-3, rtol=3e-2, msg=name)
        relative_error = (grad - ref_grad).norm() / ref_grad.norm().clamp_min(1e-8)
        assert relative_error < 0.03, (name, relative_error)

    optim.step()
    ref_optim.step()
    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(param.to_local(), ref_param.to_local(), atol=1e-4, rtol=3e-2, msg=name)


@pytest.mark.parametrize("engine", ["hf", "veomni"])
@pytest.mark.parametrize("backend", ["triton", "liger", "tilelang"])
def test_qwen3_5_fused_lm_head_vs_eager(engine, backend):
    _run_qwen3_5_vs_eager(engine=engine, backend=backend)


@pytest.mark.parametrize("engine", ["hf", "veomni"])
def test_qwen3_5_liger_topk_vs_eager(engine, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("Liger per-token selected IDs require NVIDIA CUDA")
    if torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3)):
        pytest.skip("Liger per-token selected IDs require supported Hopper/Blackwell GPUs")
    monkeypatch.delenv("LIGER_KERNEL_IMPL", raising=False)
    monkeypatch.delenv("LIGER_ENABLE_CUTILE_SCALED_CE", raising=False)
    pytest.importorskip("cuda.tile")
    _run_qwen3_5_vs_eager(engine=engine, backend="liger", use_topk=True)


@pytest.mark.parametrize("engine", ["hf", "veomni"])
@pytest.mark.parametrize("variant", ["offload", "tied", "topk"])
def test_qwen3_5_fused_lm_head_lifecycle_variants(engine, variant):
    _run_qwen3_5_vs_eager(
        engine=engine,
        backend=resolve_fused_kernel_backend("auto"),
        tied=(variant == "tied"),
        offload=(variant == "offload"),
        use_topk=(variant == "topk"),
    )


@pytest.mark.parametrize("variant", ["fused", "ordinary", "tied"])
def test_qwen2_activation_offload_fused_head(variant):
    """The alternate fused head must complete the offload schedule before decoder backward."""
    device_name = get_platform().device_name
    fused, tied = variant != "ordinary", variant == "tied"
    config = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(17)
    model = Qwen2ForCausalLM(config).to(device_name)
    reference = Qwen2ForCausalLM(config).to(device_name)
    reference.load_state_dict(model.state_dict())
    for module in (model, reference):
        if fused:
            patch_forward_with_backends(module, use_fused_kernels=True, fused_kernels_backend="triton")
        module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        apply_fsdp2(
            module,
            dict(
                mesh=init_device_mesh(device_name, (dist.get_world_size(),)),
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                reshard_after_forward=True,
            ),
            {},
        )
    assert isinstance(model.lm_head, FSDPModule) is (not tied)
    enable_activation_offloading(model, strategy="fsdp2", enable_ckpt=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)

    for update in range(2):
        optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)
        for microbatch in range(2):
            inputs = (
                torch.arange(32, device=device_name).view(2, 16) + 19 * dist.get_rank() + 7 * update + microbatch
            ) % config.vocab_size
            labels = torch.roll(inputs, -1, -1)
            for module in (model, reference):
                module.set_requires_gradient_sync(microbatch == 1)
            outputs, losses = [], []
            for module in (model, reference):
                if fused:
                    output = module(input_ids=inputs, shift_labels=labels, temperature=0.7)
                    log_probs, entropy = output.log_probs, output.entropy
                else:
                    log_probs_full = (module(input_ids=inputs).logits.float() / 0.7).log_softmax(-1)
                    log_probs = log_probs_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                    entropy = -(log_probs_full.exp() * log_probs_full).sum(-1)
                outputs.append((log_probs.detach(), entropy.detach()))
                loss = -log_probs.mean() - 0.01 * entropy.mean()
                losses.append(loss.detach())
                (loss / 2).backward()
            torch.testing.assert_close(outputs[0], outputs[1], atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(losses[0], losses[1], atol=2e-5, rtol=1e-4)

        max_gradient_error = 0.0
        for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
            assert param.grad is not None and ref_param.grad is not None, name
            max_gradient_error = max(
                max_gradient_error, (param.grad.to_local() - ref_param.grad.to_local()).abs().max().item()
            )
            torch.testing.assert_close(param.grad.to_local(), ref_param.grad.to_local(), atol=1e-5, rtol=1e-3, msg=name)
        print(
            f"activation offload {variant}: rank={dist.get_rank()}, update={update}, "
            f"max_gradient_error={max_gradient_error}"
        )
        optimizer.step()
        ref_optimizer.step()
        for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
            torch.testing.assert_close(param.to_local(), ref_param.to_local(), atol=1e-6, rtol=1e-4, msg=name)

        # Evaluation between updates must not advance the training schedule.
        if update == 0:
            for module in (model, reference):
                module.eval()
            with torch.no_grad():
                output = model(input_ids=inputs)
                ref_output = reference(input_ids=inputs)
            torch.testing.assert_close(
                output.log_probs if fused else output.logits,
                ref_output.log_probs if fused else ref_output.logits,
                atol=2e-5,
                rtol=1e-4,
            )
            for module in (model, reference):
                module.train()


@pytest.mark.parametrize("pass_labels", [False, True], ids=["logits", "native-loss"])
def test_qwen3_5_veomni_unfused_sft_matches_eager(pass_labels):
    config = _build_qwen3_5_config(tied=False)
    model, reference = _build_veomni_pair(
        config, backend="tilelang", tied=False, offload=False, use_fused_kernels=False
    )
    forward_kwargs, labels = _make_batch(config, microbatch=0, engine="veomni")

    assert not getattr(model, "_verl_veomni_fused_linear_patched", False)
    ref_logits = reference(**forward_kwargs).logits.float()
    if pass_labels:
        loss = model(**forward_kwargs, labels=forward_kwargs["input_ids"], shift_labels=labels).loss
    else:
        logits = model(**forward_kwargs).logits.float()
        torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    assert not hasattr(model.lm_head, "_verl_fused_forward")

    ref_loss = torch.nn.functional.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), labels.reshape(-1))
    torch.testing.assert_close(loss, ref_loss)
    loss.backward()
    ref_loss.backward()
    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if not param.requires_grad:
            continue
        torch.testing.assert_close(param.grad.to_local(), ref_param.grad.to_local(), atol=1e-5, rtol=1e-5, msg=name)


@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_fsdp2_fused_lm_head_bias_scale_and_softcap_vs_eager(backend):
    _skip_if_backend_unavailable(backend)
    device_name = get_platform().device_name
    vocab_size, hidden_size = 256, 128

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x):
            return self.proj(x)

    class _Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            self.layers = torch.nn.ModuleList([_Block()])

        def forward(self, input_ids=None, **_kwargs):
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return (h,)

    class _BiasSoftcapLM(torch.nn.Module):
        _no_split_modules = ["_Block"]

        def __init__(self):
            super().__init__()
            text_cfg = type(
                "Cfg",
                (),
                {
                    "model_type": "muse_glimmer",
                    "tie_word_embeddings": False,
                    "output_multiplier": 0.25,
                    "final_logit_softcapping": 15.0,
                },
            )()
            text_cfg.get_text_config = lambda: text_cfg
            self.config = text_cfg
            self.model = _Backbone()
            self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=True)

        def forward(self, input_ids=None, **_kwargs):
            h = self.model(input_ids=input_ids)[0]
            logits = self.lm_head(h) * 0.25
            logits = torch.tanh(logits / 15.0) * 15.0
            return type("Out", (), {"logits": logits})()

    torch.manual_seed(0)
    model = _BiasSoftcapLM().to(device_name)
    reference = _BiasSoftcapLM().to(device_name)
    reference.load_state_dict(model.state_dict())

    patch_forward_with_backends(model, use_fused_kernels=True, fused_kernels_backend=backend)

    mesh = init_device_mesh(device_name, (dist.get_world_size(),))
    fsdp_kwargs = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        reshard_after_forward=True,
    )
    apply_fsdp2(model, fsdp_kwargs, {})
    apply_fsdp2(reference, fsdp_kwargs, {})
    assert isinstance(model.lm_head, FSDPModule)

    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
    optim.zero_grad(set_to_none=True)
    ref_optim.zero_grad(set_to_none=True)

    temperature = 0.7
    for microbatch in range(2):
        sync = microbatch == 1
        model.set_requires_gradient_sync(sync)
        reference.set_requires_gradient_sync(sync)
        input_ids = (torch.arange(64, device=device_name).view(2, 32) + 17 * dist.get_rank() + microbatch) % vocab_size
        labels = torch.roll(input_ids, -1, -1)
        topk_labels = ((labels.unsqueeze(-1) + torch.tensor([3, 7, 11], device=device_name)) % vocab_size).to(
            torch.int64
        )

        out = model(input_ids=input_ids, shift_labels=labels, topk_labels=topk_labels, temperature=temperature)
        ref_logits = reference(input_ids=input_ids).logits.float() / temperature
        ref_log_probs_full = ref_logits.log_softmax(-1)
        ref_log_probs = ref_log_probs_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        ref_topk_log_probs = ref_log_probs_full.gather(-1, topk_labels)
        ref_entropy = ref_logits.logsumexp(-1) - (ref_logits.softmax(-1) * ref_logits).sum(-1)

        torch.testing.assert_close(out.log_probs.float(), ref_log_probs, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out.topk_log_probs.float(), ref_topk_log_probs, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out.entropy.float(), ref_entropy, atol=2e-2, rtol=2e-2)

        loss = -out.log_probs.mean() - 0.2 * out.topk_log_probs.mean() + 0.01 * out.entropy.mean()
        ref_loss = -ref_log_probs.mean() - 0.2 * ref_topk_log_probs.mean() + 0.01 * ref_entropy.mean()
        (loss / 2).backward()
        (ref_loss / 2).backward()

    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert param.grad is not None, name
        grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
        torch.testing.assert_close(grad, ref_grad, atol=1e-3, rtol=3e-2, msg=name)

    optim.step()
    ref_optim.step()
    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(param.to_local(), ref_param.to_local(), atol=1e-4, rtol=3e-2, msg=name)
