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

"""Run with torchrun --standalone --nproc-per-node=2 -m pytest -sv this_file.

Exercise the real model, fused kernels and independently sharded FSDP2 head.
References use the original HF logits forward and the same fused kernel with
the head owned by the root FSDP unit, both under the same mixed precision policy.
Unfused updates start at the same weights; the same-kernel reference follows
an independent two-step training trajectory.
No pretrained weights or dataset downloads are needed.
"""

import os
from datetime import timedelta
from types import MethodType

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
from transformers import (
    Glm4vConfig,
    Glm4vForConditionalGeneration,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

from verl.models.transformers.monkey_patch import patch_forward_with_backends, patch_veomni_forward_with_backends
from verl.utils.fsdp_utils import apply_fsdp2


@pytest.fixture(scope="module", autouse=True)
def distributed():
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("requires torchrun with at least two CUDA devices")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    yield
    try:
        from veomni.distributed.parallel_state import clear_parallel_state

        clear_parallel_state()
    except ImportError:
        pass
    dist.destroy_process_group()


MODEL_CLASSES = {
    "qwen3": (Qwen3Config, Qwen3ForCausalLM),
    "llama": (LlamaConfig, LlamaForCausalLM),
    "qwen2_vl": (Qwen2VLConfig, Qwen2VLForConditionalGeneration),
    "qwen3_vl": (Qwen3VLConfig, Qwen3VLForConditionalGeneration),
    "qwen3_5": (Qwen3_5Config, Qwen3_5ForConditionalGeneration),
    "glm4v": (Glm4vConfig, Glm4vForConditionalGeneration),
}


def _skip_if_backend_unavailable(backend: str) -> None:
    if backend == "liger":
        pytest.importorskip("liger_kernel")
    elif backend == "tilelang":
        pytest.importorskip("tilelang")


def _build_config(model_type: str, tied: bool):
    config_cls, model_cls = MODEL_CLASSES[model_type]
    text_config = dict(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        tie_word_embeddings=tied,
        use_cache=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    multimodal = model_type not in ("qwen3", "llama")
    if multimodal:
        text_config.update(
            layer_types=["full_attention"],
            rope_parameters=dict(
                rope_type="default", rope_theta=10000.0, mrope_section=[4, 6, 6], partial_rotary_factor=1.0
            ),
        )
        vision_config = dict(
            depth=1,
            embed_dim=32,
            hidden_size=128 if model_type == "qwen2_vl" else 32,
            intermediate_size=64,
            out_hidden_size=128,
            num_heads=4,
            deepstack_visual_indexes=[],
            patch_size=2,
            image_size=8,
            num_position_embeddings=16,
        )
        config = config_cls(
            text_config=text_config, vision_config=vision_config, tie_word_embeddings=tied, image_token_id=200
        )
    else:
        config = config_cls(**text_config)
    config._attn_implementation = "eager"
    return config, model_cls, multimodal


def _shard_model(candidate, model_type: str, tied: bool, kwargs: dict) -> None:
    if model_type == "glm4v":
        # Glm4vVisionEmbeddings accesses its nn.Embedding weight directly via grid_sample,
        # so keep vision in the root unit and shard lm_head independently.
        if not tied:
            fully_shard(candidate.lm_head, **kwargs)
        fully_shard(candidate, **kwargs)
    else:
        apply_fsdp2(candidate, kwargs, {})


def _make_batch(config, multimodal: bool, microbatch: int, step: int):
    inputs = (torch.arange(64, device="cuda").view(2, 32) + 17 * dist.get_rank() + microbatch + step) % 256
    if multimodal:
        inputs[:, 0] = config.image_token_id
    labels = torch.roll(inputs, -1, -1)
    position_ids = torch.arange(32, device="cuda").expand(2, -1)
    if multimodal:
        position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
    forward_kwargs = dict(input_ids=inputs, position_ids=position_ids, return_dict=True)
    if multimodal:
        # One merged image token per sample. Calling the vision tower
        # also avoids unused FSDP groups during gradient accumulation.
        forward_kwargs.update(
            pixel_values=torch.zeros(8, 24, device="cuda"),
            image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]], device="cuda"),
        )
    return forward_kwargs, labels


def _run_fused_head_case(
    model_type: str,
    backend: str,
    offload: bool,
    tied: bool,
    reference_kind: str,
    monkeypatch,
) -> None:
    _skip_if_backend_unavailable(backend)
    config, model_cls, multimodal = _build_config(model_type, tied)
    torch.manual_seed(0)
    model = model_cls(config).cuda()
    reference = model_cls(config).cuda()
    reference.load_state_dict(model.state_dict())
    # Match actor setups that freeze the vision tower but train the language model.
    for candidate in (model, reference):
        for name, param in candidate.named_parameters():
            if "visual" in name:
                param.requires_grad_(False)
    original_forward = model_cls.forward
    # The backend patch changes the HF class. Keep the reference's original
    # entry point and restore the class between parameterized cases.
    monkeypatch.setattr(model_cls, "forward", original_forward)
    patch_forward_with_backends(model, True, backend)
    if reference_kind == "logits":
        reference.forward = MethodType(original_forward, reference)
    else:
        reference._verl_fused_kernels_backend = backend
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    kwargs = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        reshard_after_forward=True,
    )
    if offload:
        kwargs["offload_policy"] = CPUOffloadPolicy()

    _shard_model(model, model_type, tied, kwargs)
    if reference_kind == "logits":
        _shard_model(reference, model_type, tied, kwargs)
    else:
        # Identical fused arithmetic, with the head owned by the root FSDP
        # unit. This isolates head lifecycle from kernel rounding differences.
        fully_shard(reference, **kwargs)
    assert isinstance(model.lm_head, FSDPModule) is (not tied)
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)
    for step in range(2):
        if step and reference_kind == "logits":
            # Compare gradients at the same weights, without compounding the
            # previous update's BF16 rounding between fused and HF logits.
            with torch.no_grad():
                for param, ref_param in zip(model.parameters(), reference.parameters(), strict=True):
                    ref_param.to_local().copy_(param.to_local())
        optim.zero_grad(set_to_none=True)
        ref_optim.zero_grad(set_to_none=True)
        for microbatch in range(2):
            sync = microbatch == 1
            model.set_requires_gradient_sync(sync)
            reference.set_requires_gradient_sync(sync)
            forward_kwargs, labels = _make_batch(config, multimodal, microbatch, step)
            temperature = 0.7
            output = model(**forward_kwargs, shift_labels=labels, temperature=temperature)
            if reference_kind == "logits":
                logits = (reference(**forward_kwargs).logits / temperature).float()
                ref_log_probs = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                ref_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)
            else:
                ref_output = reference(**forward_kwargs, shift_labels=labels, temperature=temperature)
                ref_log_probs, ref_entropy = ref_output.log_probs, ref_output.entropy
            assert output.log_probs.shape == ref_log_probs.shape
            assert output.entropy.shape == ref_entropy.shape
            torch.testing.assert_close(output.log_probs, ref_log_probs, atol=2e-2, rtol=2e-3)
            torch.testing.assert_close(output.entropy.float(), ref_entropy.float(), atol=2e-2, rtol=2e-3)
            loss = (-output.log_probs.mean() + 0.01 * output.entropy.mean()) / 2
            ref_loss = (-ref_log_probs.mean() + 0.01 * ref_entropy.mean()) / 2
            loss.backward()
            ref_loss.backward()
        for (name, param), (ref_name, ref_param) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == ref_name
            if not param.requires_grad:
                assert param.grad is None and ref_param.grad is None, name
                continue
            assert param.grad is not None, name
            grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
            if reference_kind == "logits":
                # Fused kernels accumulate/scale logits in FP32; the ordinary HF
                # path rounds the projection and temperature division to BF16.
                torch.testing.assert_close(
                    grad,
                    ref_grad,
                    atol=1e-3,
                    rtol=3e-2,
                    msg=lambda message, name=name, step=step: f"step={step}, {name}: {message}",
                )
                relative_error = (grad - ref_grad).norm() / ref_grad.norm().clamp_min(1e-8)
                assert relative_error < 0.03, (name, relative_error)
            else:
                torch.testing.assert_close(
                    grad,
                    ref_grad,
                    atol=1e-6,
                    rtol=1e-5,
                    msg=lambda message, name=name, step=step: f"step={step}, {name}: {message}",
                )
        optim.step()
        ref_optim.step()
        for (name, param), ref_param in zip(model.named_parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(
                param.to_local(),
                ref_param.to_local(),
                # Each SGD update (lr=0.1) starts from identical weights.
                atol=1e-4 if reference_kind == "logits" else 1e-6,
                rtol=3e-2 if reference_kind == "logits" else 1e-5,
                msg=lambda message, name=name, step=step: f"step={step}, {name}: {message}",
            )
    model.eval()
    with torch.no_grad():
        output = model(**forward_kwargs, temperature=temperature)
        assert torch.isfinite(output.log_probs).all()
        assert torch.isfinite(output.entropy).all()


@pytest.mark.parametrize("reference_kind", ["logits", "fused"])
@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_vl"])
@pytest.mark.parametrize("backend", ["torch", "triton", "liger", "tilelang"])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_fused_head_lifecycle_matrix(model_type, backend, offload, tied, reference_kind, monkeypatch):
    _run_fused_head_case(model_type, backend, offload, tied, reference_kind, monkeypatch)


@pytest.mark.parametrize("model_type", ["llama", "qwen2_vl", "qwen3_5", "glm4v"])
@pytest.mark.parametrize("backend", ["torch", "triton", "tilelang"])
def test_fused_head_additional_adapters(model_type, backend, monkeypatch):
    _run_fused_head_case(
        model_type, backend, offload=False, tied=False, reference_kind="logits", monkeypatch=monkeypatch
    )


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_vl"])
@pytest.mark.parametrize("backend", ["triton", "tilelang"])
@pytest.mark.parametrize("offload", [False, True])
def test_fused_head_topk_labels(model_type, backend, offload, monkeypatch):
    _skip_if_backend_unavailable(backend)
    config, model_cls, multimodal = _build_config(model_type, tied=False)
    torch.manual_seed(0)
    model = model_cls(config).cuda()
    reference = model_cls(config).cuda()
    reference.load_state_dict(model.state_dict())
    for candidate in (model, reference):
        for name, param in candidate.named_parameters():
            if "visual" in name:
                param.requires_grad_(False)
    original_forward = model_cls.forward
    monkeypatch.setattr(model_cls, "forward", original_forward)
    patch_forward_with_backends(model, True, backend)
    reference.forward = MethodType(original_forward, reference)

    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    kwargs = dict(
        mesh=mesh,
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        reshard_after_forward=True,
    )
    if offload:
        kwargs["offload_policy"] = CPUOffloadPolicy()
    _shard_model(model, model_type, tied=False, kwargs=kwargs)
    _shard_model(reference, model_type, tied=False, kwargs=kwargs)
    assert isinstance(model.lm_head, FSDPModule)

    for microbatch in range(2):
        sync = microbatch == 1
        model.set_requires_gradient_sync(sync)
        reference.set_requires_gradient_sync(sync)
        forward_kwargs, labels = _make_batch(config, multimodal, microbatch, step=0)
        topk_labels = ((labels.unsqueeze(-1) + torch.tensor([3, 7, 11], device="cuda")) % 256).to(torch.int64)
        temperature = 0.7
        output = model(**forward_kwargs, shift_labels=labels, topk_labels=topk_labels, temperature=temperature)
        logits = (reference(**forward_kwargs).logits / temperature).float()
        log_probs_full = logits.log_softmax(-1)
        ref_log_probs = log_probs_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        ref_topk_log_probs = log_probs_full.gather(-1, topk_labels)
        ref_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

        assert output.log_probs.shape == ref_log_probs.shape
        assert output.topk_log_probs.shape == ref_topk_log_probs.shape
        assert output.entropy.shape == ref_entropy.shape
        torch.testing.assert_close(output.log_probs, ref_log_probs, atol=2e-2, rtol=2e-3)
        torch.testing.assert_close(output.topk_log_probs, ref_topk_log_probs, atol=2e-2, rtol=2e-3)
        torch.testing.assert_close(output.entropy.float(), ref_entropy.float(), atol=2e-2, rtol=2e-3)

        loss = (-output.log_probs.mean() - 0.2 * output.topk_log_probs.mean() + 0.01 * output.entropy.mean()) / 2
        ref_loss = (-ref_log_probs.mean() - 0.2 * ref_topk_log_probs.mean() + 0.01 * ref_entropy.mean()) / 2
        loss.backward()
        ref_loss.backward()

    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if not param.requires_grad:
            continue
        grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
        torch.testing.assert_close(grad, ref_grad, atol=1e-3, rtol=3e-2, msg=name)


def _build_veomni_pair(tied: bool, offload: bool, use_fused_kernels: bool, backend: str):
    pytest.importorskip("veomni")
    from veomni.arguments import AcceleratorConfig, FSDPConfig, MixedPrecisionConfig, OpsImplementationConfig
    from veomni.distributed import parallel_state
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models.auto import build_foundation_model

    from verl.workers.engine.veomni.transformer_impl import _get_veomni_fsdp_basic_modules

    accelerator = AcceleratorConfig(
        dp_replicate_size=1,
        dp_shard_size=dist.get_world_size(),
        init_device="meta",
        fsdp_config=FSDPConfig(fsdp_mode="fsdp2"),
    )
    parallel_state.init_parallel_state_from_config(accelerator, name=None)

    config, _, _ = _build_config("qwen3", tied=tied)
    config.architectures = ["Qwen3ForCausalLM"]
    torch.manual_seed(0)
    model = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="eager",
        ops_implementation=OpsImplementationConfig(),
        init_device="cuda",
    )
    reference = build_foundation_model(
        config_path=config,
        weights_path=None,
        torch_dtype="float32",
        attn_implementation="eager",
        ops_implementation=OpsImplementationConfig(),
        init_device="cuda",
    )
    reference.load_state_dict(model.state_dict())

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
        basic_modules=list(getattr(reference, "_no_split_modules", None) or []),
    )
    with torch.no_grad():
        for param, ref_param in zip(model.parameters(), reference.parameters(), strict=True):
            ref_param.to_local().copy_(param.to_local())
    assert isinstance(model.lm_head, FSDPModule) is (not tied)
    assert isinstance(model.model.embed_tokens, FSDPModule) is (not tied)
    return config, model, reference


@pytest.mark.parametrize("backend", ["torch", "triton", "liger", "tilelang"])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("tied", [False, True])
def test_veomni_fused_head_lifecycle(backend, offload, tied):
    _skip_if_backend_unavailable(backend)
    config, model, reference = _build_veomni_pair(
        tied=tied,
        offload=offload,
        use_fused_kernels=True,
        backend=backend,
    )
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.1)

    for step in range(2):
        if step:
            with torch.no_grad():
                for param, ref_param in zip(model.parameters(), reference.parameters(), strict=True):
                    ref_param.to_local().copy_(param.to_local())
        optim.zero_grad(set_to_none=True)
        ref_optim.zero_grad(set_to_none=True)
        for microbatch in range(2):
            sync = microbatch == 1
            model.set_requires_gradient_sync(sync)
            reference.set_requires_gradient_sync(sync)
            forward_kwargs, labels = _make_batch(config, multimodal=False, microbatch=microbatch, step=step)
            temperature = 0.7
            output = model(
                **forward_kwargs,
                labels=forward_kwargs["input_ids"],
                shift_labels=labels,
                return_log_probs=True,
                temperature=temperature,
            )
            logits = (reference(**forward_kwargs).logits / temperature).float()
            ref_log_probs = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            ref_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

            assert output.log_probs.shape == ref_log_probs.shape
            assert output.entropy.shape == ref_entropy.shape
            torch.testing.assert_close(output.log_probs, ref_log_probs, atol=2e-2, rtol=2e-3)
            torch.testing.assert_close(output.entropy.float(), ref_entropy.float(), atol=2e-2, rtol=2e-3)

            loss = (-output.log_probs.mean() + 0.01 * output.entropy.mean()) / 2
            ref_loss = (-ref_log_probs.mean() + 0.01 * ref_entropy.mean()) / 2
            loss.backward()
            ref_loss.backward()

        for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
            grad, ref_grad = param.grad.to_local(), ref_param.grad.to_local()
            torch.testing.assert_close(grad, ref_grad, atol=1e-3, rtol=3e-2, msg=name)
        optim.step()
        ref_optim.step()


@pytest.mark.parametrize("backend", ["triton", "tilelang"])
def test_veomni_fused_head_topk_labels(backend):
    _skip_if_backend_unavailable(backend)
    config, model, reference = _build_veomni_pair(
        tied=False,
        offload=False,
        use_fused_kernels=True,
        backend=backend,
    )
    forward_kwargs, labels = _make_batch(config, multimodal=False, microbatch=0, step=0)
    topk_labels = ((labels.unsqueeze(-1) + torch.tensor([3, 7, 11], device="cuda")) % 256).to(torch.int64)
    temperature = 0.7

    output = model(
        **forward_kwargs,
        labels=forward_kwargs["input_ids"],
        shift_labels=labels,
        topk_labels=topk_labels,
        return_log_probs=True,
        temperature=temperature,
    )
    logits = (reference(**forward_kwargs).logits / temperature).float()
    log_probs_full = logits.log_softmax(-1)
    ref_log_probs = log_probs_full.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    ref_topk_log_probs = log_probs_full.gather(-1, topk_labels)
    ref_entropy = logits.logsumexp(-1) - (logits.softmax(-1) * logits).sum(-1)

    torch.testing.assert_close(output.log_probs, ref_log_probs, atol=2e-2, rtol=2e-3)
    torch.testing.assert_close(output.topk_log_probs, ref_topk_log_probs, atol=2e-2, rtol=2e-3)
    torch.testing.assert_close(output.entropy.float(), ref_entropy.float(), atol=2e-2, rtol=2e-3)

    loss = -output.log_probs.mean() - 0.2 * output.topk_log_probs.mean() + 0.01 * output.entropy.mean()
    ref_loss = -ref_log_probs.mean() - 0.2 * ref_topk_log_probs.mean() + 0.01 * ref_entropy.mean()
    loss.backward()
    ref_loss.backward()
    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(param.grad.to_local(), ref_param.grad.to_local(), atol=1e-3, rtol=3e-2, msg=name)


@pytest.mark.parametrize("sft_mode", ["verl_sft_logits", "native_loss_return_log_probs_false"])
@pytest.mark.parametrize("tied", [False, True])
def test_veomni_sft_unaffected_without_fused_kernel(sft_mode, tied):
    use_fused_kernels = sft_mode == "native_loss_return_log_probs_false"
    config, model, reference = _build_veomni_pair(
        tied=tied,
        offload=False,
        use_fused_kernels=use_fused_kernels,
        backend="tilelang",
    )
    forward_kwargs, labels = _make_batch(config, multimodal=False, microbatch=0, step=0)

    if sft_mode == "verl_sft_logits":
        assert not getattr(model, "_verl_veomni_fused_linear_patched", False)
        logits = model(**forward_kwargs).logits.float()
        ref_logits = reference(**forward_kwargs).logits.float()
        assert not hasattr(model.lm_head, "_verl_fused_forward")
        torch.testing.assert_close(logits, ref_logits, atol=1e-5, rtol=1e-5)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        ref_loss = torch.nn.functional.cross_entropy(ref_logits.reshape(-1, ref_logits.size(-1)), labels.reshape(-1))
    else:
        output = model(**forward_kwargs, labels=forward_kwargs["input_ids"], return_log_probs=False)
        ref_output = reference(**forward_kwargs, labels=forward_kwargs["input_ids"], return_log_probs=False)
        assert not hasattr(model.lm_head, "_verl_fused_forward")
        assert output.fused_linear_aux is None
        loss = output.loss
        ref_loss = ref_output.loss
        torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-5)

    loss.backward()
    ref_loss.backward()
    for (name, param), (_, ref_param) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        torch.testing.assert_close(param.grad.to_local(), ref_param.grad.to_local(), atol=1e-5, rtol=1e-5, msg=name)
