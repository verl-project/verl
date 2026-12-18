# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from verl.workers.engine.fsdp.qwen4_routing import Qwen4Routing
from verl.workers.rollout.qwen4_r3 import supports_qwen4_r3_build, validate_qwen4_routes


@pytest.mark.parametrize(
    "release,model,router,aux,ok",
    [
        ("0.1.dev7", "qwen4_moe", True, True, True),
        ("0.21.0", "qwen4_moe", True, True, False),
        ("0.1.dev7", "other", True, True, False),
        ("0.1.dev7", "qwen4_moe", True, False, False),
        ("0.1.dev7", "qwen4_moe", False, True, False),
    ],
)
def test_source_capabilities(release, model, router, aux, ok):
    from packaging.version import Version

    fields = {}
    if router:
        fields["enable_return_routed_experts"] = None
    if aux:
        fields["aux_output_config"] = None
    cls = SimpleNamespace(__dataclass_fields__=fields)
    assert supports_qwen4_r3_build(Version(release), SimpleNamespace(model_type=model), cls) is ok


def test_active_routing_rows():
    config = SimpleNamespace(num_hidden_layers=40, num_experts_per_tok=8, num_experts=256)
    routes = np.tile(np.arange(248, 256, dtype=np.uint8), (5, 40, 1))
    prompt = [11, 12, 13]
    validate_qwen4_routes(routes, config, prompt, 3)
    for bad in (None, routes[1:], routes[:, :-1], routes.astype(float), routes.astype(int) + 1, np.zeros_like(routes)):
        with pytest.raises(ValueError):
            validate_qwen4_routes(bad, config, prompt, 3)


class Gate(nn.Module):
    norm_topk_prob = True

    def forward(self, logits):
        probs = logits.float().softmax(-1)
        weights, ids = probs.topk(2)
        return logits, weights.to(logits.dtype), ids


def router(gates):
    layers = [SimpleNamespace(mlp=SimpleNamespace(gate=g)) for g in gates]
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        config=SimpleNamespace(text_config=SimpleNamespace(num_experts_per_tok=2)),
    )
    return Qwen4Routing(model)


@pytest.mark.parametrize("normalize", [True, False])
def test_replay_and_reverse_order_recompute(normalize):
    gates = [Gate(), Gate()]
    ctl = router(gates)
    for first in (2, 1):
        ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
        targets = torch.tensor([[[first, 3], [1, 2]]], dtype=torch.int16)
        ctl.prepare({"input_ids": ids, "routed_experts": targets}, pad_size=1)
        x = torch.tensor([[200.0, 2, 1, 0], [1.0, 2, 3, 4]], requires_grad=True)
        actual, expected = [], []
        for i, gate in enumerate(gates):
            gate.norm_topk_prob = normalize
            _, weights, chosen = checkpoint(gate, x, use_reentrant=True)
            want = torch.cat([targets[:, i].long(), torch.tensor([[3, 2]])])
            assert torch.equal(chosen, want)
            ref = x.gather(-1, want).softmax(-1) if normalize else x.softmax(-1).gather(-1, want)
            torch.testing.assert_close(weights, ref)
            actual.append(weights[:, 0].sum())
            expected.append(ref[:, 0].sum())
        ctl.validate_replay()
        (want_grad,) = torch.autograd.grad(sum(expected), x)
        sum(actual).backward()
        torch.testing.assert_close(x.grad, want_grad)
    ctl.clear()


def test_reject_missing_or_wrong_routes():
    ctl = router([Gate()])
    with pytest.raises(RuntimeError, match="Missing rollout routes"):
        ctl.prepare({}, pad_size=0)
    ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
    with pytest.raises(ValueError, match="expected"):
        ctl.prepare({"input_ids": ids, "routed_experts": torch.zeros(2, 1, 2)}, 0)
    ctl.clear()


def test_fp32_head_reuses_weight_and_supports_chunk_loss():
    from verl.workers.engine.fsdp.fsdp_turbo_impl import _Float32LMHead

    original = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    head = _Float32LMHead(4, 6, bias=False, device="meta")
    head.weight = original.weight
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(x)
    torch.testing.assert_close(logits, nn.functional.linear(x.float(), original.weight.float()))
    logits.sum().backward()
    assert original.weight.grad is not None
    assert head(x, lambda h, w, b, y: w, None) is original.weight


def test_qwen4_vl_expanded_prompt_roundtrip():
    from verl.workers.rollout.utils import dedup_image_tokens

    class Qwen4VLProcessor(SimpleNamespace):
        pass

    processor = Qwen4VLProcessor(image_token_id=248056, video_token_id=248057)
    for count in (1, 72, 256):
        actor = [12, 13] + [248056] * count + [14, 24]
        request = dedup_image_tokens(actor, processor)
        assert request == [12, 13, 248056, 14, 24]
        assert request[:2] + [248056] * count + request[3:] == actor


def test_absolute_slots_missing_gate_and_cleanup():
    gates = [Gate(), Gate()]
    ctl = router(gates)
    ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
    logits = torch.tensor([[5.0, 3.0, 2.0, 1.0]])
    ctl.prepare({"input_ids": ids, "routed_experts": torch.tensor([[[2, 1], [1, 3]]])}, 0)
    assert gates[1](logits)[2].tolist() == [[1, 3]]
    with pytest.raises(RuntimeError, match="missed"):
        ctl.validate_replay()
    assert gates[0](logits)[2].tolist() == [[2, 1]]
    ctl.validate_replay()
    ctl.clear()
    assert gates[0](logits)[2].tolist() == [[0, 1]]


def test_reject_offset_mismatch_even_with_same_token_count():
    ctl = router([Gate()])
    ids = torch.nested.nested_tensor([torch.arange(1), torch.arange(2)], layout=torch.jagged)
    routes = torch.nested.nested_tensor([torch.ones(n, 1, 2, dtype=torch.int16) for n in (2, 1)], layout=torch.jagged)
    with pytest.raises(ValueError, match="offsets"):
        ctl.prepare({"input_ids": ids, "routed_experts": routes}, 0)


def test_engine_clears_routes_on_failure(monkeypatch):
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    gate = Gate()
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine._routing = router([gate])
    logits = torch.tensor([[5.0, 3.0, 2.0, 1.0]])

    def fail(self, data, loss_function, forward_only):
        self._routing.prepare(data, 0)
        assert gate(logits)[2].tolist() == [[2, 3]]
        raise RuntimeError("test failure")

    monkeypatch.setattr(FSDPEngineWithLMHead, "forward_backward_batch", fail)
    ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
    with pytest.raises(RuntimeError, match="test failure"):
        engine.forward_backward_batch({"input_ids": ids, "routed_experts": torch.tensor([[[2, 3]]])}, None)
    assert gate(logits)[2].tolist() == [[0, 1]]


def test_fp32_rollout_dtype_and_mask():
    from verl.workers.rollout.vllm.patch.model_patch import monkey_patch_compute_logits

    model = SimpleNamespace(compute_logits=lambda x: x.clone())
    monkey_patch_compute_logits(model, 4, [1], check_fp32=True)
    with pytest.raises(RuntimeError, match="FP32"):
        model.compute_logits(torch.ones(2, 6, dtype=torch.bfloat16))
    result = model.compute_logits(torch.ones(2, 6))
    assert torch.isneginf(result[:, [1, 4, 5]]).all() and (result[:, [0, 2, 3]] == 1).all()


@pytest.mark.parametrize("target,n,tp", [("a3", 16, 8), ("a5", 8, 4)])
def test_launcher(target, n, tp, monkeypatch):
    import subprocess
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    for name in ("NDEVICES_PER_NODE", "GEN_TP", "EP_SIZE", "VP_SIZE", "FSDP_SIZE", "NNODES", "PROFILE_STEP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TRUST_REMOTE_CODE", raising=False)
    root = Path(__file__).resolve().parents[3]
    script = root / "examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
    args = subprocess.check_output(["bash", str(script), target, "--dry-run"], text=True).splitlines()
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=args)
        ar = cfg.actor_rollout_ref
        fsdp = instantiate(ar.actor.fsdp_config)
        assert ar.actor.strategy == "fsdp_turbo" and fsdp.router_replay.mode == "R3"
        assert instantiate(ar.ref.fsdp_config).router_replay.mode == "disabled"
        assert ar.rollout.enable_rollout_routing_replay and ar.rollout.enable_prefix_caching
        assert ar.rollout.tensor_model_parallel_size == tp
        assert ar.model.override_config.head_dtype == ar.rollout.engine_kwargs.vllm.hf_overrides.head_dtype == "float32"
        assert not ar.actor.use_kl_loss and not ar.model.use_fused_kernels and not fsdp.use_torch_compile
        assert ar.model.trust_remote_code is False
        assert fsdp.qwen4_ple_sharded_load
        dist = ar.actor.fsdp_config.turbo_config.distributed
        assert dist.fsdp_plan.output_dtype is None
        assert (
            cfg.trainer.n_gpus_per_node
            == dist.fully_shard_parallel_size
            == dist.expert_parallel_size
            == dist.vocab_parallel_size
            == n
        )
        assert "router_replay_plan" not in dist


def test_relative_launcher_profile_and_trust(monkeypatch):
    import subprocess
    from pathlib import Path

    cwd = Path(__file__).resolve().parents[3] / "examples/ascend_extras"
    script = "grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
    monkeypatch.setenv("PROFILE_STEP", "5")
    monkeypatch.setenv("TRUST_REMOTE_CODE", "True")
    monkeypatch.delenv("PROFILE_DIR", raising=False)

    def dry_run(*overrides):
        args = subprocess.check_output(["bash", script, "a3", "--dry-run", *overrides], cwd=cwd, text=True)
        assert "actor_rollout_ref.model.trust_remote_code=True" in args.splitlines()
        return dict(arg.split("=", 1) for arg in args.splitlines())["global_profiler.save_path"]

    assert Path(dry_run()).parent == cwd / "grpo_trainer/profiles"
    monkeypatch.setenv("PROFILE_DIR", "/tmp/env-profile")
    assert dry_run() == "/tmp/env-profile"
    assert dry_run("global_profiler.save_path=/tmp/cli-profile") == "/tmp/cli-profile"


@pytest.mark.parametrize("mode,ref,expected", [("R3", False, True), ("disabled", False, False), ("R3", True, False)])
def test_engine_hook_scope_and_fp32(monkeypatch, mode, ref, expected):
    import sys

    from verl.workers.engine.fsdp import fsdp_turbo_impl as turbo

    monkeypatch.setitem(
        sys.modules,
        "fsdp_turbo.fsdp_turbo",
        SimpleNamespace(FSDPTurbo=lambda config, module: SimpleNamespace(model=module)),
    )
    monkeypatch.setattr(turbo, "fsdp2_load_full_state_dict", lambda *args: None)
    engine = object.__new__(turbo.FSDPTurboEngineWithLMHead)
    engine.engine_config = SimpleNamespace(router_replay={"mode": mode}, forward_only=ref, offload_policy=False)
    hf = SimpleNamespace(
        model_type="qwen4_moe", head_dtype="float32", text_config=SimpleNamespace(num_experts_per_tok=2)
    )
    engine.model_config = SimpleNamespace(hf_config=hf, use_fused_kernels=False, use_remove_padding=True)
    engine.fsdp_turbo_config = SimpleNamespace(
        distributed=SimpleNamespace(fsdp_plan=SimpleNamespace(output_dtype="bf16"))
    )
    engine._parallel_state = SimpleNamespace(get_cp_group_size=lambda: 1)
    engine.use_ulysses_sp = False
    gate = Gate()
    model = nn.Module()
    model.config = hf
    model.model = SimpleNamespace(
        language_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(gate=gate))])
    )
    model.lm_head = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    weight = model.lm_head.weight
    engine._build_fsdp_module(model)
    assert model.lm_head.weight is weight and engine.fsdp_turbo_config.distributed.fsdp_plan.output_dtype is None
    assert (engine._routing is not None) == expected
    assert len(gate._forward_hooks) == int(expected)
    if expected:
        engine.fsdp_turbo_config.distributed.router_replay_plan = SimpleNamespace(enabled=True)
        with pytest.raises(ValueError, match="native"):
            engine._build_fsdp_module(model)


def test_qwen4_processor_receives_ids_without_decode():
    from verl.utils.tokenizer import build_multimodal_processor_inputs

    ids = [101, 2, 102]
    result = build_multimodal_processor_inputs(lambda **kw: kw, input_ids=ids, images=["sample"])
    assert result["input_ids"] == ids and "text" not in result
    legacy = build_multimodal_processor_inputs(lambda **kw: kw, text=["abc"])
    assert legacy["text"] == ["abc"] and "input_ids" not in legacy
