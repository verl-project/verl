# Copyright 2026 Individual Contributor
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

"""Exercise a tiny random text decoder without downloading a pretrained model."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule

from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
from verl.workers.engine.fsdp.utils.embedding_checkpoint import EmbeddingLayout, merge_embedding_state_dict

qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

PATH = "model.layers.0.ple.ple_embedding.ngram_embedding"


def tiny_model():
    config = qwen4.Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts_per_tok=1,
        num_experts=2,
        layer_types=["linear_attention", "linear_attention"],
        eos_token_id=2,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[1, 2],
        ple_embed_dim=8,
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=11,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=2,
        use_cache=False,
        attn_implementation="eager",
        experts_implementation="eager",
    )
    return qwen4.Qwen4MoeForCausalLM(config)


def _worker(rank, directory):
    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2)
    try:
        torch.set_num_threads(1)
        mesh = init_device_mesh("cpu", (2,))
        kwargs = dict(local_files_only=True, use_kernels=False, dtype=torch.float32, experts_implementation="eager")
        checkpoint = Path(directory) / "model"
        reference = qwen4.Qwen4MoeForCausalLM.from_pretrained(checkpoint, **kwargs).train()
        engine = SimpleNamespace(
            engine_config=FSDPEngineConfig(
                strategy="fsdp2",
                embedding_chunk_path=PATH,
                embedding_chunk_bytes=80,
                mixed_precision={"param_dtype": "fp32"},
                use_no_sync_for_gradient_accumulation=False,
            ),
            model_config=SimpleNamespace(
                hf_config=qwen4.Qwen4MoeTextConfig.from_pretrained(checkpoint, local_files_only=True),
                local_path=str(checkpoint),
                model_type="language_model",
                use_fused_kernels=False,
                use_liger=False,
                fused_kernel_options=None,
                trust_remote_code=False,
                lora_rank=0,
                enable_gradient_checkpointing=True,
                enable_activation_offload=False,
            ),
            use_remove_padding=True,
            ulysses_sequence_parallel_size=1,
            device_mesh=mesh,
            _is_lora=False,
        )
        model = FSDPEngine._build_module(engine).train()
        dense = reference.get_submodule(PATH)
        assert model.get_submodule(PATH).weight.is_meta == bool(rank)
        with patch("verl.workers.engine.fsdp.utils.fsdp_utils.get_device_id", return_value="cpu"):
            model = FSDPEngine._build_fsdp_module(engine, model)
        table = model.get_submodule(PATH)
        assert not model.model.layers[0].gradient_checkpointing
        assert model.model.layers[1].gradient_checkpointing
        assert isinstance(model.get_input_embeddings(), torch.nn.Embedding)
        assert isinstance(model.model.layers[1].ple.ple_embedding.ngram_embedding, torch.nn.Embedding)
        assert not isinstance(table.weight, torch.Tensor)
        assert isinstance(model.model.layers[0], FSDPModule)
        assert all(isinstance(child, FSDPModule) for child in table.chunks)
        assert table.weight.device.type == "cpu"
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3, foreach=False)
        counts = []

        def record_call(module, inputs):
            counts.append(1)

        table.register_forward_pre_hook(record_call)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            ref_opt.zero_grad(set_to_none=True)
            ids = torch.tensor([[3 + step, 6, 1 + rank, 2, 3, 6, 3, 9]])
            expected = reference(input_ids=ids, use_cache=False).logits
            actual = model(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected)
            expected.square().mean().backward()
            actual.square().mean().backward()
            assert len(counts) == step + 1
            for p in reference.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad.div_(2)
            grad = torch.cat([child.weight.grad.full_tensor() for child in table.chunks])
            assert dense.weight.grad.count_nonzero()
            torch.testing.assert_close(grad, dense.weight.grad)
            opt.step()
            ref_opt.step()
            weight = torch.cat([child.weight.full_tensor() for child in table.chunks])
            torch.testing.assert_close(weight, dense.weight)

        layout = EmbeddingLayout.from_model(model)
        state = {
            key: param.full_tensor() if hasattr(param, "full_tensor") else param
            for key, param in model.state_dict().items()
        }
        merged = merge_embedding_state_dict(state, layout)
        reference.load_state_dict(merged, strict=True)
        if rank == 0:
            output = Path(directory) / "export"
            reference.save_pretrained(output)
            loaded = qwen4.Qwen4MoeForCausalLM.from_pretrained(output, **kwargs)
            torch.testing.assert_close(loaded.get_submodule(PATH).weight, weight, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_ple_training_and_hf_round_trip(tmp_path):
    torch.manual_seed(117)
    tiny_model().save_pretrained(tmp_path / "model")
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path),), nprocs=2, join=True)


@pytest.mark.parametrize(
    "sp_size, dynamic, size, group", [(2, False, 1, 1), (1, True, 1, 1), (1, False, 2, 1), (1, False, 1, 2)]
)
def test_reject_unsupported_ple_packing_before_collectives(sp_size, dynamic, size, group):
    engine = SimpleNamespace(
        module=SimpleNamespace(_verl_chunked_embedding_path=PATH),
        ulysses_sequence_parallel_size=sp_size,
    )
    data = {"use_dynamic_bsz": dynamic, "micro_batch_size_per_gpu": size, "force_group_size": group}
    with pytest.raises(ValueError, match="single sequence"):
        FSDPEngine.forward_backward_batch(engine, data, loss_function=None)
