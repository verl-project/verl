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

"""
This module is used to merge huggingface model and test verl checkpoints from FSDP and Megatron backends.

To merge FSDP checkpoints:
```sh
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir checkpoints/verl_fsdp_gsm8k_examples/qwen2_5_0b5_fsdp_saveload/global_step_1/actor \
    --target_dir /path/to/merged_hf_model
```

To merge Megatron checkpoints:
```sh
python -m verl.model_merger merge \
    --backend megatron \
    --tie-word-embedding \
    --local_dir checkpoints/verl_megatron_gsm8k_examples/qwen2_5_0b5_megatron_saveload/global_step_1/actor \
    --target_dir /path/to/merged_hf_model
```

or use distribtued merge for large models like dpskv3 671B

```sh
torchrun --nproc_per_node 1 --nnodes 8 --node_rank ${RANK} -m verl.model_merger merge\
    --backend megatron \
    --local_dir ./checkpoints/global_step_1/actor \
    --target_dir /path/to/merged_hf_model
```

To merge VeOmni checkpoints (DeepSeek-V4 is exported in its original FP8/FP4 layout, which needs the base model):
```sh
python -m verl.model_merger merge \
    --backend veomni \
    --local_dir checkpoints/global_step_10/actor \
    --base_model_path /path/to/DeepSeek-V4-Flash \
    --target_dir /path/to/merged_hf_model
```


For more details, please refer to documentation:
https://verl.readthedocs.io/en/latest/advance/checkpoint.html#convert-fsdp-and-megatron-checkpoints-to-huggingface-format-model
"""

import inspect
import os
from typing import Any

import torch.distributed as dist

from .base_model_merger import BaseModelMerger, ModelMergerConfig, generate_config_from_args, parse_args


def create_model_merger(config: ModelMergerConfig) -> BaseModelMerger:
    """Instantiate the concrete :class:`BaseModelMerger` for ``config.backend``."""
    if config.backend == "fsdp":
        from .fsdp_model_merger import FSDPModelMerger

        return FSDPModelMerger(config)
    if config.backend == "megatron":
        from .megatron_model_merger import MegatronModelMerger

        if config.has_quantization:
            if "reconstruct_fp32_master" in inspect.signature(MegatronModelMerger.__init__).parameters:
                return MegatronModelMerger(config, reconstruct_fp32_master=True)
            raise NotImplementedError(
                "Direct FP32 -> Quantized Megatron export requires MegatronModelMerger optimizer/dist_ckpt "
                "FP32 master-weight reconstruction (PR #9125)."
            )
        return MegatronModelMerger(config)
    if config.backend == "veomni":
        from .veomni_model_merger import VeOmniModelMerger

        return VeOmniModelMerger(config)
    if config.backend == "hf":
        from .hf_model_merger import HFModelMerger

        return HFModelMerger(config)
    raise NotImplementedError(f"Unknown backend: {config.backend}")


def run_model_merger(config: ModelMergerConfig) -> dict[str, Any] | None:
    """Execute ``merge`` (including one-step direct FP32 -> Quantized HF export) or ``test``."""
    if config.has_quantization and config.is_value_model:
        raise ValueError("Offline rollout quantization (--quant-*) is not supported with --is-value-model.")

    quant_hf_config_path = config.hf_model_config_path
    if (
        config.backend == "veomni"
        and config.base_model_path
        and os.path.isfile(os.path.join(config.base_model_path, "config.json"))
    ):
        quant_hf_config_path = config.base_model_path

    if config.has_quantization:
        from verl.workers.qat.offline_export import validate_offline_quant_export_config

        assert config.target_dir is not None and quant_hf_config_path is not None
        validate_offline_quant_export_config(
            hf_config_path=quant_hf_config_path,
            target_dir=config.target_dir,
            linear=config.quant_linear,
            moe=config.quant_moe,
            moe_activation=config.quant_moe_activation,
            ignore=config.quant_ignore,
            config_file=config.quant_config_file,
            target_engine=config.target_engine,
            trust_remote_code=config.trust_remote_code,
        )

    merger = create_model_merger(config)
    try:
        if not config.has_quantization:
            merger.merge_and_save()
            return None

        from verl.workers.qat.offline_export import export_quantized_hf_checkpoint

        assert config.target_dir is not None and quant_hf_config_path is not None
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        preserved_names = merger.get_dtype_preserved_names()
        stream = merger.iter_hf_tensors()
        serve_meta: dict[str, Any] | None = None
        if rank == 0:
            serve_meta = export_quantized_hf_checkpoint(
                stream,
                hf_config_path=quant_hf_config_path,
                target_dir=config.target_dir,
                linear=config.quant_linear,
                moe=config.quant_moe,
                moe_activation=config.quant_moe_activation,
                ignore=config.quant_ignore,
                config_file=config.quant_config_file,
                non_quant_dtype=config.resolved_export_dtype,
                target_engine=config.target_engine,
                trust_remote_code=config.trust_remote_code,
                preserved_names=preserved_names,
            )
            print(f"Recommended launch command:\n  {serve_meta['cli_example']}")
            if config.hf_upload:
                merger.upload_to_huggingface()
        else:
            for _ in stream:
                pass
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return serve_meta
    finally:
        merger.cleanup()


def main():
    args = parse_args()
    config = generate_config_from_args(args)
    print(f"config: {config}")
    run_model_merger(config)


if __name__ == "__main__":
    main()
