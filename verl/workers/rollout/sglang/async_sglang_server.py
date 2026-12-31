# Copyright 2023-2024 SGLang Team
# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
import asyncio
import json
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Optional

import ray
import sglang.srt.entrypoints.engine
import torch
from ray.actor import ActorHandle
from sglang.srt.entrypoints.http_server import (
    Engine,
    ServerArgs,
    _GlobalState,
    app,
    set_global_state,
)
from sglang.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    GenerateReqInput,
    PauseGenerationReqInput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
)
from sglang.srt.managers.tokenizer_manager import ServerStatus

from verl.plugin.platform import get_platform
from verl.utils.distributed.device import get_visible_devices_keyword
from verl.utils.distributed.net_utils import get_free_port, is_valid_ipv6_address
from verl.utils.logger.tracking import RLInsightLogger
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler import (
    build_rollout_dist_profiler,
    build_sglang_profiler_args,
    relocate_rollout_traces,
    rollout_profiler_global_ranks,
)
from verl.workers.config import HFModelConfig, RolloutConfig
from verl.workers.rollout.replica import RolloutMode, RolloutReplica, TokenOutput, prefix_cache_salt
from verl.workers.rollout.server import BaseRolloutHttpServer
from verl.workers.rollout.sglang.utils.deterministic_sampling import (
    apply_full_determinism,
    inject_sampling_seed,
    uses_deterministic_sampling,
)
from verl.workers.rollout.sglang.utils.quant_utils import (
    prepare_sglang_quantization,
    resolve_sglang_quantization_config,
    set_default_sglang_quantization_backends,
    uses_sglang_refit_loader,
)
from verl.workers.rollout.sglang.utils.sglang_utils import (
    SGLANG_LORA_NAME,
    build_sglang_image_payload,
    default_stop_token_ids,
    extract_sglang_sampling_mask_with_coverage,
    extract_sglang_topk_logprobs_with_coverage,
    has_complete_sglang_topk_records,
    lora_base_kept_on_sleep,
    lora_rank_of,
    lora_served_as_adapter,
    sglang_lora_target_modules,
    sglang_vocab_size,
    validate_sglang_topk_request,
)
from verl.workers.rollout.utils import (
    dedup_image_tokens,
    get_max_position_embeddings,
    log_incomplete_topk_coverage,
    run_uvicorn,
    warn_topk_logprob_budget,
)

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

visible_devices_keyword = get_visible_devices_keyword()

_TOPK_PARSE_EXECUTOR = ThreadPoolExecutor(
    max_workers=min(4, os.cpu_count() or 1), thread_name_prefix="sglang-topk-parse"
)


@dataclass(frozen=True)
class _TopKRequestConfig:
    mode: Literal["logprob", "sampling_mask"]
    k: int
    vocab_size: Optional[int]
    temperature: float
    top_p: float
    top_k: int
    min_p: float


def _extract_prompt_logprobs_sglang(
    meta_info: dict,
    num_prompt_logprobs: int,
    sequence_length: int,
    result_dict: dict[str, list],
) -> None:
    """Shape SGLang input-logprobs into the vLLM ``extract_prompt_logprobs`` contract.
    Populates ``result_dict`` with two ``[sequence_length, max(num_prompt_logprobs, 1)]``
    lists — ``prompt_ids`` and ``prompt_logprobs`` — so the distillation teacher
    consumer in ``teacher_manager.AsyncTeacherLLMServerManager`` can treat vLLM and
    SGLang teachers interchangeably.
    SGLang returns input logprobs with length ``S == len(input_ids)`` whose first
    entry has ``logprob=None`` (no predicting context). That matches the vLLM
    convention, so we skip entry 0 and append a trailing dummy row to keep the
    total length equal to the consumer's ``len(sequence_ids)`` assertion.
    """
    input_token_logprobs = meta_info.get("input_token_logprobs") or []
    if num_prompt_logprobs > 0:
        input_top_logprobs = meta_info.get("input_top_logprobs") or []
    prompt_ids_ls: list[list[int]] = []
    prompt_logprobs_ls: list[list[float]] = []
    # Entry 0 has logprob=None (no predicting context); skip it, matching vLLM.
    for position in range(1, len(input_token_logprobs)):
        if num_prompt_logprobs == 0:
            logprob, token_id, _ = input_token_logprobs[position]
            prompt_ids_ls.append([int(token_id)])
            prompt_logprobs_ls.append([float(logprob)])
        else:
            top_entries = input_top_logprobs[position]
            # SGLang returns ranked best-first; we preserve that ordering so rank
            # 0 is the top-1 token, matching the vLLM extractor's rank-1 slot.
            ids = [int(tok_id) for _, tok_id, _ in top_entries]
            logprobs = [float(logprob) for logprob, _, _ in top_entries]
            assert len(ids) == num_prompt_logprobs, (
                f"SGLang returned {len(ids)} top logprobs at position {position}, expected {num_prompt_logprobs}."
            )
            prompt_ids_ls.append(ids)
            prompt_logprobs_ls.append(logprobs)
    # Trailing dummy row so total length == len(sequence_ids), matching vLLM.
    pad_width = max(num_prompt_logprobs, 1)
    prompt_ids_ls.append([0] * pad_width)
    prompt_logprobs_ls.append([0.0] * pad_width)
    assert len(prompt_ids_ls) == sequence_length, (
        f"SGLang prompt_logprobs length ({len(prompt_ids_ls)}) does not match "
        f"sequence length ({sequence_length}); check logprob_start_len=0 invariant."
    )
    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls


class SGLangHttpServer(BaseRolloutHttpServer):
    """SGLang http server in single node, this is equivalent to launch server with command line:
    ```
    python -m sglang.launch_server --node-rank 0 --nnode 1 ...
    ```

    Args:
        config (DictConfig): full config.
        rollout_mode (RolloutMode): rollout mode.
        replica_rank (int): replica rank, a replica may contain multiple nodes.
        node_rank (int): node rank.
        nnodes (int): number of nodes.
        cuda_visible_devices (str): cuda visible devices.
    """

    def __init__(
        self,
        config: RolloutConfig,
        model_config: HFModelConfig,
        rollout_mode: RolloutMode,
        workers: list[ActorHandle],
        replica_rank: int,
        node_rank: int,
        nnodes: int,
        cuda_visible_devices: str,
        base_gpu_id: int,
        disaggregation_role: str = "null",
        disaggregation_bootstrap_port: Optional[int] = None,
    ):
        print(
            f"SGLang http server: {rollout_mode=}, {replica_rank=}, {node_rank=}, "
            f"{nnodes=}, {cuda_visible_devices=}, role={disaggregation_role}"
        )
        os.environ[visible_devices_keyword] = cuda_visible_devices

        assert disaggregation_role in ("null", "prefill", "decode"), (
            f"disaggregation_role must be 'null'|'prefill'|'decode', got {disaggregation_role!r}"
        )
        self._disaggregation_role = disaggregation_role
        self._disaggregation_bootstrap_port = disaggregation_bootstrap_port

        self.config: RolloutConfig = omega_conf_to_dataclass(config)
        self.model_config: HFModelConfig = omega_conf_to_dataclass(model_config, dataclass_type=HFModelConfig)
        self._default_stop_token_ids = default_stop_token_ids(self.model_config)
        max_position_embeddings = get_max_position_embeddings(self.model_config.hf_config)
        if self.config.max_model_len is None:
            self.config.max_model_len = max_position_embeddings
        else:
            if self.config.max_model_len > max_position_embeddings:
                raise ValueError(
                    f"max_model_len ({self.config.max_model_len}) should be less than or equal to "
                    f"max_position_embeddings ({max_position_embeddings})"
                )
        super().__init__(node_rank=node_rank)
        self.rollout_mode = rollout_mode
        self.workers = workers

        self.replica_rank = replica_rank
        self.nnodes = nnodes
        self.base_gpu_id = base_gpu_id
        # model weights version, set by ServerAdapter when update weights.
        self.global_steps = None
        self._preserve_dispatch_hook_installed = False
        self._tracked_dispatch_rids: set[str] = set()
        self._dispatch_global_steps: dict[str, int | None] = {}
        self._dispatch_cache_salts: dict[str, str | None] = {}
        self._topk_budget_warnings: set[tuple] = set()
        self._topk_coverage_warnings: set[tuple] = set()
        # Cleared before the tokenizer manager pauses, set after it resumes.
        self._generation_allowed = asyncio.Event()
        self._generation_allowed.set()
        self._rejecting = False
        # Tracks currently offloaded SGLang memory tags once any release runs on this server.
        # ``None`` means no release has been observed yet on this instance.
        self._offloaded_tags: Optional[set[str]] = None
        # Set in launch_server: the engine samples with per-row seeds, so each request needs its own.
        self._deterministic_sampling = False

        # PD peer linkage populated post-launch by SGLangPDReplica.set_pd_peer.
        self._pd_decode_peers: list[ActorHandle] = []
        self._pd_bootstrap_host: Optional[str] = None

        # used for http server
        self._server_address = ray.util.get_node_ip_address().strip("[]")
        self._server_port = None

        # used for controlling sglang server profiler
        profiler_config = self.config.profiler
        tool_config = None
        if profiler_config is not None:
            if profiler_config.tool in ["torch", "npu"]:
                tool_config = omega_conf_to_dataclass((profiler_config.tool_config or {}).get(profiler_config.tool))
            else:
                logger.warning(f"agent loop only support torch and npu profiler, got {profiler_config.tool}")
                profiler_config = None
        # `ranks` in the rollout profiler config are global GPU ranks (as in the training roles);
        # map them to the replica that owns them so e.g. ranks=[0, 8] with tp=8 profiles the replicas
        # holding global ranks 0 and 8 (replicas 0 and 1), not replica indices 0 and 8.
        self.replica_world_size = (
            self.config.tensor_model_parallel_size
            * self.config.data_parallel_size
            * self.config.pipeline_model_parallel_size
        )
        self.profiler_controller = build_rollout_dist_profiler(
            self.replica_rank, self.replica_world_size, config=profiler_config, tool_config=tool_config
        )
        # A tp>1 engine profiles its whole replica, but the user asked for specific global GPU ranks;
        # keep only those when relocating so ranks=[0, 8] yields exactly GPU 0 and 8, not their tp-mates.
        self.profiler_keep_global_ranks = rollout_profiler_global_ranks(profiler_config)

        # For multi-node, we need dist_init_addr so nodes can coordinate NCCL init.
        # For single-node, let SGLang handle port selection internally via nccl_port,
        # which also avoids port conflicts.
        self._master_address = None
        self._master_port = None
        self._master_sock = None
        if self.nnodes > 1 and self.node_rank == 0:
            self._master_address = self._server_address
            self._master_port, self._master_sock = get_free_port(self._server_address, with_alive_sock=True)
            logger.info(
                f"SGLangHttpServer, replica_rank: {self.replica_rank}, "
                f"master address: {self._master_address}, port: {self._master_port}"
            )

    def get_master_address(self):
        """Get master address and port for init NCCL process group."""
        return self._master_address, self._master_port

    def get_server_address(self):
        """Get http server address and port."""
        assert self._server_port is not None, "http server is not launched, port is None"
        return self._server_address, self._server_port

    def get_admin_api_key(self) -> Optional[str]:
        """Get the admin API key protecting SGLang management endpoints."""
        return getattr(self, "_admin_api_key", None)

    async def set_pd_peer(self, decode_peers: list, bootstrap_host: str):
        assert isinstance(decode_peers, list) and decode_peers
        self._pd_decode_peers = list(decode_peers)
        self._pd_bootstrap_host = bootstrap_host

    def _prepend_cu12_lib_to_ld_library_path(self) -> None:
        """Ray runtime_env.pip installs cu12 into a transient venv, not the usual
        site-packages. NIXL's UCX plugin dlopens libcudart.so.12 from
        LD_LIBRARY_PATH; wrong path ⇒ scheduler subprocess dies with SIGABRT."""
        try:
            import nvidia.cuda_runtime as cu12_mod
        except ImportError as e:
            logger.warning(
                f"nvidia.cuda_runtime not importable: {e}. "
                f"NIXL may fail with 'libcudart.so.12: cannot open shared object'."
            )
            return
        cu12_lib = str(Path(cu12_mod.__file__).parent / "lib")
        if not os.path.isdir(cu12_lib):
            return
        existing = os.environ.get("LD_LIBRARY_PATH", "")
        if cu12_lib in existing.split(":"):
            return
        os.environ["LD_LIBRARY_PATH"] = f"{cu12_lib}:{existing}" if existing else cu12_lib
        logger.info(f"Prepended {cu12_lib} to LD_LIBRARY_PATH for NIXL/UCX dlopen.")

    async def launch_server(self, master_address: str = None, master_port: int = None):
        if self._disaggregation_role != "null":
            self._prepend_cu12_lib_to_ld_library_path()

        if self.nnodes > 1:
            if self.node_rank != 0:
                assert master_address and master_port, "non-master node should provide master address and port"
                self._master_address = master_address
                self._master_port = master_port

        engine_kwargs = self.config.get("engine_kwargs", {}).get("sglang", {}) or {}
        apply_full_determinism(engine_kwargs, self.config.full_determinism)
        self._deterministic_sampling = uses_deterministic_sampling(engine_kwargs)
        attention_backend = engine_kwargs.pop("attention_backend", None)
        mm_attention_backend = engine_kwargs.pop("mm_attention_backend", None)
        # Delta checkpoint engines apply sparse weight updates in place through SGLang's
        # custom-weight-loader hook; register the verl loader so the update requests'
        # load_format resolves inside the TP workers.
        custom_weight_loader = list(engine_kwargs.pop("custom_weight_loader", None) or [])
        ce_backend = str((self.config.get("checkpoint_engine", None) or {}).get("backend", ""))
        if ce_backend == "delta_sharded":
            from verl.workers.rollout.sglang.utils.delta_loader import LOADER_FQN

            if LOADER_FQN not in custom_weight_loader:
                custom_weight_loader.append(LOADER_FQN)
        is_npu = get_platform().device_name == "npu"
        if is_npu and engine_kwargs.get("device") is None:
            # torch_npu can make CUDA appear available to SGLang's device detection.
            engine_kwargs["device"] = "npu"
        if attention_backend is None:
            if is_npu:
                attention_backend = "ascend"
            else:
                # Default to flashinfer on CUDA (users can opt into fa3/fa4 via engine_kwargs).
                attention_backend = "aiter" if torch.version.hip is not None else "flashinfer"
        # mm_attention_backend uses a different name space than attention_backend
        # (e.g. text "flashinfer" vs vision "flashinfer_cudnn"), so don't mirror it.
        # Leave None to let sglang's VisionAttention auto-pick per device
        # (triton_attn on Ada, fa3 on Hopper, fa4 on Blackwell).
        model_override_args = {}
        quantization_config = resolve_sglang_quantization_config(self.config, self.model_config)
        if quantization_config is not None and (
            self.config.quantization.enabled or uses_sglang_refit_loader(quantization_config)
        ):
            # The trainer quantizes every refit to this config. On Hopper the block-FP8 linear/MoE methods keep
            # weights in checkpoint layout after loading, so update_weights_from_tensor can write refits in place.
            quantization_config = prepare_sglang_quantization(
                quantization_config,
                custom_weight_loader,
                engine_kwargs,
            )
            model_override_args["quantization_config"] = quantization_config
            logger.info(f"Rollout quantization_config: {quantization_config}")

        set_default_sglang_quantization_backends(quantization_config, engine_kwargs)
        infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
        args = {
            "model_path": self.model_config.local_path,
            "dtype": self.config.dtype,
            "context_length": self.config.max_model_len,
            "mem_fraction_static": self.config.gpu_memory_utilization,
            "disable_cuda_graph": self.config.enforce_eager,
            "enable_memory_saver": True,
            "base_gpu_id": self.base_gpu_id,
            "gpu_id_step": 1,
            "tp_size": infer_tp,
            "dp_size": self.config.data_parallel_size,
            "ep_size": self.config.expert_parallel_size,
            "node_rank": self.node_rank,
            "load_format": self.config.load_format,
            "nnodes": self.nnodes,
            "trust_remote_code": self.model_config.trust_remote_code,
            "max_running_requests": self.config.get("max_num_seqs", None),
            "log_level": "error",
            "mm_attention_backend": mm_attention_backend,
            "attention_backend": attention_backend,
            "skip_tokenizer_init": self.config.skip_tokenizer_init,
            "skip_server_warmup": True,
            "json_model_override_args": json.dumps(model_override_args),
            "custom_weight_loader": custom_weight_loader or None,
            **engine_kwargs,
        }

        # update lora-related args
        if self.lora_as_adapter:
            args.update(
                {
                    "enable_lora": True,
                    "max_lora_rank": lora_rank_of(self.model_config),
                    "lora_target_modules": sglang_lora_target_modules(self.model_config.target_modules),
                }
            )
        # Only set dist_init_addr for multi-node; for single-node, let SGLang
        # handle port selection internally via nccl_port to avoid conflicts.
        if self.nnodes > 1:
            dist_init_addr = (
                f"[{self._master_address}]:{self._master_port}"
                if is_valid_ipv6_address(self._master_address)
                else f"{self._master_address}:{self._master_port}"
            )
            args["dist_init_addr"] = dist_init_addr

        if self.config.prometheus.enable or RLInsightLogger.enabled():
            if self.config.prometheus.served_model_name:
                # Extract model name from path if it's a full path
                served_model_name = self.config.prometheus.served_model_name
                if "/" in served_model_name:
                    # If it's a full path, extract the last part as model name
                    served_model_name = served_model_name.split("/")[-1]
                args["served_model_name"] = served_model_name

            # start sglang metrics
            args["enable_metrics"] = True

        # HYBRID mode also needs CPU weight backup so that:
        #   1. sleep() can release GPU weights to free memory for the training engine.
        #   2. naive update_weights() can call resume(tags=["weights"]) to reload weights
        #      from CPU before applying the latest trainer weights via IPC.
        # Without this, sleep() releases GPU memory but update_weights() cannot restore
        # the weight buffers, causing OOM when training tries to use the freed memory.
        args["enable_weights_cpu_backup"] = (
            self.rollout_mode in (RolloutMode.COLOCATED, RolloutMode.HYBRID) or self.model_config.lora_rank > 0
        )

        if self._disaggregation_role != "null":
            disagg = self.config.disaggregation
            args["disaggregation_mode"] = self._disaggregation_role
            args["disaggregation_transfer_backend"] = disagg.transfer_backend
            # Bind HTTP + bootstrap to the routable node IP; default 127.0.0.1
            # makes decode-to-prefill bootstrap connection fail across nodes.
            args["host"] = self._server_address
            if self._disaggregation_bootstrap_port is not None:
                args["disaggregation_bootstrap_port"] = self._disaggregation_bootstrap_port
            if disagg.ib_device is not None:
                args["disaggregation_ib_device"] = disagg.ib_device

        if self.config.enable_rollout_routing_replay:
            args.update({"enable_return_routed_experts": True})

        # mtp
        if self.config.mtp is not None and self.config.mtp.enable and self.config.mtp.enable_rollout:
            args["speculative_algorithm"] = self.config.mtp.speculative_algorithm
            args["speculative_num_steps"] = self.config.mtp.speculative_num_steps
            args["speculative_eagle_topk"] = self.config.mtp.speculative_eagle_topk
            args["speculative_num_draft_tokens"] = self.config.mtp.speculative_num_draft_tokens

            args["enable_weights_cpu_backup"] = True
            args["enable_draft_weights_cpu_backup"] = True

        # SGLang 1.0 requires --admin-api-key to unlock management endpoints
        # (weight updates, LoRA, memory occupation, pause/resume, profiling).
        self._admin_api_key = (
            engine_kwargs.pop("admin_api_key", None)
            or os.environ.get("SGLANG_ADMIN_API_KEY")
            or secrets.token_urlsafe(32)
        )
        args["admin_api_key"] = self._admin_api_key

        # NOTE: We can't directly call SGLang's launch_server since it's not an async function.
        # https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/http_server.py
        os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
        server_args = ServerArgs(**args)
        (
            self.tokenizer_manager,
            self.template_manager,
            _port_args,
            scheduler_init_result,
            subprocess_watchdog,
            self._weight_cache_daemon_procs,
        ) = Engine._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=sglang.srt.entrypoints.engine.init_tokenizer_manager,
            run_scheduler_process_func=sglang.srt.entrypoints.engine.run_scheduler_process,
            run_detokenizer_process_func=sglang.srt.entrypoints.engine.run_detokenizer_process,
        )

        # In multi-node cases, non-zero rank nodes should not launch http server.
        if self.node_rank > 0:
            return

        self._install_preserve_dispatch_hook()
        self.scheduler_info = scheduler_init_result.scheduler_infos[0]
        self.tokenizer_manager._subprocess_watchdog = subprocess_watchdog
        set_global_state(
            _GlobalState(
                tokenizer_manager=self.tokenizer_manager,
                template_manager=self.template_manager,
                scheduler_info=self.scheduler_info,
            )
        )
        app.is_single_tokenizer_mode = True

        # Set warmup_thread_kwargs to avoid AttributeError in lifespan function;
        # lifespan also mounts Prometheus middleware when enable_metrics is set.
        app.server_args = server_args
        app.warmup_thread_kwargs = {"server_args": server_args}

        self._server_port, self._server_task = await run_uvicorn(app, server_args, self._server_address)
        self.tokenizer_manager.server_status = ServerStatus.Up

    @staticmethod
    def _check_flush_cache_result(res: Any) -> None:
        if getattr(res, "success", True) is False:
            raise RuntimeError(f"SGLang tokenizer_manager.flush_cache() failed: {res!r}")

    async def _release_memory_tags(self, tags: list[str]) -> None:
        if not tags:
            return
        obj = ReleaseMemoryOccupationReqInput(tags=list(tags))
        await self.tokenizer_manager.release_memory_occupation(obj, None)
        offloaded = getattr(self, "_offloaded_tags", None)
        if offloaded is None:
            self._offloaded_tags = set(tags)
        else:
            offloaded.update(tags)

    async def _resume_memory_tags(self, tags: list[str]) -> None:
        if not tags:
            return
        offloaded = getattr(self, "_offloaded_tags", None)
        if offloaded is not None:
            # SGLang's resume_memory_occupation removes tags from an internal set (KeyError on
            # already-resident tags) and interprets an empty list as "resume all".
            to_resume = [tag for tag in tags if tag in offloaded]
            if not to_resume:
                return
        else:
            to_resume = list(tags)
        obj = ResumeMemoryOccupationReqInput(tags=to_resume)
        await self.tokenizer_manager.resume_memory_occupation(obj, None)
        if offloaded is not None:
            offloaded.difference_update(to_resume)

    @RLInsightLogger.trace_state_decorator(
        "resume_weights", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def resume_weights(self):
        """Restore model weight buffers while leaving KV cache asleep."""
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        if getattr(self, "_offloaded_tags", None) is None:
            if self.rollout_mode == RolloutMode.STANDALONE or lora_base_kept_on_sleep(self.model_config):
                return
        await self._resume_memory_tags(["weights"])

    @RLInsightLogger.trace_state_decorator(
        "wake_up", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def wake_up(self):
        if self.node_rank != 0:
            return

        if self.rollout_mode == RolloutMode.HYBRID:
            # In hybrid mode, rollout is wake up in `update_weights`
            raise ValueError(f"wake_up not support rollout_mode {self.rollout_mode}")
        elif self.rollout_mode == RolloutMode.COLOCATED:
            # Resume exactly what sleep() released; adapter mode keeps the base weights resident
            # unless lora.resync_base is set.
            tags = ["kv_cache"] if lora_base_kept_on_sleep(self.model_config) else ["kv_cache", "weights"]
            await self._resume_memory_tags(tags)
            self._check_flush_cache_result(await self.tokenizer_manager.flush_cache())
        elif self.rollout_mode == RolloutMode.STANDALONE:
            # In standalone mode, resume kv_cache if free_cache_engine is enabled
            await self._resume_memory_tags(["kv_cache"])
            self._check_flush_cache_result(await self.tokenizer_manager.flush_cache())

    @property
    def lora_as_adapter(self) -> bool:
        """See :func:`verl.workers.rollout.sglang.utils.sglang_utils.lora_served_as_adapter`."""
        return lora_served_as_adapter(self.model_config)

    @RLInsightLogger.trace_state_decorator(
        "sleep", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def sleep(self):
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return

        # When using LoRA as adapter (merge=False), only release kv_cache —
        # keep base weights in GPU so we only need to sync adapter deltas.
        # With lora.resync_base, the base is re-synced on every update, so release it too.
        # Mirrors the vLLM sleep() pattern in vllm_async_server.py.
        if lora_base_kept_on_sleep(self.model_config):
            tags = ["kv_cache"]
        else:
            tags = ["kv_cache", "weights"]

        if self.rollout_mode in (RolloutMode.HYBRID, RolloutMode.COLOCATED):
            await self._release_memory_tags(tags)
        elif self.rollout_mode == RolloutMode.STANDALONE:
            await self._release_memory_tags(["kv_cache"])

    @RLInsightLogger.trace_state_decorator(
        "clear_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def clear_kv_cache(self):
        if self.node_rank == 0:
            self._check_flush_cache_result(await self.tokenizer_manager.flush_cache())

    @RLInsightLogger.trace_state_decorator(
        "release_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def release_kv_cache(self):
        """Release only kv_cache GPU memory, keeping model weights intact."""
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        await self._release_memory_tags(["kv_cache"])

    @RLInsightLogger.trace_state_decorator(
        "resume_kv_cache", state_lane_id=lambda self: ray.get_runtime_context().get_actor_name()
    )
    async def resume_kv_cache(self):
        """Restore kv_cache GPU memory after a weight sync. Counterpart to release_kv_cache()."""
        if self.node_rank != 0 or not self.config.free_cache_engine:
            return
        await self._resume_memory_tags(["kv_cache"])
        self._check_flush_cache_result(await self.tokenizer_manager.flush_cache())

    async def _generate_disaggregated(
        self,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Optional[list[Any]],
        video_data: Optional[list[Any]],
    ) -> TokenOutput:
        """Fan out paired local-prefill + remote-decode calls and return the decode output."""
        room = secrets.randbits(63)
        decode_peer = self._pd_decode_peers[secrets.randbelow(len(self._pd_decode_peers))]
        prefill_coro = self.generate(
            prompt_ids,
            dict(sampling_params),
            f"{request_id}_P",
            image_data=image_data,
            video_data=video_data,
            bootstrap_host=self._pd_bootstrap_host,
            bootstrap_port=self._disaggregation_bootstrap_port,
            bootstrap_room=room,
        )
        decode_coro = decode_peer.generate.remote(
            prompt_ids,
            dict(sampling_params),
            f"{request_id}_D",
            image_data=image_data,
            video_data=video_data,
            bootstrap_host=self._pd_bootstrap_host,
            bootstrap_port=self._disaggregation_bootstrap_port,
            bootstrap_room=room,
        )
        _, decode_output = await asyncio.gather(prefill_coro, decode_coro)
        return decode_output

    def _prepare_sampling_params(
        self, prompt_ids: list[int], sampling_params: dict[str, Any]
    ) -> tuple[bool, int, Optional[int]]:
        """Normalize generation budget, stop tokens, and logprob flags on ``sampling_params``."""
        max_possible_tokens = self.config.max_model_len - len(prompt_ids) - 1
        if max_possible_tokens < 0:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) exceeds the model's maximum context length "
                f"({self.config.max_model_len})."
            )

        if "max_new_tokens" in sampling_params:
            max_new_tokens = sampling_params.pop("max_new_tokens")
        elif "max_tokens" in sampling_params:
            # support vllm-style 'max_tokens' param
            max_new_tokens = sampling_params.pop("max_tokens")
        else:
            # Cap max_tokens by response_length to ensure tensor alignment,
            # and by remaining budget to prevent OOM in multi-turn rollouts.
            max_new_tokens = min(
                self.config.response_length, self.config.prompt_length + self.config.response_length - len(prompt_ids)
            )

        # Clamp max_new_tokens to the valid range [0, max_possible_tokens]
        max_new_tokens = max(0, min(max_new_tokens, max_possible_tokens))
        assert max_new_tokens <= max_possible_tokens, (
            f"max_new_tokens {max_new_tokens} exceeds available context space {max_possible_tokens}"
        )
        sampling_params["max_new_tokens"] = max_new_tokens

        # Forward rollout.ignore_eos and default EOS IDs (SGLang skips tokenizer init by default).
        sampling_params.setdefault("ignore_eos", self.config.get("ignore_eos", False))
        if not sampling_params.get("ignore_eos") and self._default_stop_token_ids:
            caller_stops = sampling_params.get("stop_token_ids") or ()
            sampling_params["stop_token_ids"] = list(dict.fromkeys((*caller_stops, *self._default_stop_token_ids)))

        return_logprob = sampling_params.pop("logprobs", False)
        topk_log_probs = sampling_params.pop("topk_log_probs", 0)
        # vLLM-style "prompt_logprobs=K" from the distillation teacher: request
        # input-token logprobs for every position (top-K when K>0, sampled-token
        # logprob only when K==0). Translate to SGLang's per-request logprob API.
        prompt_logprobs = sampling_params.pop("prompt_logprobs", None)
        return return_logprob, topk_log_probs, prompt_logprobs

    def _configure_topk_request(
        self,
        request: dict[str, Any],
        sampling_params: dict[str, Any],
        *,
        return_logprob: bool,
        topk_log_probs: int,
        prompt_logprobs: Optional[int],
        warn_budget: bool,
    ) -> Optional[_TopKRequestConfig]:
        """Validate and attach SGLang 1.0.0 top-k / sampling-mask request fields for score centering."""
        if not (return_logprob and topk_log_probs > 0):
            return None

        return_original_logprob = os.getenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "").lower() in ("true", "1")
        topk_mode = validate_sglang_topk_request(
            sampling_params,
            topk_log_probs,
            prompt_logprobs=prompt_logprobs,
            return_original_logprob=return_original_logprob,
        )
        vocab_size = sglang_vocab_size(self.model_config, self.tokenizer_manager)
        if vocab_size is not None and topk_log_probs > vocab_size:
            raise ValueError(f"SGLang rollout.topk_log_probs={topk_log_probs} exceeds model vocab_size={vocab_size}")

        # Pin temperature explicitly so SGLang's preferred_sampling_params merge cannot inject greedy temperature=0.
        sampling_params.setdefault("temperature", 1.0)
        server_args = getattr(self.tokenizer_manager, "server_args", None)
        if topk_mode == "logprob":
            if any(getattr(server_args, attr, None) for attr in ("enable_watermark", "watermark_config")):
                raise ValueError(
                    "SGLang untruncated score centering is incompatible with watermarking because reported "
                    "log-probs precede watermark masking."
                )
            if getattr(server_args, "rl_on_policy_target", None):
                raise ValueError(
                    "SGLang rl_on_policy_target returns BF16 torch.log_softmax results whose quantization error "
                    "can exceed the FP32 mass tolerance for untruncated score centering. "
                    "This mode requires SGLang to return FP32 log-probs."
                )
            # Pin untruncated defaults explicitly so SGLang's preferred_sampling_params merge cannot inject truncation.
            sampling_params["top_k"] = -1
            sampling_params["top_p"] = 1.0
            sampling_params["min_p"] = 0.0
            request.update(
                top_logprobs_num=topk_log_probs,
                return_flat_raw_output_top_logprobs=True,
                return_flat_raw_top_logprobs_b64=True,
            )
        else:
            disaggregation_mode = getattr(server_args, "disaggregation_mode", None)
            if disaggregation_mode not in (None, "", "null") and os.getenv(
                "SGLANG_ENABLE_DISAGG_SAMPLING_MASK", ""
            ).lower() not in ("1", "true", "yes", "y"):
                raise ValueError(
                    "SGLang sampling-mask score centering with prefill-decode disaggregation requires "
                    "SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on both prefill and decode servers."
                )
            request.update(
                return_logprob=False,
                return_sampling_mask=True,
                sampling_logprobs_mode="support",
                return_flat_raw_sampling_mask=True,
                return_flat_raw_sampling_mask_b64=True,
            )

        topk_cfg = _TopKRequestConfig(
            mode=topk_mode,
            k=topk_log_probs,
            vocab_size=vocab_size,
            temperature=sampling_params["temperature"],
            top_p=sampling_params.get("top_p", 1.0),
            top_k=sampling_params["top_k"],
            min_p=sampling_params.get("min_p", 0.0),
        )
        if topk_mode == "sampling_mask" and warn_budget:
            warn_topk_logprob_budget(
                temperature=topk_cfg.temperature,
                top_p=topk_cfg.top_p,
                top_k=topk_cfg.top_k,
                min_p=topk_cfg.min_p,
                logprobs=topk_cfg.k,
                warned_signatures=self._topk_budget_warnings,
            )
        return topk_cfg

    def _install_preserve_dispatch_hook(self) -> None:
        """Assign versioned cache salt after SGLang's own pause gate and before dispatch."""
        if not self.config.preserve_kv_cache or self._preserve_dispatch_hook_installed:
            return

        def tag_tokenized_obj(tokenized_obj) -> None:
            computed_salt = prefix_cache_salt(self.config, self.global_steps)
            if computed_salt is not None:
                tokenized_obj.cache_salt = getattr(tokenized_obj, "cache_salt", None) or computed_salt
            else:
                tokenized_obj.cache_salt = None
            rid = getattr(tokenized_obj, "rid", None)
            if rid in self._tracked_dispatch_rids:
                self._dispatch_global_steps[rid] = self.global_steps
                self._dispatch_cache_salts[rid] = tokenized_obj.cache_salt

        original_send_one_request = self.tokenizer_manager._send_one_request

        async def send_with_preserved_version(tokenized_obj):
            tag_tokenized_obj(tokenized_obj)
            return await original_send_one_request(tokenized_obj)

        self.tokenizer_manager._send_one_request = send_with_preserved_version

        original_send_batch_request = getattr(self.tokenizer_manager, "_send_batch_request", None)
        if original_send_batch_request is not None:

            async def send_batch_with_preserved_version(tokenized_objs):
                for item in tokenized_objs:
                    tag_tokenized_obj(item)
                return await original_send_batch_request(tokenized_objs)

            self.tokenizer_manager._send_batch_request = send_batch_with_preserved_version

        self._preserve_dispatch_hook_installed = True

    async def _extract_topk_output(
        self,
        output: dict[str, Any],
        meta_info: dict[str, Any],
        finish_reason: Optional[str],
        topk_cfg: _TopKRequestConfig,
        extra_fields: dict[str, Any],
    ) -> tuple[list[int], list[float]]:
        """Extract sampled log-probs, top-k head, and support coverage off the asyncio event loop."""
        token_ids = list(output.get("output_ids", []) if finish_reason == "abort" else output["output_ids"])
        if finish_reason == "abort" and not has_complete_sglang_topk_records(meta_info, len(token_ids), topk_cfg.mode):
            # Aborted requests can omit or truncate flat mask/logprob buffers; drop unverified tokens so caller retries.
            token_ids = []

        extractor = (
            extract_sglang_sampling_mask_with_coverage
            if topk_cfg.mode == "sampling_mask"
            else extract_sglang_topk_logprobs_with_coverage
        )
        (
            log_probs,
            extra_fields["response_topk_ids"],
            extra_fields["response_topk_log_probs"],
            extra_fields["response_support_complete"],
        ) = await asyncio.get_running_loop().run_in_executor(
            _TOPK_PARSE_EXECUTOR,
            partial(extractor, meta_info, token_ids, topk_cfg.k, vocab_size=topk_cfg.vocab_size),
        )
        if topk_cfg.mode == "sampling_mask" and not extra_fields["response_support_complete"].all():
            log_incomplete_topk_coverage(
                temperature=topk_cfg.temperature,
                top_p=topk_cfg.top_p,
                top_k=topk_cfg.top_k,
                min_p=topk_cfg.min_p,
                logprobs=topk_cfg.k,
                warned_signatures=self._topk_coverage_warnings,
                target_logger=logger,
            )
        return token_ids, log_probs

    @staticmethod
    def _extract_plain_logprobs(
        output: dict[str, Any], meta_info: dict[str, Any], request_id: str
    ) -> tuple[list[int], list[float]]:
        """Extract sampled-token log-probs for non-top-k requests."""
        token_ids = list(output.get("output_ids", []))
        output_token_logprobs = meta_info.get("output_token_logprobs") or []
        if output_token_logprobs and len(output_token_logprobs) == len(token_ids):
            return token_ids, [float(log_prob) for log_prob, _, _ in output_token_logprobs]
        # SGLang may return mismatched lengths (e.g. max_new_tokens=0
        # produces a phantom logprob entry with empty output_ids), or
        # an abort may leave an empty logprob payload.
        if len(output_token_logprobs) != len(token_ids):
            logger.error(
                f"output_token_logprobs length ({len(output_token_logprobs)}) != "
                f"output_ids length ({len(token_ids)}) for request {request_id}"
            )
        return [], []

    def _extract_routed_experts(self, output: dict[str, Any]):
        """Extract reshaped MoE routed experts when rollout routing replay is enabled."""
        if not self.config.enable_rollout_routing_replay:
            return None
        captured = output.get("meta_info", {}).get("routed_experts", None)
        if captured is None:
            return None
        from sglang.srt.state_capturer.routed_experts import extract_routed_experts_from_meta_info

        routed_experts = extract_routed_experts_from_meta_info(output)
        hf_config = self.model_config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        if not hasattr(text_config, "num_hidden_layers") or not hasattr(text_config, "num_experts_per_tok"):
            raise AttributeError(
                "enable_rollout_routing_replay requires an MoE model config with "
                "`num_hidden_layers` and `num_experts_per_tok`"
            )
        return routed_experts.reshape(-1, text_config.num_hidden_layers, text_config.num_experts_per_tok)

    async def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        sampling_params: dict[str, Any],
        request_id: str,
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        bootstrap_host: Optional[str] = None,
        bootstrap_port: Optional[int] = None,
        bootstrap_room: Optional[int] = None,
        session_id: Optional[str] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        cache_salt: Optional[str] = None,
    ) -> TokenOutput:
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.tolist()

        # For custom image sizes, send the actual HF features with the expanded trajectory.
        # Qwen's raw-image path in SGLang ignores per-request HF processor kwargs.
        has_raw_images = bool(image_data) and not isinstance(image_data[0], dict)
        if has_raw_images and (mm_processor_kwargs or video_data):
            image_data = await asyncio.to_thread(
                build_sglang_image_payload, self.model_config.processor, image_data, prompt_ids, mm_processor_kwargs
            )
            has_raw_images = False

        # PD top-level dispatch: prefill mints a bootstrap_room and fans out
        # paired local-prefill + remote-decode calls; decode returns the tokens
        # (prefill only materialises KV and pushes via NIXL). Random peer
        # choice avoids systematic skew from heavy-tailed RL prompt lengths.
        if self._disaggregation_role == "prefill" and self._pd_decode_peers and bootstrap_room is None:
            rejected = await self._park_until_admitted(request_id)
            if rejected is not None:
                return rejected
            return await self._generate_disaggregated(prompt_ids, sampling_params, request_id, image_data, video_data)

        # TODO(@wuxibin): switch to `/generate` http endpoint once multi-modal support ready.
        is_pd_prefill_leg = self._disaggregation_role == "prefill" and bootstrap_room is not None
        return_logprob, topk_log_probs, prompt_logprobs = self._prepare_sampling_params(prompt_ids, sampling_params)
        if self._deterministic_sampling:
            # Without a per-request seed SGLang reuses one default seed, so all n samples of a
            # prompt come out identical and GRPO groups collapse.
            inject_sampling_seed(sampling_params, self.config.seed, request_id)

        request: dict[str, Any] = {
            "rid": request_id,
            "input_ids": prompt_ids,
            "sampling_params": sampling_params,
            "return_logprob": return_logprob or prompt_logprobs is not None,
            "image_data": image_data,
            # video_data holds processor features ({"format": "processor_output", ...}) built by
            # the agent loop, not raw frames: SGLang's video_data only accepts a path/url/base64
            # or a dict. Dropping it silently makes the model answer video questions blind.
            "video_data": video_data,
        }
        if has_raw_images and not video_data:
            # Only raw images go through SGLang's placeholder expansion.
            request["input_ids"] = dedup_image_tokens(
                prompt_ids, self.model_config.processor, preserve_image_boundaries=True
            )
        if prompt_logprobs is not None:
            request["logprob_start_len"] = 0
            if prompt_logprobs > 0:
                request["top_logprobs_num"] = prompt_logprobs

        topk_cfg = self._configure_topk_request(
            request,
            sampling_params,
            return_logprob=return_logprob,
            topk_log_probs=topk_log_probs,
            prompt_logprobs=prompt_logprobs,
            warn_budget=not is_pd_prefill_leg,
        )

        if self.config.enable_rollout_routing_replay:
            request["return_routed_experts"] = True

        # SGLang's scheduler rejects disagg-mode requests without bootstrap_room.
        if bootstrap_room is not None:
            request["bootstrap_host"] = bootstrap_host
            request["bootstrap_port"] = bootstrap_port
            request["bootstrap_room"] = bootstrap_room

        generate_request = GenerateReqInput(**request)

        # Add lora request
        if self.lora_as_adapter:
            generate_request.lora_path = SGLANG_LORA_NAME

        # Gate every request on business pause (_generation_allowed) before capturing the admission
        # weight version (and salt) so parked requests record and salt with the weights they run on.
        # Preserved mode assigns the version salt and start step at dispatch (after SGLang's own
        # pause gate) in _install_preserve_dispatch_hook unless the caller passed a carried cache_salt.
        rejected = await self._park_until_admitted(request_id)
        if rejected is not None:
            return rejected
        start_global_steps = self.global_steps
        if self.config.preserve_kv_cache:
            if cache_salt is not None:
                generate_request.cache_salt = cache_salt
        else:
            salt_value = prefix_cache_salt(self.config, start_global_steps)
            if salt_value is not None:
                generate_request.cache_salt = salt_value

        with RLInsightLogger.trace_state(
            "sglang_generate",
            state_lane_id=ray.get_runtime_context().get_actor_name(),
        ):
            if self.config.preserve_kv_cache:
                self._tracked_dispatch_rids.add(request_id)
            try:
                output = await self.tokenizer_manager.generate_request(generate_request, None).__anext__()
            except BaseException:
                self._dispatch_global_steps.pop(request_id, None)
                self._dispatch_cache_salts.pop(request_id, None)
                raise
            finally:
                if self.config.preserve_kv_cache:
                    self._tracked_dispatch_rids.discard(request_id)

        meta_info = output.get("meta_info", {})
        finish_reason = meta_info.get("finish_reason")
        finish_reason = finish_reason["type"] if finish_reason else None
        if self.config.preserve_kv_cache:
            extra_fields = {"global_steps": self.global_steps}
            start_global_steps = self._dispatch_global_steps.pop(request_id, self.global_steps)
            versions = [step for step in (start_global_steps, self.global_steps) if step is not None]
            min_v = min(versions) if versions else None
            max_v = max(versions) if versions else None
            extra_fields.update(
                min_global_steps=min_v,
                max_global_steps=max_v,
            )
            if min_v is not None and max_v is not None and min_v != max_v:
                # Without per-token version attribution from SGLang, explicitly emit an empty
                # span list so downstream clients do not attribute all tokens to max_global_steps.
                extra_fields["token_version_spans"] = []
            cache_salt = self._dispatch_cache_salts.pop(request_id, None)
            if cache_salt is not None:
                extra_fields["cache_salt"] = cache_salt
        else:
            # Before the first set_global_steps the admission version is None; report the end version then, so that
            # LLMServerClient's setdefault() does not keep a None start version.
            min_global_steps = self.global_steps if start_global_steps is None else start_global_steps
            extra_fields = {"global_steps": self.global_steps, "min_global_steps": min_global_steps}
            if salt_value is not None:
                extra_fields["salt_global_steps"] = start_global_steps

        # The PD prefill leg only materializes KV and hands off first-token state; its output is discarded.
        if is_pd_prefill_leg:
            return TokenOutput(
                token_ids=[],
                log_probs=None,
                routed_experts=None,
                stop_reason=finish_reason,
                extra_fields=extra_fields,
            )

        if topk_cfg is not None:
            token_ids, log_probs = await self._extract_topk_output(
                output, meta_info, finish_reason, topk_cfg, extra_fields
            )
        elif return_logprob or prompt_logprobs is not None:
            token_ids, log_probs = self._extract_plain_logprobs(output, meta_info, request_id)
        else:
            token_ids = output["output_ids"]
            log_probs = None

        routed_experts = self._extract_routed_experts(output)

        if prompt_logprobs is not None:
            _extract_prompt_logprobs_sglang(
                meta_info=meta_info,
                num_prompt_logprobs=prompt_logprobs,
                sequence_length=len(prompt_ids),
                result_dict=extra_fields,
            )

        # Re-key backend spec-decoding stats to the rollout-common names.
        if self.config.mtp is not None and self.config.mtp.enable and self.config.mtp.enable_rollout:
            extra_fields["spec_num_draft_tokens"] = int(
                meta_info.get("spec_draft_token_num", self.config.mtp.speculative_num_draft_tokens)
            )
            extra_fields["spec_num_accepted_tokens"] = int(meta_info.get("spec_accept_token_num", 0))
            extra_fields["spec_num_verify_steps"] = int(meta_info.get("spec_verify_ct", 0))

        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason=finish_reason,
            extra_fields=extra_fields,
        )

    async def _park_until_admitted(self, request_id: str) -> Optional[TokenOutput]:
        """Wait out a closed pause gate, or fail fast when rejecting."""
        gen_allowed = getattr(self, "_generation_allowed", None)
        while gen_allowed is not None and not gen_allowed.is_set():
            if getattr(self, "_rejecting", False):
                logger.debug("rejecting request %s: SGLang server left rotation behind a closed gate", request_id)
                return TokenOutput(
                    token_ids=[],
                    log_probs=None,
                    routed_experts=None,
                    stop_reason="aborted",
                    extra_fields={"global_steps": self.global_steps},
                )
            await gen_allowed.wait()
        return None

    async def abort_all_requests(self, reject_request: bool = False):
        if self.node_rank != 0:
            return
        self._rejecting = reject_request
        self._generation_allowed.clear()
        try:
            await self.tokenizer_manager.pause_generation(PauseGenerationReqInput(mode="abort"))
        except Exception:
            # Not paused, so do not hold requests behind the gate.
            self._rejecting = False
            self._generation_allowed.set()
            raise

    async def pause_generation(self):
        """Pause the scheduler in place without aborting requests or releasing their KV."""
        if self.node_rank != 0:
            return
        # Do NOT acquire model_update_lock.writer_lock here: in-flight generate_request()
        # coroutines hold reader_lock until completion, so acquiring the writer lock would
        # drain them instead of pausing in place. SGLang's pause_generation(mode="in_place")
        # sets is_pause=True to gate new admissions and skips writer_lock during updates.
        self._generation_allowed.clear()
        try:
            await self.tokenizer_manager.pause_generation(PauseGenerationReqInput(mode="in_place"))
        except BaseException:
            # Not paused, so do not hold requests behind the gate.
            self._generation_allowed.set()
            raise

    async def resume_generation(self):
        if self.node_rank != 0:
            return
        await self.tokenizer_manager.continue_generation(ContinueGenerationReqInput())
        self._rejecting = False
        self._generation_allowed.set()

    async def start_profile(self, **kwargs):
        if (
            self.profiler_controller.check_enable()
            and self.profiler_controller.check_this_rank()
            and self.profiler_controller.is_discrete_mode()
        ):
            profile_args = build_sglang_profiler_args(
                self.profiler_controller.config, self.profiler_controller.tool_config, self.replica_rank
            )
            tokenizer_manager = getattr(self, "tokenizer_manager", None)
            if tokenizer_manager is None:
                return
            await tokenizer_manager.start_profile(ProfileReq(**profile_args))

    async def stop_profile(self):
        if (
            self.profiler_controller.check_enable()
            and self.profiler_controller.check_this_rank()
            and self.profiler_controller.is_discrete_mode()
        ):
            tokenizer_manager = getattr(self, "tokenizer_manager", None)
            if tokenizer_manager is None:
                return
            await tokenizer_manager.stop_profile()
            # Relocate the engine's traces into save_path (when relocate_results is set) so the
            # training worker's single end-of-run upload of the whole save_path picks them up. The
            # rollout engine does not run the finish command itself: it shares save_path with the
            # colocated training worker, so uploading here too would send the same directory twice.
            relocate_rollout_traces(
                self.profiler_controller.config,
                self.replica_rank,
                self.replica_world_size,
                self.profiler_keep_global_ranks,
            )


class SGLangReplica(RolloutReplica):
    def __init__(
        self,
        replica_rank: int,
        config: RolloutConfig,
        model_config: HFModelConfig,
        gpus_per_node: int = 8,
        is_reward_model: bool = False,
        is_teacher_model: bool = False,
        name_suffix: str = "",
    ):
        super().__init__(
            replica_rank, config, model_config, gpus_per_node, is_reward_model, is_teacher_model, name_suffix
        )
        self.server_class = ray.remote(SGLangHttpServer)

    def _get_server_env_vars(self, node_ids: list[str]) -> dict[str, str]:
        """Environment variables of this replica's server actors (one per node, ``node_ids`` in node-rank order).

        Platforms whose engine needs per-replica settings (e.g. the device topology of the replica's hosts) can
        override this instead of ``launch_servers``.
        """
        return {
            **{var: "1" for var in get_platform().ray_noset_envvars()},
            **get_platform().rollout_env_vars(),
        }

    async def launch_servers(self):
        """Launch http server in each node."""
        assert len(self.workers) == self.world_size, (
            f"worker number {len(self.workers)} not equal to world size {self.world_size}"
        )

        # get (node_id, CUDA_VISIBLE_DEVICES) of all workers
        worker_infos = await asyncio.gather(
            *[
                worker.__ray_call__.remote(
                    # A worker that holds no accelerator (e.g. on TPU, where the engine opens the devices itself)
                    # has no visible-devices variable; it contributes no devices.
                    lambda self: (ray.get_runtime_context().get_node_id(), os.environ.get(visible_devices_keyword, ""))
                )
                for worker in self.workers
            ]
        )
        worker_cuda_visible_devices = [worker_info[1] for worker_info in worker_infos]
        worker_node_ids = [worker_info[0] for worker_info in worker_infos]
        base_gpu_id = 0
        infer_tp = self.config.tensor_model_parallel_size * self.config.data_parallel_size
        replica_world_size = infer_tp * self.config.pipeline_model_parallel_size
        if os.environ.get(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword}", None):
            logger.warning(f"RAY_EXPERIMENTAL_NOSET_{visible_devices_keyword} is set True!")
            base_gpu_id = (0 + self.replica_rank * replica_world_size) % self.gpus_per_node
        # create server actor in each node with node affinity and cuda visible devices
        env_vars = self._get_server_env_vars(worker_node_ids[:: self.gpus_per_replica_node])
        for node_rank in range(self.nnodes):
            workers = self.workers[
                node_rank * self.gpus_per_replica_node : (node_rank + 1) * self.gpus_per_replica_node
            ]
            node_cuda_visible_devices_set = worker_cuda_visible_devices[
                node_rank * self.gpus_per_replica_node : (node_rank + 1) * self.gpus_per_replica_node
            ]
            node_cuda_visible_devices = ",".join(
                map(
                    str,
                    sorted(
                        set(
                            int(device)
                            for worker_devices_set in node_cuda_visible_devices_set
                            for device in worker_devices_set.split(",")
                            if device.strip()
                        )
                    ),
                )
            )

            node_id = worker_node_ids[node_rank * self.gpus_per_replica_node]
            if self.is_reward_model:
                name = f"sglang_server_reward_{self.replica_rank}_{node_rank}{self.name_suffix}"
            elif self.is_teacher_model:
                name = f"sglang_server_teacher_{self.replica_rank}_{node_rank}{self.name_suffix}"
            else:
                name = f"sglang_server_{self.replica_rank}_{node_rank}{self.name_suffix}"
            server = self.server_class.options(
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,
                ),
                runtime_env={"env_vars": env_vars},
                name=name,
                max_concurrency=self.config.ray_actor_max_concurrency,
            ).remote(
                config=self.config,
                model_config=self.model_config,
                rollout_mode=self.rollout_mode,
                workers=workers,
                replica_rank=self.replica_rank,
                node_rank=node_rank,
                nnodes=self.nnodes,
                cuda_visible_devices=node_cuda_visible_devices,
                base_gpu_id=base_gpu_id,
            )
            self.servers.append(server)

        # launch http server in each node
        master_address, master_port = None, None
        if self.nnodes > 1:
            master_address, master_port = await self.servers[0].get_master_address.remote()
        await asyncio.gather(
            *[
                server.launch_server.remote(master_address=master_address, master_port=master_port)
                for server in self.servers
            ]
        )

        if self.config.preserve_kv_cache:
            self.is_multimodal, self.is_quantized = await self.servers[0].__ray_call__.remote(
                lambda server: (
                    bool(server.tokenizer_manager.model_config.is_multimodal),
                    bool(
                        getattr(server.tokenizer_manager.model_config, "quantization", None)
                        or getattr(
                            getattr(server.tokenizer_manager.model_config, "hf_config", None),
                            "quantization_config",
                            None,
                        )
                    ),
                )
            )

        # get http server address from first server
        server_address, server_port = await self.servers[0].get_server_address.remote()
        self._server_handle = self.servers[0]
        self._server_address = (
            f"[{server_address}]:{server_port}"
            if is_valid_ipv6_address(server_address)
            else f"{server_address}:{server_port}"
        )

    @property
    def supports_preserved_weight_updates(self) -> bool:
        """Restrict preservation to standalone, unquantized, non-LoRA full-weight replicas."""
        engine_kwargs = self.config.engine_kwargs.get("sglang", {}) or {}
        effective_dp = int(engine_kwargs.get("dp_size", self.config.data_parallel_size))
        effective_pp = int(engine_kwargs.get("pp_size", self.config.pipeline_model_parallel_size))
        effective_tp = int(
            engine_kwargs.get("tp_size", self.config.tensor_model_parallel_size * self.config.data_parallel_size)
        )
        lora = getattr(self.model_config, "lora", None) or {}
        lora_rank = getattr(self.model_config, "lora_rank", 0) or lora.get("rank", 0)
        hf_config = getattr(self.model_config, "hf_config", None)
        return (
            self.config.data_parallel_size == 1
            and self.config.pipeline_model_parallel_size == 1
            and effective_dp == 1
            and effective_pp == 1
            and effective_tp == self.config.tensor_model_parallel_size
            and not getattr(self.config.disaggregation, "enabled", False)
            and not getattr(self, "is_multimodal", False)
            and not engine_kwargs.get("enable_multimodal")
            and not getattr(self, "is_quantized", False)
            and not getattr(self.config.quantization, "enabled", False)
            and not getattr(hf_config, "quantization_config", None)
            and not engine_kwargs.get("quantization")
            and not (self.config.mtp is not None and self.config.mtp.enable)
            and not any(str(key).startswith("speculative") and value for key, value in engine_kwargs.items())
            and not engine_kwargs.get("enable_lora")
            and not engine_kwargs.get("lora_paths")
            and not lora_rank
            and "delta" not in str(self.config.checkpoint_engine.backend)
        )

    async def pause_generation(self):
        """Pause the primary server's scheduler in place."""
        await self.servers[0].pause_generation.remote()

    async def abort_all_requests(self, reject_request: bool = False):
        """Abort all ongoing generation requests on the primary server.

        SGLang control RPCs are only served by the node-rank 0 server for a
        multi-node replica, so avoid broadcasting this call to every server.
        """
        await self.servers[0].abort_all_requests.remote(reject_request=reject_request)

    async def resume_generation(self):
        """Resume generation on the primary server after abort_all_requests."""
        await self.servers[0].resume_generation.remote()
