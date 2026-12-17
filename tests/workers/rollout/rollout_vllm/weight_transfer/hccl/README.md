# Native NCCL and HCCL weight transfer

The [GLM-5.3-Flash test](test_vllm_glm53_flash_broadcast.py) uses the registered `vllm_nccl` checkpoint engine on both platforms. The TP1 rollout runs on logical device 0 (transfer rank 1) and the trainer runs on logical device 1 (transfer rank 0). The native vLLM trainer manages rendezvous, packing and broadcast. Only IPC tests require device handle sharing.

The test first checks that cold loads of A and B produce distinct results. Sending A, B, then A through the same group catches stale weights even when tensor metadata stays unchanged. See the [run instructions](../README.md#run-glm-53-flash).

The existing [verl HCCL checkpoint tests](../../../../../checkpoint_engine/test_correctness_on_npu.py) exercise a different transport.
