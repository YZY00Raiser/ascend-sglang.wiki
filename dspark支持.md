Welcome to the ascend-sglang wiki!
```
- 所有 spec 解码的 target verify 都复用 decode graph runner，`capture_forward_mode` 直接设为`TARGET_VERIFY` ，`captured_req_width = verify_num_draft_tokens` ： decode_cuda_graph_runner.py
- NPU 后端对每个 shape 用`torch.npu.graph(graph, ...)` 捕获一次，replay 前把 live 输入拷进图内静态 buffer： npu_cudagraph_backend.py 、 prepare_replay
- `ModelRunner` 把`TARGET_VERIFY` 视为可走图模式，直接进`decode_cuda_graph_runner.execute()` ： model_runner.py
- DSV4.1 在 NPU 上被强制要求 static verify：request-major 矩形`bs × stride` 布局，禁止 COMPACT / CAP_ACCEPT： ascend_dsv4_backend.py
- replay 时 NPU 后端刷新 verify 形状的元数据：`_build_dsv4_graph_replay_ctx` 、`_refresh_graph_verify_rows` 、`_refresh_graph_dsv41_verify_1d` 、低比例 page table / positions_cmp_padding、DP idle 时`_clear_graph_dsv41_verify_metadata` ： ascend_dsv4_backend.py 、 #L3601 、 #L2446-L2510
- draft 的 block forward（同为 TARGET_VERIFY）也走同一 runner，replay 时刷新非因果 SWA 的稀疏索引： ascend_dsv4_backend.py
```