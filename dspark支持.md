Welcome to the ascend-sglang wiki!
NPU 侧没有单独的 accept 图：target verify 本身按固定形状捕获成一张 ACL graph（`torch.npu.NPUGraph` ），greedy accept 通过`DsparkVerifyEpilogue` 注册进`model_runner.capture_tail_hooks` ，在捕获时作为 model forward 的 tail 一起录进 同一张图 。

## 1. verify 入图
- 所有 spec 解码的 target verify 都复用 decode graph runner，`capture_forward_mode` 直接设为`TARGET_VERIFY` ，`captured_req_width = verify_num_draft_tokens` ： decode_cuda_graph_runner.py
- NPU 后端对每个 shape 用`torch.npu.graph(graph, ...)` 捕获一次，replay 前把 live 输入拷进图内静态 buffer： npu_cudagraph_backend.py 、 prepare_replay
- `ModelRunner` 把`TARGET_VERIFY` 视为可走图模式，直接进`decode_cuda_graph_runner.execute()` ： model_runner.py
- DSV4.1 在 NPU 上被强制要求 static verify：request-major 矩形`bs × stride` 布局，禁止 COMPACT / CAP_ACCEPT： ascend_dsv4_backend.py
- replay 时 NPU 后端刷新 verify 形状的元数据：`_build_dsv4_graph_replay_ctx` 、`_refresh_graph_verify_rows` 、`_refresh_graph_dsv41_verify_1d` 、低比例 page table / positions_cmp_padding、DP idle 时`_clear_graph_dsv41_verify_metadata` ： ascend_dsv4_backend.py 、 #L3601 、 #L2446-L2510
- draft 的 block forward（同为 TARGET_VERIFY）也走同一 runner，replay 时刷新非因果 SWA 的稀疏索引： ascend_dsv4_backend.py
## 2. accept 入图
1. 构造与注册 ：`DsparkVerifyEpilogue` 的创建条件包含`_is_npu` （static 模式 + V4.1 target + MoE draft），随后把`capture_hook` 挂到 target runner： dspark_worker_v2.py
2. 捕获位置 ：decode runner 的`run_once` 在`forward(...)` 之后、图返回之前遍历`capture_tail_hooks` ，所以 NPU 捕获时 accept 区间被录进 NPUGraph： decode_cuda_graph_runner.py
3. static 分支 ：`capture_hook` 在 static 模式走`_static_epilogue` →`run_static` ： dspark_verify.py 、 #L741-L820
   
   - `_accept_static_greedy` ：`AcceptGreedy` （NPU 上走 torch 参考实现）+`build_accept_outs` ，把`correct_len/bonus/cap_trim_lens/commit_lens/new_seq_lens/out_tokens` 写进持久静态 buffer： dspark_verify.py 、 buffer 定义
   - 图内副作用：engram history commit（有 hasher 时）、FutureMap relay scatter、`folds_static_commit` 时 draft KV 的`inject_target_hidden` ；NPU DSV4 pool 提供`set_swa_key_buffer_radix_fused_norm_rope` ，因此 draft KV 写入也能留在图内。若不 fold，则 replay 后图外`commit_hidden` 补写： dspark_worker_v2.py 、 npu dsv4_memory_pool.py
4. 每步不重录，只改 gate/长度 ：replay 前 host 侧调用`begin_static_step(bs, armed)` ，写`verify_lens_buf` 和`inject_gate_buf` ： dspark_verify.py
   
   - padded 行`verify_lens=0` → 不写 KV；
   - 采样 / grammar / 非全 greedy 的步`fold_eligible=False` →`gate=0` ，图内 accept 照跑但副作用关闭，调用方改用 eager accept： dspark_worker_v2.py
5. replay 后直接读 ：`folded_accept=True` 时`accept_and_finalize` 只做`read_accept(bs)` ，无 D2H 同步： dspark_verify.py 、 #L962-L976