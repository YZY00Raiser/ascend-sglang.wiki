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











## 1. 贪婪/随机如何判定
- 服务层把`temperature=0` 归一化为`temperature=1.0, top_k=1` （ sampling_params.py ）。
- 批级的`is_all_greedy / is_any_greedy` 由该批`top_k` 的最小/最大值决定（ sampler_params.py ）。
- DSPARK 草稿侧逐行贪婪掩码是`greedy_mask = top_ks <= 1` ，并把贪婪行的`step_temperature` 置 0（ dspark_draft.py ）。
因此：`temperature=0` （或`top_k=1` ）走贪婪；`temperature>0` 走随机采样。同一 batch 可以混排（逐行`greedy_mask` ）。

## 2. 草稿端：Markov head 的贪婪与随机
每个草稿步计算`base_logits + W2·embed(prev_token)` ，再按行选择 token：

	贪婪行（T=0）	随机行（T>0）
选择规则	对 round 到 step dtype 后的 logits 取 argmax	Gumbel-max：argmax(logit/T - log(E))，E=-log(1-U)
随机源	无	Philox 计数器流，key=seed ^ 常量，按 (token, row, step, offset) 生成，跨 TP rank 一致
step logits	不保留	保留为草稿分布 q，供拒绝采样

核心在 markov_sample.py （`_select_block` ：`temperature == 0` 走 argmax，否则叠加 Gumbel 噪声），逐步循环在 dspark_draft.py 。注意草稿只使用 temperature 和“是否 top_k=1”，不使用 top-p/top-k 截断。

NPU 分派：

- `MarkovSampleStep.execute` ：加速器张量先走`triton()` ，NPU 上再转到`sgl_kernel_npu.operators.sample.markov_sample_step_triton` ；CPU 走 torch 参考实现（ markov_sample.py ）。
- 单行、且不保留 logits 的纯贪婪快路径`MarkovGreedyStep` ：NPU 用`markov_greedy_step_triton` （原生投影 + dtype 舍入的 add + argmax，数值上与 torch 参考一致）（ dspark_draft_model.py ）。
- 草稿采样器折叠进 draft graph 时，同样由 graph 尾部调用上述策略（ dspark_draft_sampler.py ）。
此外有环境变量`SGLANG_DSPARK_USE_GREEDY_DRAFT` ：让所有请求（包括随机请求）的草稿都做 argmax，接受时把草稿分布当作 one-hot，吞吐更高但高温度下接受率下降（ environ.py 、 dspark_verify.py ）。

## 3. 验证/接受端
目标模型对验证窗口`[anchor | draft...]` 输出 logits 后，`accept_draft_tokens` 分三条路（ dspark_verify.py ）：

- 全贪婪（`is_all_greedy` ）：`AcceptGreedy`
  - 目标预测`target_predict = argmax(target_logits)` 。NPU 上`sampling_argmax` 在形状命中时走`sgl_kernel_npu.operators.sample.row_argmax` ，否则回退`torch.argmax` 。
  - 从前往后比较草稿 token 与`target_predict` ，连续相等的个数即接受长度；第一个不匹配位置的目标 argmax 即 bonus token（ dflash.py 、 dspark_accept.py ）。
- 随机采样：`AcceptSampling`
  - 目标分布`p` ：`softmax(logits/T)` ，再按 top-k/top-p/min-p 截断重归一（ dflash_utils.py ）；NPU 上 top-k/top-p 重归一可走`torch_npu.npu_top_k_top_p` 。
  - 草稿分布`q` ：保留的 step logits 做`softmax(logits/T)` ；贪婪草稿则为 one-hot。
  - 执行链式拒绝采样`chain_speculative_sampling` ：NPU 版本从`sgl_kernel_npu.operators.speculative` 导入（ dspark_accept.py 、 verify_sampling.py ）。有一个 NPU 约定：uniform 样本宽度用`candidates.shape[1]` （gamma+1），而 CUDA 用`gamma` （ dspark_accept.py ）。
- 混合批：同时算贪婪与采样结果，再按`greedy_mask` 逐行选（`SelectMixedAccept` ）。
最后的`FinalizeAcceptLens` 、`BuildOutTokens` 在 NPU 上走`build_out_tokens_triton` ；由于该原生算子会保留被拒绝的草稿 token，代码额外把`column > correct_len` 的位置清零（ dspark_verify_window.py ）。

## 4. NPU 路径的边界与限制
- `inputs_on_cuda` 实际按“加速器张量”分派：NPU 构建下`torch_npu.contrib.transfer_to_npu` 让`.is_cuda` 为 True，再由`_is_npu` 转到`sgl_kernel_npu` ；CPU 单测走 torch 参考路径（ dispatch.py 、 test_dspark_npu_dispatch.py ）。
- 验证图中折叠的 accept 只支持贪婪：`fold_eligible` 要求`sampling_info is None or is_all_greedy` （ dspark_worker_v2.py ）；随机批走 eager accept。
- 独立 sampling-accept graph、block-wise rejection 仅 CUDA；sharded accept 仅 HIP；block verification 启动时就被限制为 CUDA（ dspark_worker_v2.py 、 speculative_hook.py ）。
- 接受结果会按`SpecTpSyncSite.DSPARK_ACCEPT_GREEDY` /`DSPARK_ACCEPT_SAMPLE` 做 TP 同步，保证各 rank 提交一致（ dspark_verify.py ）。