改前（NPU，`static_mode=True` ，target 不是 deepseek_v41，draft 不 fold）：

- `static_epilogue_supported = False` → 不构造`DsparkVerifyEpilogue` → 不注册`capture_hook` ；
- `fold_eligible` 要求 epilogue 非空 ，所以恒为 False；
- 每步 verify forward 之后，accept 只能走 eager：`accept_and_finalize(folded_accept=False)` ，在 host 上逐个 op 比较 logits/candidates、算 commit_lens，然后提交 KV → 每步多一批小 kernel，还要回读结果。

改后：

- `static_epilogue_supported = True` → epilogue 构造并挂`capture_hook` → 图捕获时把`_static_epilogue` /`run_static` （accept + bonus + seq_lens + 可折叠时的 KV/hidden commit）一起录进 verify 图；
- replay 时 verify 和 accept 一次完成，host 只读结果，`folded_accept=True` 。
所以它本质是一个 纯开关放行 ：epilogue 这套图内 accept 代码本来就有（CUDA、ROCm、v41-NPU 都在用），PR 只是打开了"普通 NPU 静态模式"这个组合，没有新增 kernel。