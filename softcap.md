## 完整调用链（从服务启动到 TypeError）

### A. 测试进程打开 decode 服务子进程

```
test_npu_deepseek_v4_flash_..._20ms.py:291  setUpClass
└─ test_npu_multi_node_utils.py:1173        launch_pd_separation_node
   └─ test_utils.py                          popen_launch_server(
        "sglang serve --model-path ... --tp-size 16
         --speculative-algorithm DSPARK
         --speculative-num-draft-tokens 6
         --speculative-dspark-block-size 5 ...")
```

`--speculative-*` 来自 [[测试文件 L100-L113](file:///D:/huigui2/test/registered/npu/performance/deepseek_v4_flash/test_npu_deepseek_v4_flash_w8a8_1p1d_16p_in128k_out1k_prefix90_20ms.py#L100-L113)](file:///d:/huigui2/test/registered/npu/performance/deepseek_v4_flash/test_npu_deepseek_v4_flash_w8a8_1p1d_16p_in128k_out1k_prefix90_20ms.py#L100-L113)，它决定了后面一定会构造 DSpark draft worker，并做 draft 图捕获。

### B. decode 进程内：Scheduler 初始化

```
scheduler.py:640    Scheduler.__init__
├─ :1204             init_model_worker()      // 建 target worker + DSpark draft worker
└─ :1198             init_all_cuda_graphs()
```

`init_all_cuda_graphs` 先做 target 的图捕获，再做 draft 的图捕获。

### C. 图捕获链（target 成功，draft 失败）

```
scheduler.py:1198                 init_all_cuda_graphs
└─ dspark_worker_v2.py:724        DsparkWorkerV2.init_cuda_graphs
   └─ tp_worker.py:436            TpModelWorker.init_cuda_graphs
      └─ model_runner.py:1321     ModelRunner.init_cuda_graphs
         └─ cuda_graph_setup.py:411  capture_cuda_graphs
            └─ cuda_graph_setup.py:759  capture_decode_graph
               │  role = "draft"（is_draft_worker）
               │  capture_name = "draft verify"（spec_algorithm.is_speculative()）
               │  → 日志 "Capture draft verify NPU graph begin"（02:54:47）
               └─ :864  GraphRunnerCls(model_runner)      // 构造即开始捕获
                  └─ decode_cuda_graph_runner.py:313  __init__
                     └─ :1315  capture()
                        └─ :1354  _capture()
                           └─ :1410  _capture_one_stream()
                              └─ :1467  capture_one_shape()
                                 └─ :1601  self.backend.capture_one(shape_key, run_once, ...)
                                    └─ npu_cudagraph_backend.py:409  capture_one
                                       └─ :427  _capture_one
                                          └─ :441  forward_fn()  == run_once()
```

`run_once` 内部就是在执行一次真实的 draft 前向和尾部 hook（[[decode_cuda_graph_runner.py L1500-L1570](file:///D:/huigui2/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1500-L1570)](file:///d:/huigui2/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py#L1500-L1570)）：

```python
def run_once():
    ...
    out = forward(forward_batch.input_ids, forward_batch.positions, forward_batch, **kwargs)
    ...
    for capture_hook in self.model_runner.capture_tail_hooks:
        capture_hook(self, out, forward_batch, num_tokens)   # 第 1569-1570 行
```

这个 tail hook 就是 [[draft_worker_common.py L154-L165](file:///D:/huigui2/python/sglang/srt/speculative/draft_worker_common.py#L154-L165)](file:///d:/huigui2/python/sglang/srt/speculative/draft_worker_common.py#L154-L165)：

```python
def make_draft_sampler_capture_hook(draft_sampler):
    def capture_hook(runner, out, forward_batch, num_tokens):
        ...
        draft_sampler(out.hidden_states, forward_batch.input_ids)   # 第 163 行
    return capture_hook
```

**换言之，图捕获必须真正执行一次 DSpark 采样，因此启动阶段就会走到下面的采样链。**

### D. DSpark 采样链（#51298 改动点）

```
dspark_draft_sampler.py:186   __call__(hidden_states, input_ids)
└─ :198                       self._draft_strategy.run(..., stock=self._markov_block)
   └─ :227                   _markov_block(...)
      └─ :243                draft_markov_block(...)
         └─ dspark_draft.py:257   draft_markov_block
            └─ :284               for step in range(gamma):   // gamma=5
               └─ :196            _draft_step(...)
                  └─ :239         MarkovSampleStep.execute(
                                      base_logits=...,
                                      bias=..., temperatures=..., key=..., offset=...,
                                      step=..., step_dtype=...,
                                      logits_out=...,
                                      has_sampled_rows=...,
                                      softcap=markov_head.step_softcap,        # ← #51298 新增
                                      vocab_limit=markov_head.step_vocab_limit, # ← #51298 新增
                                      **sharded)
```

`softcap` / `vocab_limit` 定义在 [[dspark.py L194-L196](file:///D:/huigui2/python/sglang/srt/models/dspark.py#L194-L196)](file:///d:/huigui2/python/sglang/srt/models/dspark.py#L194-L196)，DeepSeek-V4 上均为 `None`，但关键字照样进入 kwargs。因为此处 `logits_out` 非空（要保留 step logits 给 acceptance estimator），不满足 [[dspark_draft.py L209-L215](file:///D:/huigui2/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L209-L215)](file:///d:/huigui2/python/sglang/srt/speculative/dspark_components/dspark_draft.py#L209-L215) 的单行全贪心旁路条件，所以必然走 sample 分发。

### E. 分发到 NPU 并失败

```
markov_sample.py:295   MarkovSampleStep.execute(cls, **kwargs)
└─ :296                if inputs_on_cuda(**kwargs):        # NPU 张量走 True 分支
   └─ :297             if _is_npu:                        # True
      └─ :298          from sgl_kernel_npu.operators.sample import markov_sample_step_triton
         └─ :300       return markov_sample_step_triton(**kwargs)
```

这一步调用会经过 [[dispatch.py L6-L13](file:///D:/huigui2/python/sglang/kernels/ops/speculative/dspark/dispatch.py#L6-L13)](file:///d:/huigui2/python/sglang/kernels/ops/speculative/dspark/dispatch.py#L6-L13)，第一个张量参数决定走设备融合内核分支。

而加载的 NPU 包装函数（#1070 之前的版本）签名是：

```python
def markov_sample_step_triton(
    *, base_logits, bias, temperatures, key, offset, step, step_dtype,
    vocab_start=0, gather=None, gather_logits=None, logits_out=None,
    has_sampled_rows=None, exp_noise=None, impl="auto",
):
```

kwargs 里其余键它都能接受，唯独新加的 `softcap` 没有对应形参，于是 Python 在参数绑定阶段抛错：

```
TypeError: markov_sample_step_triton() got an unexpected keyword argument 'softcap'
```

### F. 异常回传路径

```
capture_hook (draft_worker_common.py:163)
→ run_once (decode_cuda_graph_runner.py:1500)
→ npu_cudagraph_backend._capture_one (npu_cudagraph_backend.py:427)
→ capture_one (:409)
→ capture_one_shape (decode_cuda_graph_runner.py:1467)
→ _capture_one_stream (:1410)
→ _capture (:1354)
→ capture (:1315)
→ DecodeCudaGraphRunner.__init__ (:313)
→ GraphRunnerCls(model_runner) (cuda_graph_setup.py:864)
→ capture_decode_graph (:759)
→ capture_cuda_graphs (:411)
→ ModelRunner.init_cuda_graphs (model_runner.py:1321)
→ TpModelWorker.init_cuda_graphs (tp_worker.py:436)
→ DsparkWorkerV2.init_cuda_graphs (dspark_worker_v2.py:724)
→ Scheduler.init_all_cuda_graphs (scheduler.py:1198)
→ Scheduler.__init__ (scheduler.py:640)
→ 进程退出 → sigquit / kill_process_tree → 服务以 -9 结束
```

### G. 三个后端在此调用上的差异（一句话对照）

| 后端 | `execute` 的实际去向                                         | #51298 是否同步 | 结果      |
| ---- | ------------------------------------------------------------ | --------------- | --------- |
| CUDA | `cls.triton(**kwargs)` → [[签名 L344-L360 已含 softcap/vocab_limit](file:///D:/huigui2/python/sglang/kernels/ops/speculative/dspark/markov_sample.py#L344-L360)](file:///d:/huigui2/python/sglang/kernels/ops/speculative/dspark/markov_sample.py#L344-L360) | 是              | 正常      |
| CPU  | `cls.torch(**kwargs)` → [[签名 L432-L448 已含](file:///D:/huigui2/python/sglang/kernels/ops/speculative/dspark/markov_sample.py#L432-L448)](file:///d:/huigui2/python/sglang/kernels/ops/speculative/dspark/markov_sample.py#L432-L448) | 是              | 正常      |
| NPU  | 外部包 `sgl_kernel_npu.operators.sample.markov_sample_step_triton` | **否**          | TypeError |

这就是整个报错的完整代码调用逻辑：**启动参数选定了 DSPARK + decode 图捕获 → 捕获时必须跑一次 draft 前向 → 采样调用带上 #51298 新增的两个 kwarg → `execute` 把整个 kwargs 原样交给外部 NPU 包装函数 → 旧签名在参数绑定阶段直接失败。**