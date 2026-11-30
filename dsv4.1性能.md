这是 issue 而不是代码 PR：它是 DeepSeek-V4.1-Flash 在昇腾 NPU 上支持的 总追踪（tracking/umbrella）issue ，勾选表示对应 PR 已合入，未勾选表示还在实现/评审/NPU 验证中。

链接： sglang#52574

## 一、核心前提：A5 与 A3 的 KV 格式不同
两代硬件共用同一套 pool 家族，但每个 KV 槽位的存储格式完全不同，这是整个 issue 的技术主线：

KV 侧	A5（Ascend 950，arch35）	A3（Ascend 910C，arch22）
Window / SWA pool	MXFP8 g32，544 B/token	BF16
压缩池（C1/C2）	MXFP4 g16，320 B/token	BF16
Indexer K（V4.1）	FP4 E2M1 打包 + E8M0 g32 缩放，68 B/token	BF16，无 scale buffer
Ratio-2 ring state	FP32	FP32

脚注给出的量化语义：

- MXFP8 g32 = FP8 E4M3 数据 + 每 32 个值一个 BF16 scale；融合的`kv_compress_epilog_v2` 会把整行（含 RoPE 维）一起量化，因此没有单独的 BF16 RoPE 尾巴。
- MXFP4 g16 = FP4 E2M1 打包（一字节两值，uint8 存）+ 每 16 个值一个 BF16 scale。
- Indexer K = ratio-1 和 ratio-2 两个 indexer 共用同一种行格式；布局由"生成侧"决定而非 pool 侧，indexer Q 的 descale 也是 E8M0 g32。
- Ring state ：A5 在融合 compressor epilog 里直接写出；A3 用 FP32（按 attention-TP padding 开的），量化和 scatter 是分开的两步。
简单说：A5 全面走低比特量化（省显存/带宽），A3 保持 BF16，所以同一份代码要按 arch 分支处理布局与 scale。

## 二、五大板块与进度
1. 基础支持（已完成）

- A5 W4A8C4（含 ACL graph + Prefix Cache + Chunked Prefill + DSpark 静态模式）： #47660
- A3 W8A8 + DSpark： #50205
- A3/A5 部署文档与 Cookbook： #50985
2. 增强特性（部分完成）

- PD 分离：统一 QLI/QSLI 的 KV 布局为"数据与 scale 分离"，A5 上共享 index KV： #53222 ✅
- L2 HiCache（host offload）： #53204 ✅
- Engram 权重卸载到单机 host 池，省约 200GB 显存（arch35）： #52723 ✅
- prefill 图中捕获 low-ratio sources 与 attention（可断点分段图）： #52427 ✅
- Context Parallelism (CP)、Pipeline Parallelism (PP)、DSpark compact ragged-verify 模式：尚未完成
3. 性能优化（全部未开始） 算子融合、多流、prefill Mega-MoE；encoder/decoder 的 Bounded Replay；删除 ascend-dsv4-backend 中的 host sync。

4. Bug 修复（已完成） DSV4PoolConfigurator 的 device 显存分配 bug，让 V4 pool 预算与物理分配对齐： #52991

5. Kernel（sgl-kernel-npu，全部已完成）

- 迁移 CANNBot-DSL 算子：indexer prologue、QLI/QSLI、mixed-quant sparse MLA 及其 metadata 变体： #964
- 给 7 个 DSV4.1 DSL 公共 API 加`_dsl` 后缀（重命名）： #1012
- arch35 第三方算子`compressor_v2` 、`kv_compress_epilog_v2` 、mHC： #1041
- `div_argmax` 采样算子（行内`(x/divisor).argmax` ，arch35）： #1055
- Indexer：A5 QSLI 支持分页 FP4 key 与 scale 分离： #1093
## 三、一句话总结
功能主干（A5 W4A8C4 / A3 W8A8、PD 分离、HiCache、Engram 卸载、文档、算子迁移）已经落地； 剩余工作集中在并行策略（CP/PP）、DSpark 的 ragged-verify 模式，以及整体性能优化（融合、多流、Mega-MoE、去 host sync） 。