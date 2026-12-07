# 相对 v00：完整 SDPA 实测优化史

v00 是指定的未改 NumPy FP64/BLAS 基线，不是 Python 标量实现。下表均为同批完整算子：对每例以 v00 中位延迟除以该版中位延迟，再取几何平均；“胜”指中位数更低的用例数。行间批次、核集或形状不同，**不能连乘或用两行之比作为某项优化的收益**。

| 阶段与主要变化 | 范围 | 对 v00 | 胜 | 证据 |
|---|---|---:|---:|---|
| v01：原地复用 scores，减少临时数组 | 1 线程短测 | 1.566× | 11/11 | [记录](../archive/sdpa/results/v01-1t-paired-short.json) |
| v02：查询分块试验 | 1 线程短测 | 1.591× | 11/11 | [记录](../archive/sdpa/results/v02-1t-paired-short.json) |
| v03：提前裁掉因果不可见键尾 | 1 线程短测 | 1.656× | 6/6 | [记录](../archive/sdpa/results/v03-1t-reference-short.json) |
| v04：先累积加权 V，最后归一化 | 1 线程短测 | 1.689× | 11/11 | [记录](../archive/sdpa/results/v04-1t-paired-short.json) |
| NumPy 分支 ac1b499：在线 Softmax、前移缩放、减少掩码遍历等累积效果 | 1 线程全套 | 2.043× | 40/40 | [记录](../archive/sdpa/results/v0-ac1b499-1t-paired-full.json) |
| 63413a5：AVX2 打包点积、在线 Softmax/PV 融合、重复布尔掩码压缩 | 固定单 P | 3.310× | 40/40 | [报告](../archive/sdpa/results/qk12-repeat-full-1t.md)；同场对直接父版 v04 为 2.093× |
| 20 核 CV 对照 → 四查询、共享 V 稠密版 | 同批 47 例 | 3.514× → 3.654× | 各 44/47 | [记录](../archive/sdpa/results/dense4q-full-cv20.json)；两者直接比较 1.040× |
| R1：整批一次进 C++，一般形状分块计算 | 20 核原 45 例 | 6.475× | 45/45 | [记录](../archive/sdpa/results/native-batch-full-r1.json) |
| R2：手写点积支持一般 D/Dv 与尾块 | 同口径，另一批 | 8.203× | 43/45 | [记录](../archive/sdpa/results/dynamic4-full-r2.json) |
| R4：在 R3 偏置准备/安全跳算基础上，加短查询分键、因果调度、宽 D 面板复用 | 20 核原 45 例，取 R5 同场的 R4 对照列 | 9.701× | 45/45 | [记录](../archive/sdpa/results/r5-public-full.json) |
| R5：工作区复用、真实行/键尾、稀疏精确跳算 | 同场原 45 例 | 10.773× | 45/45 | [记录](../archive/sdpa/results/r5-public-full.json) |
| R5 panels：短多头面板调度 | 20 核原 45 例 | 11.067× | 45/45 | [记录](../archive/sdpa/results/r5panels-public-full.json) |
| R5 windows：只计算验证过的可见窗口 | 20 核原 45 例 | 9.914× | 45/45 | [记录](../archive/sdpa/results/r5windows-public-full.json)；非全局替代方案 |
| 第一版分流入口 07ecf9 | 20 核原 45 例 | 11.275× | 45/45 | [记录](../archive/sdpa/results/native-final-public.json) |
| 93958a：小稠密单头串行等修正 | 20 核原 45 例 | 10.141× | 44/45 | [记录](../archive/sdpa/results/promoted-final-public.json)；保留慢例 |
| c15564：长键 decode 分片归并、微型多头 Q/K/V 复用；晋级前 | 20 核原 45 例 | 11.572× | 45/45 | [候选记录](../archive/sdpa/results/close-fresh-full.json) |
| **c15564：原字节晋级，正式入口独立复验** | **20 核原 45 例** | **12.361×** | **45/45** | [正式记录](../archive/sdpa/results/release-c155-public.json)；同场对冻结 CV 为 3.856× |
| 同一 c15564：二方严格逐轮交替 | 20 核代表 8 例 | 5.446× | 8/8 | [记录](../archive/sdpa/results/release-c155-pair8.json)；不同用例集，不替代原 45 例 |

正式版另有 4 个掩码专项对 v00 **11.252×（4/4）**、3 个新形状 **5.049×（3/3）**；三组合计 52/52 正确，未把专项混进原 45 例。R3 的[直接消融](../archive/sdpa/results/native-r3-full.json)是对 R2（原 45 例 1.174×），不是对 v00；不将其与 R2 的跨批倍率相乘。两层 Winograd、SLEEF、单核端口百分比和孤立掩码测速也不作为最终算子的独立 v00 倍率。
