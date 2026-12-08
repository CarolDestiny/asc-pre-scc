# CPU SDPA

[`1/`](1/) 是冻结用的算子源码目录。[`candidate.py`](1/candidate.py) 提供 `sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None)`，[`baseline.py`](1/baseline.py) 是未改动的参考实现。默认只需要 Python 和 NumPy；Windows x64 的 AVX2/P/E 加速可按需构建。

## 完整 SDPA 相对 v00 的实测加速

在 i9-14900HX 上，冻结版使用 20 核（8P＋12E），在原始 45 例中全部快于未改动的 NumPy FP64/BLAS 基线 v00，几何平均加速 **12.361×**。表中倍率先按用例计算「v00 中位时延 ÷ 该版中位时延」，再取几何平均；胜出数按用例中位数统计，不是逐轮胜率。不同核集、批次和用例组的倍率不能连乘。

| 版本 | 主要优化 | 对 v00 | 胜出 / 测试范围 |
|---|---|---:|---|
| v01 | 原地复用分数数组 | 1.566× | 11/11，单线程短测 |
| v02 | 按查询分块 | 1.591× | 11/11，单线程短测 |
| v03 | 提前裁剪因果不可见的键尾 | 1.656× | 6/6，单线程短测 |
| v04 | 先累积加权 V，最后归一化 | 1.689× | 11/11，单线程短测 |
| NumPy 在线分块版 | 在线 Softmax、前移缩放、减少掩码遍历 | 2.043× | 40/40，单线程 |
| `63413a5` | AVX2 打包点积，融合 Softmax 与乘 V，压缩重复布尔掩码 | 3.310× | 40/40，固定单 P 核 |
| 四查询共享 V 版 | 稠密路径以 `4Q × 8K` 做点积，四行复用 V | 3.654× | 44/47，20 核 |
| R1 | 整批一次进入 C++，一般形状分块计算 | 6.475× | 45/45，20 核 |
| R2 | 手写融合点积支持一般 `D/Dv` 和尾块 | 8.203× | 43/45，20 核 |
| R4 | 在 R3 掩码优化基础上，增加短查询分键、因果调度及宽 D 面板复用 | 9.701× | 45/45，20 核 |
| R5 | 复用工作区，处理真实行尾和键尾，跳过不可见区域 | 10.773× | 45/45，20 核 |
| R5 panels / windows | 分别优化短多头面板和已验证的可见窗口 | 11.067× / 9.914× | 各 45/45，20 核 |
| **冻结版 `c15564`** | 按形状分流，优化小单头、长键 decode 和微型多头 | **12.361×** | **45/45，20 核正式复验** |

12.361× 是从 v00 到冻结版的累计收益；同场对已优化的冻结 CV 是 **3.856×**。详见[各阶段测速记录与直接对照](docs/speedups-vs-v00.md)及[最终逐轮原始数据](archive/sdpa/results/release-c155-public.json)。

## 一键复现冻结版（Windows x64）

在仓库根目录运行（i9-14900HX 工作站，CPU 0–19，另外四核留空；预建 AVX2/FMA DLL，无须管理员权限或 VTune）：

```powershell
.\reproduce.cmd
```

环境准备仅做一次：根目录 `.venv` 应为 CPython 3.12 x64，安装 Windows NumPy 2.5.5（ILP64 OpenBLAS）。例如 `py -3.12 -m venv .venv` 后执行 `.\.venv\Scripts\python.exe -m pip install numpy==2.5.5`。也可将 `SDPA_PYTHON` 指向已装此环境的 Python 绝对路径。仓库/交付资产内须有 [manifest](archive/sdpa/results/release-c155-pmu-20261207-221435/manifest.json) 所列 `1/` 下四个 DLL 与五个 Python 文件，以及未改动的基线；缺文件或指纹不符直接失败，不重编、不降级。

入口先核对冻结哈希、运行正确性门禁、实测入口 `native_batch_final.dll:sdpa_batch`，再在同一进程里比较原始 v00 与正式版。默认 8 个代表用例，每例 2 轮预热、8 轮正式，双方逐轮交替先后；同轮共用输入，每轮新种子，独立 FP64 检查在计时外。输出 `repro-results/pair-<时间>.json`，包含原始时延、逐例中位数、误差、顺序及环境。可用 `--out 新文件.json` 指定位置，已有结果不会被覆盖。加 `--full` 运行 52 例（含大内存压力项，需空闲机器）。[默认 8 例验证记录](archive/sdpa/results/release-c155-pair8.json)。这是本项目复现入口，非官方 `sdpa_bench`，也不是原 52 例四方实验的重放。

历史脚本 `1/bench.cmd` 默认测 `qk12_pe_cv`，裸调用 `candidate.sdpa()` 默认走 NumPy；两者都不是上述冻结版复现命令。

- [最小目录、构建与复测](docs/freeze.md)
- [从 Python 路由到 AVX2 和 20 核 P/E 的源码解析](docs/sdpa-source.md)
- [实验与调优归档](archive/sdpa/README.md) · [手写优化记录](archive/sdpa/try.md) · [最终 CV 验收](archive/sdpa/results/pe20-cv-acceptance-final.md)

## 第二题：UnifoLM-WMA 推理优化（选做）

[q2-wma/](q2-wma/) 是 Unitree UnifoLM-WMA-0 Dual 的推理优化实验。剖析显示瓶颈在线性层而非注意力：时间 Transformer 里 `addmm` 加 `mm` 约占模块 CUDA 时间 80%，16 帧帧间注意力只有 12.5 ms。因此只把空间和时间 Transformer 前馈层的 66 个线性层改为 BF16 矩阵乘，权重副本单独保存，中间结果立即回到 FP32；其余运算、采样步数、模型输入和官方 launcher 均未改动。

在 A100 PCIe 40GB 上对 G1 打包相机四例与 Z1 双臂堆箱一例做了原版/优化版对照：五例输出帧数完整，PSNR 均高于 25 dB 门槛，官方 launcher 的 `real` 合计从 4,541.458 秒降到 3,657.630 秒，降幅 **19.46%**（1.242×）。优化有质量代价，最低优化版 PSNR 为 27.359 dB，距门槛 2.36 dB；其余 15 例未测，不据此声称整套通过。

[报告](q2-wma/report.md) · [脚本与证据说明](q2-wma/README.md)
