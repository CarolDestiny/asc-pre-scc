# CPU SDPA

[`1/`](1/) 是冻结用的算子源码目录。[`candidate.py`](1/candidate.py) 提供 `sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None)`，[`baseline.py`](1/baseline.py) 是未改动的参考实现。默认只需要 Python 和 NumPy；Windows x64 的 AVX2/P/E 加速可按需构建。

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
