# SDPA 冻结准备

整理基点为 `main` 的 `91d1bed`。冻结范围包括公开 `candidate.sdpa`、默认 NumPy 路径、Windows 可选 AVX2/P/E 路径、构建说明和已有验收数据。当前是冻结准备阶段。

## 目录索引

| 位置 | 用途 |
| --- | --- |
| [`1/candidate.py`](../1/candidate.py)、[`1/_numpy_sdpa.py`](../1/_numpy_sdpa.py) | 公开入口、模式选择、默认 NumPy 实现 |
| [`1/_sleef_exp.py`](../1/_sleef_exp.py)、[`1/_streaming_mask.py`](../1/_streaming_mask.py) | 默认在线路径的可选 DLL 接口 |
| [`1/fused.cpp`](../1/fused.cpp) | 串行 AVX2 点积、在线 Softmax 和 V 累加 |
| [`1/pe.cpp`](../1/pe.cpp)、[`1/pe_pool.hpp`](../1/pe_pool.hpp)、[`1/pe_*.inc`](../1/pe_queries.inc) | Windows P/E 入口、核心拓扑和查询、键、头、二维块切分 |
| [`1/build_pe_tiles.py`](../1/build_pe_tiles.py)、[`1/controls/`](../1/controls/) | 构建 CV DLL 并复用历史条件变量派发器 |
| [`1/baseline.py`](../1/baseline.py)、[`1/native/`](../1/native/) | 原始参考实现；默认在线路径的可选辅助 DLL 源码 |
| [`1/bench.cmd`](../1/bench.cmd)、[`1/bench_sdpa.py`](../1/bench_sdpa.py) | 简短启动命令与通用配对基准 |
| [`archive/sdpa/`](../archive/sdpa/) | 专项基准、测试、分析笔记与原始结果 |
| [`archive/sdpa/run.py`](../archive/sdpa/run.py) | 在临时目录中还原旧基准所用的文件布局 |
| [`archive/sdpa/try.md`](../archive/sdpa/try.md)、[`v09-qk-flow.md`](../archive/sdpa/v09-qk-flow.md) | 手写优化记录和 v09 数学推导 |

依赖由 [pyproject.toml](../1/pyproject.toml) 和 [uv.lock](../1/uv.lock) 记录，本机验证用 Python 3.12.14、NumPy 2.5.5、MinGW-w64 GCC 16.2.0。新虚拟环境放在工作区根目录，旧虚拟环境、IDE 配置和原 DLL 保存在本机 `local-archive/freeze-local/`。已有结果保留原始字节。

## 构建与验收

以下命令从仓库根目录运行。用 `1/uv.lock` 在工作区根目录创建虚拟环境：

```powershell
$env:UV_PROJECT_ENVIRONMENT = Join-Path (Get-Location) '.venv'; uv sync --project 1 --locked --no-install-project
```

默认 NumPy 入口不依赖 DLL。辅助 DLL 构建到 `1/` 后，在线路径在适用时自动使用。[SLEEF 构建](../archive/sdpa/experiments/sleef-exp.md) · [掩码校验 DLL 构建](../archive/sdpa/experiments/streaming-mask.md)

从仓库根目录运行 `.\1\bench.cmd`（在 `work/1/` 中是 `.\bench.cmd`）。默认跑 `mask_none`，用 1 个 BLAS 线程配对比较 v00 和候选版。可用 `--list-cases` 列出用例、`--case` 选择用例、`--threads` 设置线程数。`--help` 显示中文帮助。两版各预热 2 次、计时 7 次，结果直接显示在终端。

```powershell
.\1\bench.cmd --case shape_short64 --case large_rect_additive_causal
```

用 `--shape B H Lq Lk D Dv` 创建自定义用例。`--mask` 选择掩码，`--causal` 叠加因果条件，`--scale` 指定缩放，`--zero-fraction` 指定 Q/K/V 置零概率，`--strided` 生成末维步长为 2 的输入。默认无掩码、非因果、连续输入，缩放为 `1/√D`。用 `--list-cases` 可以预览自定义配置的内存估算。原生实现模式仍由 `SDPA_KERNEL` 选择。

```powershell
.\1\bench.cmd --shape 1 2 64 96 32 16 --mask additive --causal
```

`bench.cmd` 默认选择 `qk12_pe_cv`。Windows x64、AVX2/FMA 下，此模式使用 `1/fused_tiles.dll`，串行原生回退使用 `1/fused_avx2.dll`。如需测默认 NumPy 实现，在 PowerShell 中设置 `$env:SDPA_KERNEL = 'numpy'`。`--threads` 控制 BLAS 线程数，P/E 池按拓扑调度。

```powershell
g++ -std=c++17 -O3 -mavx2 -mfma -shared -static-libgcc -static-libstdc++ 1/fused.cpp -o 1/fused_avx2.dll
```

```powershell
g++ -std=c++20 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes 1/pe.cpp -o 1/fused_pe.dll
```

```powershell
.\.venv\Scripts\python.exe -B 1/build_pe_tiles.py
```

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py test_pe.py -v
```

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py bench_pe_cv_acceptance.py smoke
```

`test_pe.py` 检查原子池的公开路径。CV 验收用 CPU0–19，固定 CPU2 做单 P 对照，并要求 `fused_avx2.dll` 与历史冻结对照的 SHA-256 相符。本次独立重建的 `fused_tiles.dll` 通过导出接口核对及 4 组 CV 短测。重建二进制和归档 DLL 的 SHA-256 不同，归档结果对应下表所列二进制。使用不同的输出名复跑。`full` 会覆盖 40 项通用用例和 6 项专项用例，包含较大输入。[最终验收报告](../archive/sdpa/results/pe20-cv-acceptance-final.md) · [逐轮记录及哈希](../archive/sdpa/results/pe20-cv-acceptance-final.json)

| 冻结对照 | SHA-256 |
| --- | --- |
| `baseline.py` | `e0cb177b7add1053a5b02a3769d6c2548d3c20c8be3e83ca30956ee051183f04` |
| `baseline-1t-full.json` | `b523ed102210cb58fb5462f9d1e4db85d91d2c4cbc339dcfc423eb194fc280ad` |
| `baseline-20t-full.json` | `202f1d87f6cf7200e6009182c81545211c1abe0daa6d49c6d02a7308052a7f40` |
| CV 验收用 `fused_avx2.dll` | `9cc9422c0928f1c076287842a19cb415a06e833ecc6af66f26549431538c7d89` |
| CV 验收用 `fused_tiles.dll` | `c4e322d00e7b66f3c240da235fa734c7ac7f2bcf3f4867135e17dae43eab8a3e` |

## 历史版本复现

- `ac1b499` 是合并前的 NumPy 生产版本。`8684a5d` 仍使用同一份 `candidate.py`，并带有 v09 精确因果试验脚本。`bench_core_type.py`、`bench_qk_blocks.py` 等本地脚本也依赖这份旧 Python 文件及相应的可选 DLL，脚本和结果当前留在工作区。
- `831b883` 归档两层 Winograd 的 v09 内核和单线程短测。`63413a5` 提供 `qk12_repeat` 单 P 冻结对照，`26367aa` 添加 20 核 P/E 路径。部分诊断脚本依赖对应时期的源码文本来打插桩，对照应使用记录中的提交、输入和二进制哈希。
- 对外加速比按同一次运行的 v00 中位耗时除以候选中位耗时。CV 验收专项表使用冻结单 P 和同内核单 P 两个对照，其中逐轮比值的中位数属于该报告自己的口径。[v00 单线程归档](../archive/sdpa/results/baseline-1t-full.json) · [v00 20 线程归档](../archive/sdpa/results/baseline-20t-full.json)

源码阅读从[公开入口与路由](sdpa-source.md#公开入口与路由)开始。
