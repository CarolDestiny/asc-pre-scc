# SDPA 优化实验

`1/baseline.py` 保持不变，优化写在 `1/candidate.py`。[`bench_sdpa.py`](../../1/bench_sdpa.py) 是通用测试脚本，集成 12 个本地正确性用例和 40 组测速用例。输入按固定种子在计时外生成，无需数据文件。

从[冻结准备说明](../../docs/freeze.md)查构建、验收和历史实验位置，从[源码解析](../../docs/sdpa-source.md)沿 `sdpa` 入口读到 NumPy、AVX2 和 20 核 P/E 实现。

## 用例分组

- `core`（默认，20 组）：6 种掩码组合、8 组形状对照、3 组稀疏用例、3 组大样例。
- `stress`（20 组，按需运行）：下表为代表用例；完整形状、掩码和内存估算由 `--list-cases` 列出。
- `all`：两组合并。大用例耗时和内存开销较高，建议先逐组运行。

| 压力类别 | 代表形状或设置 | 单个 `float64` 分数矩阵 |
| --- | --- | ---: |
| 大形状掩码对照（6 组） | `B=2, H=16, 2048×2048`；无/布尔/加性 × 因果开关 | 1 GiB |
| 大批次与多头 | `B=32, H=4, 1024×1024`；`B=1, H=32, 2048×2048` | 各 1 GiB |
| 长序列 | `4096×4096, H=8`；`8192×8192, H=2` | 各 1 GiB |
| 大批次、多头与大矩阵叠加 | `B=4, H=32, 1536×1536`，因果掩码 | 2.25 GiB |
| 非方形 | `256×8192` 与 `8192×256`，同 `B=2, H=16, D=128, Dv=64` | 各 512 MiB |
| 宽向量及非连续布局 | `D=Dv=128`，比较连续输入与末维步长为 2 的输入 | 各 512 MiB |
| 稀疏性 | 同形状对比稠密输入、块状/随机掩码、约 90% Q/K/V 元素为零。两种稀疏掩码每行允许 32 个键 | 各 512 MiB |

ASC26 [官方初赛公告](https://www.asc-events.net/StudentChallenge/ASC26/static/ASC26_Preliminary_Round_Notification.pdf)的世界模型题以完整推理样本为评测输入，不是本地 CPU SDPA 的维度规范。压力组参考 [PyTorch SDPA 教程](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html)中的 `B=32`、`H=32` 和 [FlashAttention-2 §4.1](https://tridao.me/publications/flash2/flash2.pdf) 中的长序列与 `D=64/128`，按本机稠密基线的内存开销拆开取值。压力组不冒充 ASC 官方用例，也不改变选拔题范围。

## 运行

从仓库根目录运行。脚本由 `archive/sdpa/run.py` 在临时目录中还原旧布局，输出写回调用者指定的路径。环境和 DLL 构建见[冻结说明](../../docs/freeze.md)。

列出 40 组用例，不执行测速：

```powershell
.\1\bench.cmd --list-cases
```

以 1 线程配对比较原始基线与候选版；可重复传 `--case` 指定用例：

```powershell
.\1\bench.cmd --case mask_none --case large_rect_additive_causal
```

单独测 v00 的全量归档使用历史基准脚本。按归档中的源码版本复测；`91d1bed` 的通用脚本仍提供全量、线程和 JSON 参数。当前通用入口在每个用例前检查可用内存。最大的 `stress_all_large` 工作集估算约 10.9 GiB，另需给系统留余量。

## AVX2 融合实验

默认 `sdpa` 沿用当前分支的 NumPy 实现，按输入大小选择稠密或在线路径。在 Windows x64、AVX2 + FMA3 机器上，可使用 MinGW-w64 GCC 从仓库根目录编译可选内核。

```powershell
g++ -std=c++17 -O3 -mavx2 -mfma -shared -static-libgcc -static-libstdc++ 1/fused.cpp -o 1/fused_avx2.dll
```

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py bench_fused.py --output archive/sdpa/results/fused-local.json
```

脚本在相同输入上轮换测试以下 `SDPA_KERNEL` 路径，每组预热 2 轮，正式轮数等于模式数，每种路径在各计时位置出现一次。

| 模式 | 点积和累加方式 |
| --- | --- |
| `numpy` | NumPy 流式对照 |
| `direct` / `direct_skip` | 普通 `8×4` 点积，后者提前跳过对八个查询都不可见的四键组 |
| `direct16` / `direct16_skip` | 普通 `2×16` 点积，每行每 16 个键合并一次 Softmax 与 V，后者跳过对当前查询对全空的四键组 |
| `direct16_8chain` | 与 `direct16_skip` 使用相同剪枝；两行分别归一化，双行同时有效时按级计算八个向量的指数，单行有效时沿用四链 |
| `qk12` / `qk12_early` | 八链 Softmax 配合 12 个 QK 累加器。对四个键组均有效的查询对，将其中四条向量链按奇偶特征拆分并归并；`qk12_early` 额外提前广播下一维第一行的 Q |
| `qk12_mask32` | 与 `qk12_early` 相同的点积、Softmax 和 V；布尔掩码键步长为 1 字节时，一次读取 32 键并拆为八个四位掩码，其余布局走原路径 |
| `qk12_shared_v` | 使用 `qk12_mask32` 的点积与掩码；在两行都有可见键的 16 键块中，同一个 V 向量只加载并转换一次，分别乘以两行权重。[配对结果](results/qk12-shared-v-pcore.json) |
| `qk12_shared_round` | 在 `qk12_shared_v` 上，双行指数计算以一次偏置加法同时提供余数所需的整数和 `2ⁿ` 的指数域。保留乘法的独立舍入；非就近舍入设置沿用显式取整。 |
| `qk12_repeat` | 在 `qk12_shared_round` 基础上验证布尔掩码的重复行（周期 1–8，可跳过全空首行），按相同可见键打包 K/V。两序列长度均至少 512、掩码键维连续且至少 1/8 位置被屏蔽时尝试压缩；不匹配时回退。同次调用内共享广播掩码的头复用周期检测结果、可见键下标和各查询的因果前缀长度，各头分别打包自己的 K/V。完整调用配对测试可用 [`bench_repeat.py`](bench_repeat.py) 运行。[实测结果](results/qk12-repeat-final-pcore.json) |
| `winograd3` / `winograd3_early` | 三层 Winograd，每四个键更新一行；后者在各层尽早输出已完成的象限 |
| `winograd3_early16` | 提前重组后按行连续消费 16 个键，与 `direct16` 共用消费内核 |

也可在调用 `candidate.sdpa` 前将该环境变量设为所需模式。原生路径适用于 `D=Dv=64`、`Lq` 为 8 的倍数、因果裁剪后键数为 32 的倍数、无显式掩码或布尔掩码、Q/K/V 元素绝对值不超过 10 的输入。其余形状及加性掩码沿用 NumPy 路径。选用原生模式并命中适用输入时需先编译 DLL。

原生内核的外层块均为 8 个查询、32 个键。`direct` 使用普通点积，`winograd3` 使用三层 Strassen–Winograd 分解，叶子深度为 8。向量指数先做范围缩减，再用 12 次多项式近似；两种方式都以 `float64` 累加。V 累加器按四个通道读写，Winograd 中间乘积需要临时存储。端到端计时包含输入检查、K 打包及写回输出。各组原始计时见 [融合实验结果](results/fused-1t.json)。

[八链与四链配对结果](results/direct16-eight-chain-pcore.json)记录固定 P 核 CPU 2、每种输入各 60 轮的完整调用耗时。每轮用同一输入交替测试 `direct16_skip` 和 `direct16_8chain`，验证两者逐位一致，并与 `float64` 参考核对。

## P/E 多线程实验（可选）

本轮实测入口是 `SDPA_KERNEL=qk12_pe_cv`。它让 `candidate.sdpa` 通过 `fused_tiles.dll` 使用条件变量线程池，按输入形状选择查询对、键段或整头内核。在 Windows x64、MinGW-w64、AVX2/FMA 环境，从仓库根目录构建 CV 模式，再为当前 PowerShell 会话选择该模式。

```powershell
.\.venv\Scripts\python.exe -B 1/build_pe_tiles.py
```

```powershell
$env:SDPA_KERNEL = 'qk12_pe_cv'
```

未指定模式时仍使用 NumPy。`qk12_repeat` 提供原生单线程对照。原子线程池实验 `qk12_pe` 的独立 DLL 用以下命令构建。

```powershell
g++ -std=c++20 -O3 -mavx2 -mfma -mstackrealign -shared -pthread -static -Wno-ignored-attributes 1/pe.cpp -o 1/fused_pe.dll
```

首次使用时读取 Windows 核心和 L2 拓扑，最多调度 20 个物理核。本机默认 8P + 12E。CV 模式使用条件变量广播。在原子模式下，调用线程参与一个 P 核的计算，10 个一级任务槽对应另外 7 个 P 核和 3 个 E 簇长。每个簇长向同 L2 的另外 3 个 E 核分发子任务，簇内完成后向调用线程确认；结果直接写入各分片输出。任务指针和完成标志分别用原子量发布；前后两次调用不共享任务所有权。测量稳态调用，包含校验、打包和归并，不含首次建池。每个 P 核权重为 1，每个 E 核默认权重为 0.40。在 8P + 3 个四 E 簇下，重复掩码因果查询的压缩工作量达到 131,072 个双查询 × 16 键块时，计算使用 0.29，打包使用 0.40。该门槛是基于离散尺寸的经验选择。[初次逐核标定](results/pe20-query-weight-final.json) · [新面板方阵权重对照](results/pe20-panel-weights.json) · [矩形权重对照](results/pe20-panel-weights-rectangular.json)

在连续 FP32、`D=Dv=64`、`[-10,10]`、无掩码或布尔掩码的适用输入上，分别沿查询对、键段或整头分配。超出实验范围时回退，不改变广播、矩形因果和全屏蔽行语义。库不跨调用复用 Q/K/V。`PE_LAYOUT=contiguous` 用于对照簇内连续分配，默认簇内交错。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py test_pe.py -v
```

`qk12_pe` 默认构建使用 C++20 `atomic::wait` / `notify_one`。本机 2048² 周期布尔因果的 [20 核 60 轮同场结果](results/pe20-atomic-final.json) 为旧条件变量 2.917 ms、新原子槽 9.972 ms（完整调用中位数）。同一套槽位还可用编译选项 `-DPE_ADDRESS_WAIT` 单独比较 Windows `WaitOnAddress` / `WakeByAddressSingle`；[按地址等待对照](results/pe20-address-full.json) 中两版分别为 2.999 和 3.196 ms。

历史 24 核数据用于观察趋势，新旧调度器的提速在相同 20 核上比较。旧条件变量实现保存在 `1/controls/pe_pool_cv.hpp`，[时间线探针](experiments/profiling/probe_pe_broadcast.py) 在临时目录中针对这个对照构建时间线探针。

[第一轮 P/E 配对实测与 10× 验收](results/pe-round1.md)。用 `archive/sdpa/run.py bench_pe.py --pairs 24 --output <新文件>` 复测三组主用例与三组对照；用 `archive/sdpa/run.py experiments/profiling/probe_pe_layout.py --output <新文件>` 对比 P 核、单 E 簇和两种簇内布局。

公开 CV 入口的提交前验收包含 40 个 core/stress 用例、三类难例各两种规模，以及各组中位数、P95 和实际路由。[最终逐项验收报告](results/pe20-cv-acceptance-final.md) · [最终逐轮记录](results/pe20-cv-acceptance-final.json) · [优化取舍与单因素对照](results/pe20-optimization-decisions.md)

复测使用一个新的输出文件。脚本固定 CPU0–19，冻结单 P 和同内核单 P 对照固定 CPU2，OpenBLAS 为单线程。运行前需构建单线程 DLL 和 CV DLL。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py bench_pe_cv_acceptance.py full --output archive/sdpa/results/cv-acceptance-local.json
```

### 查询面板、长键与小头

因果重复掩码且 Q 和有效 K 均至少 2048 时，每个 worker 将同一掩码类的最多 8 个查询对分成一批，共用 128 键的 K/V 面板。每行按原键序更新 FP64 在线 Softmax。连续掩码在去除特殊首行后达到 64 MiB 时，多个 worker 分行与周期代表行逐字节比较，全体通过才采用压缩。`PE_QUERY_PANEL=off` 和 `PE_MASK_PARALLEL=0` 可分别关闭两项优化。同场 `20480²` 的 24 轮复测中，原查询、8×128 查询面板、面板加并行验证、二维宏块使用同一面板的中位耗时分别为 166.23、130.09、114.11 和 182.46 ms。另测 `4Q×8K` 点积后，大方阵两个种子的配对倍率为 1.030× 和 0.995×，正式入口沿用 `2Q×16K`。[独立种子面板与二维对照](results/pe20-panels-holdout.json) · [不同周期及矩形对照](results/pe20-panels-rectangular.json) · [四查询点积复核](experiments/panel4q8k/confirm.json)

旧查询内核的 `20480²` 计算计时中，按每核结束到最后一核结束的时间求和，0.40 与 0.29 权重的中位数分别为 455.21 和 193.10 核·ms（同一权重扫描各 12 次）。轮换物理簇后，144 次里有 123 次是拿到末段查询的 E 簇最后完成。正式实现采用统一簇权重。[准备阶段与簇轮换记录](results/pe20-square-phases-summary.json)

单 Q 长 K 在点积和 V 累加时完成数值范围检查，因果裁剪时仍检查原始输入尾部。655 万键的 IMC 实测中，扣除空闲背景的每次 DRAM 读取由 6.904 GB 降至 3.328 GB；两种内核各执行 80 次完整调用。[IMC 原始计数与窗口](results/pe20-decode-imc.json)

无掩码、非因果 `4Q×8K` 小头在最近舍入模式下按头数分发。至多 1,024 个头由调用线程直接处理，1,025–25,599 个头按整头分给线程池，25,600 个头起用四个 SIMD 通道处理四个独立头。余下不足四个头单独收尾。独立 64 轮复核中 `256²` 无掩码非因果的单头输入有 61 轮走单线程更快，CV 入口因此将此类至多 65,536 个分数的位置交给单线程。两类路径均通过公开 `sdpa` 调用计时。[七档核数比较](results/pe-kh-heads-sweep.json) · [跨头 SIMD 与头数交界](results/pe-kh-cross-threshold.json) · [短矩阵独立复核](results/pe20-short-dense-route.json)

### 按 Q×K 平面切块

`SDPA_KERNEL=qk12_pe_tiles` 是单头 `2048×2048` 周期布尔因果实验，使用同一旧条件变量池与 20 核预算。先按两个维度生成矩形块，跳过全不可见块；每个工作线程在局部块验证掩码、打包和计算。调用线程逐行以共同最大值合并各键块的 FP64 指数和及加权 V，最后归一化。`PE_TILE_SHAPE` 可取 `256x256`（默认）、`128x128`、`512x256`，其他输入沿用已有回退路径。构建及配对复测：

```powershell
.\.venv\Scripts\python.exe -B 1/build_pe_tiles.py
```

```powershell
.\.venv\Scripts\python.exe -B -X utf8 archive/sdpa/run.py bench_pe_tiles.py --pairs 42 --serial --output archive/sdpa/results/tile-local.json
```

[四 E 核簇独立吞吐测量](results/pe-e4-cluster.json)

## 结果口径

- **v0 档案**：[1 线程全量档案](results/baseline-1t-full.json)与 [20 线程全量档案](results/baseline-20t-full.json)各记录原始 `baseline.py` 的 40 组用例及绝对耗时。两份档案使用相同种子，每组预热 2 次、正式计时 7 次，是两次独立运行；现有 20 线程档案原样保留。
- **函数本体优化**：只用 `--threads 1` 同轮配对比较，核对 OpenBLAS 报告 `1`。固定住 BLAS 的内部并发，避免线程调度、同步或用线程数随矩阵形状变化影响对单步改动的判断。历史 20 线程优化结果保留作独立记录，不与 1 线程结果混算；单线程收益也不能推断成多线程收益。
- **加速比**：公开摘要逐组报告**同轮 v0 中位耗时 ÷ 候选版中位耗时**。判断某一项改动的收益时，可另用上一保留版与新版本同轮配对，并标明参照版本。报告无提升或变慢的用例，不用历史档案耗时代替同轮参照。只测基线时不报加速比。

只计完整算子调用。每次输出在计时外与分块 `float64` 参考结果核对。配对模式中，两种实现使用同一轮输入，并交替执行顺序。结果 JSON 保存每轮纳秒计时、种子、形状、掩码、稀疏度、线程配置和源码校验值。设备标签和环境按实际填写，输出使用新文件名。

历史单线程试验同轮比较了 `qk12_repeat`、v04（`1dcc032`）和 v00，六轮正式计时覆盖全部六种执行顺序。[单线程全套逐项倍率](results/qk12-repeat-full-1t.md)
