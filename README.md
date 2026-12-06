# SDPA 优化实验

`1/baseline.py` 保持不变，优化写在 `1/candidate.py`。`1/bench_sdpa.py` 是通用测试脚本，集成 12 个本地正确性用例和 40 组测速用例。输入按固定种子在计时外生成，无需数据文件。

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

从仓库根目录运行，使用 `1` 里的 Python 虚拟环境。新设备可在 `1` 中使用 `uv sync --locked` 创建环境。

列出压力组，不执行测速：

```powershell
.\1\.venv\Scripts\python.exe -B -X utf8 1/bench_sdpa.py --suite stress --list-cases
```

仅测一个压力用例的基线：

```powershell
.\1\.venv\Scripts\python.exe -B -X utf8 1/bench_sdpa.py --case stress_long8192 --threads 20 --device-label local-windows --environment native --output 1/results/stress-long8192-baseline.json
```

配对跑两个用例；可重复传 `--case`，也可用 `--suite stress` 运行整个压力组：

```powershell
.\1\.venv\Scripts\python.exe -B -X utf8 1/bench_sdpa.py --case stress_mask_boolean --case stress_mask_additive_causal --threads 20 --device-label local-windows --environment native --implementation candidate:sdpa --output 1/results/stress-mask-v01.json
```

脚本在每个用例前检查可用物理内存，估算工作集超过预算时拒绝运行，不会静默缩小尺寸或跳过用例。`--memory-budget-gib` 可设置更低的预算。单个分数矩阵的大小和总工作集估算都不是实测峰值；最大的 `stress_all_large` 估算约需 10.9 GiB 工作空间，另需给系统留余量。

## AVX2 融合实验

默认 `sdpa` 使用 NumPy 流式实现。在 Windows x64、AVX2 + FMA3 机器上，可使用 MinGW-w64 GCC 从仓库根目录编译可选内核。

```powershell
g++ -std=c++17 -O3 -mavx2 -mfma -shared -static-libgcc -static-libstdc++ 1/fused.cpp -o 1/fused_avx2.dll
```

```powershell
python -B 1/bench_fused.py --output 1/results/fused-local.json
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
| `qk12_shared_v` | 使用 `qk12_mask32` 的点积与掩码；在两行都有可见键的 16 键块中，同一个 V 向量只加载并转换一次，分别乘以两行权重。[配对结果](1/results/qk12-shared-v-pcore.json) |
| `qk12_shared_round` | 在 `qk12_shared_v` 上，双行指数计算以一次偏置加法同时提供余数所需的整数和 `2ⁿ` 的指数域。保留乘法的独立舍入；非就近舍入设置沿用显式取整。 |
| `qk12_repeat` | 在 `qk12_shared_round` 基础上验证布尔掩码的重复行（周期 1–8，可跳过全空首行），按相同可见键打包 K/V。两序列长度均至少 512、掩码键维连续且至少 1/8 位置被屏蔽时尝试压缩；不匹配时回退。同次调用内共享广播掩码的头复用周期检测结果、可见键下标和各查询的因果前缀长度，各头分别打包自己的 K/V。完整调用配对测试可用 `1/bench_repeat.py` 运行。[实测结果](1/results/qk12-repeat-final-pcore.json) |
| `winograd3` / `winograd3_early` | 三层 Winograd，每四个键更新一行；后者在各层尽早输出已完成的象限 |
| `winograd3_early16` | 提前重组后按行连续消费 16 个键，与 `direct16` 共用消费内核 |

也可在调用 `candidate.sdpa` 前将该环境变量设为所需模式。原生路径适用于 `D=Dv=64`、`Lq` 为 8 的倍数、因果裁剪后键数为 32 的倍数、无显式掩码或布尔掩码、Q/K/V 元素绝对值不超过 10 的输入。其余形状及加性掩码沿用 NumPy 路径。选用原生模式并命中适用输入时需先编译 DLL。

原生内核的外层块均为 8 个查询、32 个键。`direct` 使用普通点积，`winograd3` 使用三层 Strassen–Winograd 分解，叶子深度为 8。向量指数先做范围缩减，再用 12 次多项式近似；两种方式都以 `float64` 累加。V 累加器按四个通道读写，Winograd 中间乘积需要临时存储。端到端计时包含输入检查、K 打包及写回输出。各组原始计时见 [融合实验结果](1/results/fused-1t.json)。

[八链与四链配对结果](1/results/direct16-eight-chain-pcore.json)记录固定 P 核 CPU 2、每种输入各 60 轮的完整调用耗时。每轮用同一输入交替测试 `direct16_skip` 和 `direct16_8chain`，验证两者逐位一致，并与 `float64` 参考核对。

## 结果口径

每组默认预热 2 次、正式计时 7 次，只计完整算子调用。每次输出在计时外与分块 `float64` 参考结果核对。配对模式中，两种实现使用同一轮输入，并交替执行顺序。主结果为**同次运行的基线中位耗时 ÷ 候选版中位耗时**；只测基线时不报加速比。对所有预先选定的用例逐组报告结果，包括没有提升或变慢的用例，不按大用例加权掩盖退化。

[完整基线档案](1/results/baseline-20t-full.json)记录了 20 线程下全部 40 组用例的绝对耗时（每组预热 2 次、正式计时 7 次）。后续优化的公开摘要只报逐用例加速比；原始计时仍保留供复核。历史基线不能替代配对测试里的基线。

[单线程全套逐项倍率](1/results/qk12-repeat-full-1t.md)给出 `qk12_repeat` 相对对话起点 v04（`1dcc032`）和 v00 的同场测量，以及用历史 v00 档案推算的倍率。通用脚本的 `--previous module:function` 可加入第三版实现，六轮正式计时覆盖全部六种执行顺序。预热时记录候选版实际进入的路径；绑定同一 P 核后可用 `--suite all --threads 1 --warmups 2 --repeats 6` 复测。

结果 JSON 保存每轮纳秒计时、种子、形状、掩码、稀疏度、线程配置和源码校验值。设备标签和环境按实际填写，输出使用新文件名。
