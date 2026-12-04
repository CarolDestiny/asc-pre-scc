# SDPA 优化实验

`1/baseline.py` 保持不变，优化写在 `1/candidate.py`。`1/bench_sdpa.py` 是唯一测试脚本，集成 11 个本地正确性用例和 40 组测速用例。输入按固定种子在计时外生成，无需数据文件。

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

## 结果口径

每组默认预热 2 次、正式计时 7 次，只计完整算子调用。每次输出在计时外与分块 `float64` 参考结果核对。配对模式中，两种实现使用同一轮输入，并交替执行顺序。主结果为**同次运行的基线中位耗时 ÷ 候选版中位耗时**；只测基线时不报加速比。对所有预先选定的用例逐组报告结果，包括没有提升或变慢的用例，不按大用例加权掩盖退化。

[完整基线档案](1/results/baseline-20t-full.json)记录了 20 线程下全部 40 组用例的绝对耗时（每组预热 2 次、正式计时 7 次）。后续优化的公开摘要只报逐用例加速比；原始计时仍保留供复核。历史基线不能替代配对测试里的基线。

结果 JSON 保存每轮纳秒计时、种子、形状、掩码、稀疏度、线程配置和源码校验值。设备标签和环境按实际填写，输出使用新文件名。
