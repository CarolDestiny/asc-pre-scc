# 第二题：UnifoLM-WMA 推理优化

选中的改动是把视频主干 Transformer 前馈层的 66 个线性层换成局部 BF16 矩阵乘。五例官方 case 上 PSNR 均 ≥ 25 dB，官方 launcher 的 `real` 合计从 4,541.458 秒降到 3,657.630 秒（-19.46%）。结论和口径见 [report.md](report.md)。

## 目录

- `report.md`：实验报告。
- `tools/`：诊断与验证脚本，均在固定 commit 的上游源码上用独立 Python 进程运行，不修改官方 launcher。
- `evidence/`：本机证据归档（560 MB，不入 Git）。含 5 例原版/BF16 最终视频、输入与官方参考、日志、评分 JSON、剖析与微基准原始数据、优化补丁、环境清单。

## 脚本

| 脚本 | 用途 |
|---|---|
| `wma_vae_microbench.py` | VAE 逐帧与 4 帧一批的配对测量，含显存与输出误差 |
| `wma_forward_profile.py` | 单个 DDIM 前向的 CUDA 分账，含时间 Transformer 内部细分 |
| `wma_temporal_qkv.py` | 时间自注意力合并 Q/K/V GEMM 的配对测量 |
| `wma_ffn_bf16.py` | 局部 BF16 前馈的配对测量，含三路输出误差 |
| `wma_validate_ffn.py` | G1 case1 整例验证，隔离输出并跑官方评分 |
| `wma_two_hour_queue.py` | 多例原版/BF16 配对队列 |
| `wma_resume_pairs.py` | 队列中断后按已有输出恢复，不重跑完整样例 |

脚本按 AutoDL 上的路径写死，例如 `--root /root/autodl-tmp/unifolm-baseline`，换机器需要相应调整。运行前要求的输入（固定 commit 源码、checkpoint、官方 case 资产、conda 环境）不在本仓库内。

## 证据归档

`evidence/wma-evidence-20261208-170700-573e00.tar.gz`，SHA-256 记录在同名 `.sha256` 文件里。解压后可对照 `report.md` 表格逐项核对原始日志与评分 JSON。
