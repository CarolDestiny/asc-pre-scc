# 三项延迟回归复核（独立候选，未替换 final）

启用 `SDPA_KERNEL=native_batch_close`，构建 `1/build_close.py`。本轮在 CPU0–19、OpenBLAS 20，通过公开 `candidate.sdpa()` 测量；冻结 CV、原 final、close 三方各先后换位。每批先用一份输入预热，再用三份独立输入，每份执行全部六种排列，18 个配对，两批种子不同。这是热输入定向验收，不冒充新的 52 例综合验收。

|用例|批一：CV → close (ms)|批二：CV → close (ms)|逐轮胜 CV|
|---|---:|---:|---:|
|shape_head1|0.36180 → 0.30255|0.37940 → 0.32975|18/18、17/18|
|decode|0.48130 → 0.48665|0.51155 → 0.49195|10/18、9/18|
|heads_4x8|0.10300 → 0.10315|0.12700 → 0.13105|9/18、6/18|

**可关闭的性能问题：** 256² 单头无掩码，64 宽；分块打包、串行四行融合避免唤醒线程池，两批均快。不要外推到所有单头尺寸。

**不能宣称关闭：** decode 分别测试直接复用冻结内核、平均连续分键、P/E 加权连续分键和 128 键 + 32 通道累加；直接测到平均分键负优化，最终实验未证实稳定快于 CV。4×8 小头复用冻结 CV 的已验证 C++ 入口，仍需计入完整公开调用，实测没有稳定胜出。由多次筛选得到，不能事后把几微秒差异认定为统计等价或稳定胜利。

`close-three-stream128.json` 是表内实际 DLL 哈希、正确性、逐轮数据。`close-three-first.json`、`close-three-contiguous.json`、`close-three-weighted.json` 以及 `close-head-{first,serial}.json` 是不同构建，不应混作同一计时。原 final DLL 未覆盖。

**PMU**：非管理员 VTune 许可探针失败。`r5-final-pmu-20261207-205318/status.json` 及 `probe.json` 是失败证据，不是端口测量，不能推算为 0 或沿用旧工作 DLL。采样脚本 `archive/sdpa/experiments/native_final_ports.py` 测原 final 的实际两个工作 DLL，不测 close 的新内核。
