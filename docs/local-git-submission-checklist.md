# 必做题 SDPA：最后一次本地 Git 提交清单

**结论：冻结算子，不冻结尚未补齐的提交包。** 这是对现有证据的核对与拟提交范围，不是提交记录。原始依据：工作区上一级的英文 `NCUSCC_ASC选拔测试.pdf` 第 1–4 页（必做题）、同级 `README.md`（整套选拔交付规则），以及所发 `ncuscc-asc26-sdpa/README.md`（输入域和计时要求）。本清单只涵盖必做题；选做题不是其前置条件。

## 一、逐项对题

| 原题要求 | 现有证据 / 提交前动作 |
|---|---|
| CPU 完整 SDPA，Python/NumPy 接口，不调用现成 attention，不改指定 baseline | [正式入口](../1/candidate.py)、[绑定](../1/_native_batch.py)、[原生分派](../1/native/close_entry.cpp)。报告声明实际为 NumPy 接口＋ctypes＋自写 C++/AVX2，部分路径使用 BLAS；不要写成纯 NumPy 或声称题面明列允许某个绑定库。已与随题 `baseline.py` 比较，两文件 SHA-256 都是 `e0cb177b7add1053a5b02a3769d6c2548d3c20c8be3e83ca30956ee051183f04`。 |
| 正维度 FP32 Q/K/V 和输出；矩形、`D != Dv`、非连续、广播、布尔/加性与因果组合；全遮行精确零、不改输入 | [正式验收 JSON](../archive/sdpa/results/release-c155-public.json)：入口 `native_batch_final.dll:sdpa_batch`，一般门禁 12 基础＋24 定向＋64 随机＋26 非法，另有语义门禁。52 个自建计时用例通过独立 FP64 参考、全遮行和输入不变性检查。题定逐元素门限 `abs(out-ref) <= 1e-4 + 1e-3*abs(ref)`；52 例正式版最大绝对误差约 `4.77e-7`。不得称自建用例为官方测试或隐藏测试。 |
| 同一物理机、同资源、说明软硬件与功耗 | 最终批次 JSON 记录 i9-14900HX，24 物理/24 逻辑，RAM 33959055360 字节，CPU 0–19（8P＋12E）；电源方案 **Turbo，外接电源 AC**，原字段前缀字符乱码，方案名与 GUID 可辨。Windows 11 x64 `10.0.26200`，物理机，Python 3.12.14、NumPy 2.5.5、OpenBLAS 0.3.34.237.2 系。`prepare(True)` 在导入 NumPy 前将 OMP/OPENBLAS/MKL/BLIS 的 `*_NUM_THREADS` 设为 20；驱动断言 OpenBLAS 实际上限为 20。将这些写入正式报告，勿沿用手稿“电源设置留空”。历史单 P 和 PMU 分开说明。 |
| 同进程、同输入、整调用计时、至少 2 预热＋5 正式、交替先后、逐例中位数和原始记录 | [52 例驱动](../archive/sdpa/experiments/native_r5_accept.py) 是同机四方同场：每例 2 预热＋8 正式，每轮新输入，同轮共享；种子、输入指纹、顺序、原始 ns、误差、中位数可查。包含 64/256/512/1024 长度及非方阵。**四方位置平衡不等于双方逐轮交替**：首例 v00 相对 final 的先后为 `BBFFFFBB`（B=基线先）。按题面另附逐轮交替的 baseline/final 二方记录；不覆盖现有 JSON、不以历史 CV 代 final。编译/设置时长另报；未实测不填数字。 |
| 官方公开检查、公共配对计时入口与一条命令复现 | 题面给出 `python -m sdpa_bench check --implementation candidate:sdpa` 及 `python -m sdpa_bench benchmark ...`。本机随题目录实际只有 README 和 baseline，无此模块，项目 venv 也未找到。**没有官方通过记录**。优先从出题方取得同版工具及用例；如确实无法取得，在提交说明中明示，提供自有一键等价流程并确认能否接受替代。若同时报 1 线程结果，单列核集、线程及实测值；题面示例的 `--threads 1` 不是把 20 核结果改称单线程的理由。 |
| 报告：基线分析与复现、假设、受控实验、速度/误差/内存、失败与限制、AI 使用与独立验证 | [手稿整理版](sdpa-handwritten-report.md)是底稿，不是 PDF。补入基线实测、代表性前后对照、宽 D 峰值工作集及测量口径、未采纳方案/回归和最终验收。设独立标题 **AI Use and Independent Verification**：本人说明 AI 参与范围、采纳/拒绝的关键建议、如何独立核查。不要求上传聊天记录。例：不能跳过有限 `−10000`；核对它是唯一可见键时的输出。不要替选手声称亲自做过尚未完成的验证。 |
| 整套选拔一个 PDF＋一个仓库，提供可访问 URL 和确切提交 ID | 当前项目报告为 Markdown，未找到正式提交 PDF；最终提交后记录完整 Git SHA，提交给评审时一并给 URL，另核仓库和大文件访问权限。本地 `HEAD` `91d1bed` 是整理前状态，**不是最终提交 ID**；DLL SHA-256 也不是 Git ID。不要求单独 ZIP/Word。 |

## 二、按用途选择文件（不是整树暂存）

| 组 | 列入范围 |
|---|---|
| A. 算子与环境 | `1/{baseline,candidate,_native_batch,_numpy_sdpa,_sleef_exp,_streaming_mask}.py`，`1/{pyproject.toml,uv.lock}`，`1/{fused,pe}.cpp`、`1/pe_{pool.hpp,queries.inc,keys_heads.inc,tiles.inc}`、`1/controls/pe_pool_cv.hpp`、`1/native/` 中构建使用的 `.cpp/.hpp` 及用于证明正确性的 `test_*.py`；构建脚本 `1/{build_native_final,build_native_batch,build_close,build_pe_tiles}.py`。使用 Windows x64、AVX2/FMA 与匹配的 NumPy OpenBLAS ABI，记录编译器及实际参数。 |
| B. 冻结二进制 | 按 [PMU manifest](../archive/sdpa/results/release-c155-pmu-20261207-221435/manifest.json) 保留 `1/native_batch_final.dll`、`1/native_batch_r5panels.dll`、`1/native_batch_r5windows.dll`、`1/fused_tiles.dll`，或提供已建立索引、可按 SHA-256 取回的同字节资产。前述四 DLL 与五个 Python 文件已逐个对本机 manifest 核过。[原始性能数据](../archive/sdpa/results/release-c155-public.json)中的正式入口 SHA-256 为 `c1556486c63ef872485b23f29d618c3e6f14baf49c9729570a357b1d07c02de7`。源码重建是另一项可复现性检查，不应覆盖已测副本或保证重建同哈希。 |
| C. 单命令复现 | 根 README、明确设置 `SDPA_KERNEL=native_batch_final` 的复现入口、环境准备和正确性输出；`1/bench_sdpa.py` 及真实导入的测试/计时驱动。现有 `1/bench.cmd` 无环境变量时选 **CV**，裸 `candidate.sdpa` 默认 **NumPy**。根 README 当前也指向旧 CV；三者不能当正式版的零配置复现说明。补好后从无本地缓存的干净副本验证，不仅在当前工作站原目录验证。 |
| D. 四方实验复现附件 | 若承诺复现已报的 12.361×，保留 `archive/sdpa/experiments/{native_r5_accept,native_r4_compare,native_r3_compare,native_general_check}.py`、`1/bench_sdpa.py`、用例生成与参考依赖。当前 `--final` 虽不计时 R4/R5，却在构造 manifest 时读取 `1/native_batch_r4.dll`、`1/native_batch_r5.dll`；CV 路由还可能加载 `fused_avx2.dll`。按现有入口交付时将这些列为**复现附件**（不等于正式运行时四 DLL），否则提供经干净副本验证的最小复现入口并说明与原驱动差异。不要推定一个 DLL 能复现四个版本。 |
| E. 报告与证据 | 原始 `release-c155-public.json`，正式 PMU 目录的 `manifest.json`、`status.json`、`counts.json`、10 组 TSV 与对应 worker 记录、`verified-summary.md`、采集脚本 `native_final_ports.py`。至少保留报告实际引用的历史受控对照：`baseline-{1t,20t}-full.json`、`qk12-repeat-full-1t.{md,json}`、`dense4q-full-cv20.json`、`native-r4-wide-{r3ref,memory-r3ref}.json`；按最终报告逐条追溯，随附相应生成脚本、版本或索引。正式报告 PDF、需要的 Markdown 源文件、手写笔记与环境声明。 |

### 不要整体纳入

- 不用 `git add .` / `git add -A`。整理前快照：`main`、暂存区为空，**178 项已跟踪删除、4 项已跟踪修改、1488 项未跟踪**（不含本清单）。许多旧路径从 `1/` 移到 `archive/sdpa/`；按同一提交成对审查旧/新路径，用暂存区 rename 检测检查，未核定的删除不带入，也不恢复或清理他人工作。
- 排除 `.venv/`、`.claude/`、`__pycache__/`、`local-archive/`、失败构建/临时 checkpoint、无关 profile DLL、候选同字节副本以及不被报告引用的试验产物。历史负结果是证据，有引用的保留并标版本，不是全部删除。
- `archive/sdpa/results/` 约 704 MiB，单次正式 PMU 目录约 282 MiB。不要整树入 Git；大体积 VTune 原始采集另做清单（路径/大小/哈希/取回方法），保留可重算表格的原始 TSV。对可发布副本先查绝对路径、用户名、私有远程地址与凭据；原始证据勿原地改写，公开裁剪须标明。
- `.gitignore` 明确忽略 `fused_tiles.dll` 和 `fused_avx2.dll`。按白名单补精确例外，或用带哈希的资产交付；不能因为本机能加载，就认为干净副本也有。确认锁文件、脚本和绑定在签出后不会因换行转换改变已承诺的字节哈希。

## 三、最后一道本地门禁

- [ ] **本人检查手写笔记**：`archive/sdpa/try.md` 与 `HEAD:1/try.md` 的 Git blob 相同（`f864ebfdac4a53ca5b1649f198d1d8af1a1480fd`），当前是迁移、不是内容更新。请本人补充或确认保留原稿；不由助手代写。
- [ ] 准备独立提交分支；先整理源码及必要迁移，再整理复现与证据，再加入 PDF/说明。仅选定路径入暂存区。不要修改或重编已冻结 DLL。
- [x] 新增根目录 [reproduce.cmd](../reproduce.cmd) 和 [release_pair.py](../archive/sdpa/experiments/release_pair.py)，与历史 `1/bench.cmd` 分开；已在只复制冻结运行文件与测试依赖的临时目录实跑 8 个代表用例，使用现有 venv，无旧 R4/R5 DLL、无源码构建。已核实 2＋8 轮及严格交替的[二方原始记录](../archive/sdpa/results/release-c155-pair8.json)。`fused_tiles.dll` 已移出项目忽略项，提交时仍须列入资产；`fused_avx2.dll` 不是此二方入口的依赖。以上更新取代前文初查时的入口与忽略状态。
- [ ] 取得官方工具或明确替代条件；提交后在实际签出的副本再次运行，确认所有交付文件确已入库或能按索引取回。
- [ ] PDF 含 AI 使用及独立验证、设备/线程/Turbo/AC、实验局限；报告中的正式 **12.361× 对 v00、3.856× 对 CV** 均为原 45 例逐例中位时延比的几何平均，不是 52 例的总耗时比。PMU 为独立单核实验，不要求评审提权才能复现算子正确性。
- [ ] 对拟提交的暂存区逐文件审阅：`git diff --cached --name-status -M`、`git diff --cached --stat`、`git diff --cached --check`；查孤立删除、断链、忽略文件和本机路径依赖。核对冻结哈希及附件能从干净副本取回后再提交；最后用 `git rev-parse HEAD` 取完整 ID。远程发布及权限检查是之后的独立步骤。
