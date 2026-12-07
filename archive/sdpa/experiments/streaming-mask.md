# 在线加性掩码流式校验

Windows x86-64 的可选 AVX2 后端。在分数块上加载 FP32/FP64 加性掩码时，同时检查原值和执行 FP64 加法；批次或头共享的掩码只检查一次。因果剪枝未计算的键区间仍校验。DLL 缺失、不可加载、CPU 不支持 AVX2 或掩码布局不受支持时，回退到 NumPy。稠密路径不变。

在仓库根目录使用 LLVM-MinGW 构建；构建不计入 SDPA 调用耗时。SLEEF 指数后端独立构建，见 [SLEEF 构建说明](sleef-exp.md)。

```powershell
clang++ -std=c++17 -O3 -mavx2 -shared 1/native/streaming_mask.cpp -o 1/_streaming_mask.dll
```

```powershell
.\.venv\Scripts\python.exe -B archive/sdpa/run.py experiments/bench_streaming_mask.py --integrated --output archive/sdpa/results/streaming-mask-recheck.json
```

```powershell
.\.venv\Scripts\python.exe -B archive/sdpa/run.py experiments/bench_hotspots.py --require-sleef --require-streaming-mask --output archive/sdpa/results/streaming-mask-hotspots-recheck.json
```
