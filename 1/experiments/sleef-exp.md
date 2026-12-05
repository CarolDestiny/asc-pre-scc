# SLEEF 在线分数指数后端

Windows x86-64 上，`candidate.py` 从同目录的 `_sleef_exp.dll` 加载 AVX2/FMA 内核。在线路径中至少有 8192 个元素的分数块使用 SLEEF FP64 `exp`。小块、稠密路径和在线行缩放继续用 NumPy。DLL 缺失、无法加载或 CPU 不满足要求时，分数块也使用 NumPy。

## 构建

实验固定 [SLEEF 3.9.0](https://github.com/shibatch/sleef/releases/tag/3.9.0)，提交 `906ca7512ee483296780a81a21b9ca715d40dfe1`，使用 Boost Software License 1.0。使用该版本源码和 LLVM-MinGW 的 `clang` / `clang++`，在仓库根目录执行下列 PowerShell 命令。`$sleefSource` 指向 SLEEF 源码目录，`$sleefBuild` 指向独立的构建目录。

```powershell
cmake -S $sleefSource -B $sleefBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DBUILD_SHARED_LIBS=OFF -DSLEEF_BUILD_TESTS=OFF -DSLEEF_BUILD_GNUABI_LIBS=OFF -DSLEEF_ENABLE_TLFLOAT=OFF -DSLEEF_DISABLE_OPENMP=ON -DSLEEF_DISABLE_AVX512F=ON -DSLEEF_ENFORCE_AVX2=ON -DSLEEF_BUILD_INLINE_HEADERS=ON
```

```powershell
cmake --build $sleefBuild --parallel 4
```

```powershell
clang++ -O3 -std=c++17 -mavx2 -mfma -ffp-contract=off -shared -I (Join-Path $sleefBuild 'include') 1/experiments/sleef_exp.cpp -o 1/_sleef_exp.dll
```

在新 Python 进程中核对后端是否成功加载。

```powershell
Push-Location 1; try { .\.venv\Scripts\python.exe -c 'import _sleef_exp; assert _sleef_exp._KERNEL is not None' } finally { Pop-Location }
```

构建在计时前完成。端到端基准把每个分数块的后端选择和 DLL 调用计入 SDPA 耗时。
