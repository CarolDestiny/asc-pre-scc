"""Build and input setup shared by the native SDPA probes."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SHAPE = (1, 1, 2048, 2048, 64, 64)


def compile_dll(cpp, *, warn_ignored_attributes=False):
    flags = ['-O3', '-std=c++17', '-mavx2', '-mfma', '-shared', '-static-libgcc', '-static-libstdc++']
    if not warn_ignored_attributes:
        flags.append('-Wno-ignored-attributes')
    subprocess.run(['g++', *flags, str(cpp), '-o', str(cpp.with_suffix('.dll'))], check=True)


class NativeFixture:
    """Keep the arrays behind the native call's raw addresses alive."""

    def __init__(self, mode):
        # Drivers configure OpenBLAS before creating the fixture.
        import numpy as np
        import bench_sdpa as bench
        import candidate

        q, k, self.values = bench.generate_inputs(np, 102, SHAPE)
        self.query = q.astype(np.float64)
        self.keys = candidate._pack_native_keys(k)
        lq, lk = SHAPE[2:4]
        self.mask = bench.generate_mask(np, lq, lk, 'boolean', 42)
        self.out = np.empty_like(q)
        self.call = (self.query.ctypes.data, self.keys.ctypes.data, self.values.ctypes.data,
                     self.mask.ctypes.data, *self.mask.strides, lq, lk, 0.125, True, mode,
                     self.out.ctypes.data)
