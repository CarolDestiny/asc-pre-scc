"""One native invocation per complete batch. Python handles descriptors and output ownership."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import numpy as np

I4 = C.c_int64 * 4
class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('strides', I4)]

@lru_cache(maxsize=3)
def _library(filename='native_batch.dll'):
    features = np._core._multiarray_umath.__cpu_features__
    if not (features.get('AVX2') and features.get('FMA3')):
        raise RuntimeError('native_batch requires AVX2/FMA3 on Windows x64')
    blas_dir = Path(np.__file__).resolve().parent.parent / 'numpy.libs'
    for path in sorted(blas_dir.glob('*openblas*.dll')):
        blas = C.CDLL(str(path))
        gemm = getattr(blas, 'scipy_cblas_dgemm64_', None)
        if gemm is not None:
            break
    else:
        raise RuntimeError('native_batch requires the NumPy ILP64 scipy_cblas_dgemm64_ export')
    dll = C.CDLL(str(Path(__file__).with_name(filename)))
    f = dll.sdpa_batch
    f.argtypes = [C.POINTER(View), C.POINTER(C.c_int64), C.c_int, C.c_int, C.c_double, C.c_void_p, C.c_void_p]
    f.restype = C.c_int
    return f, gemm, dll, blas

def sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None, _dll=None):
    for a in (q, k, v):
        if not isinstance(a, np.ndarray) or a.dtype != np.float32:
            raise TypeError('Q/K/V must be float32 ndarrays')
        if a.ndim != 4 or 0 in a.shape:
            raise ValueError('Q/K/V must have four positive dimensions')
    b, h, m, d = q.shape
    n = k.shape[2]; dv = v.shape[-1]
    if k.shape != (b,h,n,d) or v.shape != (b,h,n,dv):
        raise ValueError('incompatible Q/K/V shapes')
    kind = 0
    views = (View * 4)()
    for idx, a in enumerate((q,k,v)):
        views[idx] = View(a.ctypes.data, I4(*a.strides))
    if attn_mask is not None:
        mask = np.asarray(attn_mask)
        dt = mask.dtype
        if dt == np.bool_: kind = 1
        elif dt.kind == 'f' and dt.itemsize in (2,4,8): kind = dt.itemsize if dt.isnative else -dt.itemsize
        else: raise TypeError('mask must be Boolean or floating point')
        mask = np.broadcast_to(mask, (b,h,m,n))  # metadata only, zero strides retained
        views[3] = View(mask.ctypes.data, I4(*mask.strides))
    factor = 1.0 / np.sqrt(d) if scale is None else float(scale)
    out = np.empty((b,h,m,dv), np.float32)
    func, gemm, _, _blas = _library() if _dll is None else _library(_dll)
    code = func(views, (C.c_int64*6)(b,h,m,n,d,dv), kind, bool(is_causal), factor, out.ctypes.data, gemm)
    if code == 1: raise ValueError('scale must be finite and within [-10, 10]')
    if code == 2: raise ValueError('Q/K/V must be finite')
    if code == 3: raise ValueError('invalid additive mask')
    if code == 4: raise MemoryError('native batch workspace allocation failed')
    if code: raise RuntimeError(f'native batch computation failed ({code})')
    return out
