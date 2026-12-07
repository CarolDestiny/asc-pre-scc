"""Standalone correctness test: python -B 1/native/test_r4_split.py (MinGW, NumPy).
Compiles a temporary test DLL against the real batch descriptors, decoder,
finite_rows and CV pool. Does not build/replace native_batch.dll or run timings.
"""
import ctypes as C
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def build(tmp):
    sys.path.insert(0, str(ROOT))
    from build_pe_tiles import cv_header
    shutil.copyfile(ROOT / 'pe.cpp', tmp / 'pe.cpp')
    (tmp / 'pe_pool.hpp').write_text(cv_header())
    # Compile the actual host definitions, stopping before the unrelated paths.
    host, sep, _ = (HERE / 'batch.cpp').read_text().partition('extern "C" __declspec(dllexport) int sdpa_batch(')
    assert sep
    (tmp / 'test.cpp').write_text(host + '''
#include "r4_split.hpp"
extern "C" __declspec(dllexport) int test_batch(const View* a, const I* sizes,
    int kind, bool causal, double scale, float* out) noexcept {
    try {
        if (!std::isfinite(scale) || std::abs(scale)>10) return 1;
        PreparedMask prepared{a[3],kind};
        if (!prepared.validate(sizes)) return 3;
        if (!r4_split::preferred(sizes)) return -1;
        return r4_split::batch(a,sizes,prepared,causal,scale,out);
    } catch (const std::bad_alloc&) { return 4; } catch (...) { return 5; }
}
''')
    dll = tmp / 'r4_test.dll'
    subprocess.run(['g++', '-std=c++20', '-O3', '-mavx2', '-mfma', '-mstackrealign',
                    '-shared', '-static', '-pthread', '-Wno-ignored-attributes',
                    '-I', str(HERE), '-I', str(ROOT), str(tmp / 'test.cpp'), '-o', str(dll)], check=True)
    return dll


I = C.c_int64
class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('strides', I*4)]


def check(dll):
    run = dll.test_batch
    run.argtypes = [C.POINTER(View), C.POINTER(I), C.c_int, C.c_bool, C.c_double, C.c_void_p]
    rng = np.random.default_rng(42)

    def compare(q, k, v, mask=None, causal=False, scale=-0.375, expected=0):
        b, h, m, d = q.shape
        n, dv = k.shape[2], v.shape[3]
        kind = 0
        args = [q, k, v]
        if mask is not None:
            mask = np.broadcast_to(mask, (b,h,m,n))
            kind = 1 if mask.dtype == np.bool_ else mask.itemsize * (1 if mask.dtype.isnative else -1)
            args.append(mask)
        views = (View*4)()
        for idx, x in enumerate(args):
            views[idx] = View(x.ctypes.data, (I*4)(*x.strides))
        out = np.full((b,h,m,dv), np.nan, np.float32)
        rc = run(views, (I*6)(b,h,m,n,d,dv), kind, causal, scale, out.ctypes.data)
        assert rc == expected, (rc, expected)
        if rc:
            return
        # Independent dense, global-max reference; no BLAS threads or split states.
        z = np.einsum('bhid,bhjd->bhij', q,k,dtype=np.float64) * scale
        if mask is not None:
            z += np.where(mask,0.,-np.inf) if kind == 1 else mask.astype('d')
        if causal:
            z = np.where(np.arange(n) <= np.arange(m)[:,None], z, -np.inf)
        mx = z.max(axis=-1,keepdims=True)
        w = np.exp(z - np.where(np.isfinite(mx),mx,0.))
        den = w.sum(axis=-1,keepdims=True)
        ref = np.einsum('bhij,bhjv->bhiv',w,v) / np.where(den,den,1.)
        np.testing.assert_allclose(out,ref.astype('f'),rtol=2e-6,atol=2e-7)
        assert (out[den[...,0]==0] == 0).all()

    def inputs(b,h,m,n,d,dv):
        return [rng.standard_normal(shape,dtype='f') for shape in
                [(b,h,m,d),(b,h,n,d),(b,h,n,dv)]]

    # Dense SIMD prefix + scalar channel/key/query tails. More heads than
    # workers also exercises the unsharded path and reuse in the final wave.
    for dims in [(1,1,1,513,1,1),(1,1,5,1031,65,17),(2,3,7,521,3,129),
                 (2,11,3,517,9,5),(1,1,8,512,129,2)]:
        compare(*inputs(*dims))
    compare(*inputs(1,1,9,513,1,1), expected=-1)
    compare(*inputs(1,1,5,511,1,1), expected=-1)

    q,k,v = inputs(2,2,5,1031,7,11)
    # Reversed feature, key, batch and head strides; unaligned contiguous V.
    v = np.ndarray(v.shape,'f',buffer=bytearray(v.nbytes+1),offset=1)
    v[:] = rng.standard_normal(v.shape)
    q = q[::-1,:,:,::-1]; k = k[:,::-1,::-1,:]; v = v[:,:,:,::-1]
    mask = rng.integers(2,size=(1,2,5,1031)).astype(bool)[...,::-1]
    mask[:,:,0,:] = False                    # all partitions empty
    mask[:,:,1,:-1] = False; mask[:,:,1,-1] = True  # empty first partition
    compare(q,k,v,mask)
    compare(q,k,v,mask,causal=True)
    bias = np.linspace(-12,12,1031)[None,None,None,:] + np.zeros((1,2,5,1))
    bias[:,:,0,:] = -np.inf; bias[:,:,1,3:] = -np.inf
    for dtype in ['>f2','<f4','>f8','<f8']:
        compare(q,k,v,bias.astype(dtype)[...,::-1])
    # Broadcast channel strides in Q/K and all key strides in the mask.
    compare(np.broadcast_to(q[...,:1],q.shape),np.broadcast_to(k[...,:1],k.shape),v,
            bias[:,:,:,:1].astype('f'), scale=0.)

    q,k,v = inputs(1,1,3,515,5,7)
    q.fill(1e30); k.fill(1e30); k[:,:,257,:] *= -1
    compare(q,k,v,scale=10.)  # a float32 dot would overflow
    # Every error is in an invisible position, including the last real channel.
    hidden = np.zeros((3,515),bool)
    for x, bad in [(q,np.nan),(k,np.inf),(v,-np.inf)]:
        old = x.flat[-1]; x.flat[-1] = bad
        compare(q,k,v,hidden,expected=2)
        compare(q,k,v,causal=True,expected=2)
        x.flat[-1] = old
    for bad in [np.nan,np.inf,10001.]:
        bias = np.zeros((3,515)); bias[-1,-1] = bad
        compare(q,k,v,bias,causal=True,expected=3)
    compare(q,k,v,scale=float('nan'),expected=1)
    print('R4 correctness passed:', os.environ.get('PE_LAYOUT','default'))


if __name__ == '__main__':
    if len(sys.argv) == 2:
        lib = C.CDLL(sys.argv[1])
        try:
            check(lib)
        finally:
            assert lib.pe_shutdown() == 0
    else:
        with tempfile.TemporaryDirectory() as work:
            dll = build(Path(work))
            for layout in ['interleaved','contiguous']:
                subprocess.run([sys.executable,'-B',__file__,str(dll)],
                               env={**os.environ,'PE_LAYOUT':layout},check=True)
