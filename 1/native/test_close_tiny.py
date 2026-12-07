"""Correctness only, Windows x64: python -B 1/native/test_close_tiny.py
Build a temporary caller, never build/replace the installed PE or batch DLL.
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
WRAPPER = r'''
#include "r5_dispatch.cpp"
#include "close_tiny.hpp"
extern "C" __declspec(dllexport) int test_batch(const View* a,const I* sz,int kind,int causal,
    double scale,float* out,int* attempt) {
    *attempt = close_tiny::try_batch(a,sz,kind,causal,scale,out);
    if (*attempt != close_tiny::miss) return *attempt;
    return sdpa_batch(a,sz,kind,causal,scale,out,nullptr); // no wide BLAS shapes in this test
}
'''


class View(C.Structure):
    _fields_ = [('data', C.c_void_p), ('strides', C.c_int64*4)]


def check(tmp, missing):
    run = C.CDLL(str(tmp/'wrapper.dll')).test_batch
    run.argtypes = [C.POINTER(View), C.POINTER(C.c_int64), C.c_int, C.c_int, C.c_double,
                    C.c_void_p, C.POINTER(C.c_int)]
    rng = np.random.default_rng(921)

    def inputs(b,h,m,n):
        return [rng.standard_normal((b,h,x,64), dtype=np.float32) for x in (m,n,n)]

    def case(data, attempt, rc=0, mask=None, causal=False, scale=-0.125):
        q,k,v = data
        b,h,m,d = q.shape
        n = k.shape[-2]
        if mask is not None:
            mask = np.broadcast_to(mask,(b,h,m,n))
        views = (View*4)()
        for i,x in enumerate([q,k,v,mask]):
            if x is not None:
                views[i] = View(x.ctypes.data, (C.c_int64*4)(*x.strides))
        kind = 0 if mask is None else 1 if mask.dtype == np.bool_ else mask.itemsize
        raw = np.full(q.size+2,12345.,np.float32)
        out = raw[1:-1].reshape(q.shape)
        route = C.c_int(-99)
        got = run(views,(C.c_int64*6)(b,h,m,n,d,64),kind,causal,scale,out.ctypes.data,C.byref(route))
        assert (route.value,got) == (attempt,rc), (route.value,got,attempt,rc,q.shape)
        assert raw[0] == raw[-1] == 12345.
        if rc: return
        scores = np.einsum('bhid,bhjd->bhij',q,k,dtype='d')*scale
        if kind == 1: scores = np.where(mask,scores,-np.inf)
        elif kind: scores += mask
        if causal: scores = np.where(np.arange(n)<=np.arange(m)[:,None],scores,-np.inf)
        hi = scores.max(axis=-1,keepdims=True)
        w = np.exp(scores-np.where(np.isfinite(hi),hi,0.))
        den = w.sum(axis=-1,keepdims=True)
        ref = np.einsum('bhij,bhjd->bhid',w,v,dtype='d')/np.where(den,den,1.)
        np.testing.assert_allclose(out,ref.astype('f'),atol=2e-7,rtol=2e-6)

    if missing:
        case(inputs(1,1,1,17),-1)
        print('Missing PE sibling: validated batch fallback passed.')
        return
    case(inputs(1,1,1,65536),0)
    case(inputs(1,1,1,259),0)  # partial final tile
    case(inputs(8,32,4,8),0)
    q,k,v = inputs(2,3,4,8)
    case([q,k[:,:,::-1],v],-1)
    case([q[:,:,:,::-1],k,v],-1)
    case([q,k,v],-1,mask=np.zeros(8,bool))
    case([q,k,v],-1,3,mask=np.full(8,np.inf,'f'))
    case([q,k,v],1,1,scale=float('nan'))
    case([q,k,v],1,1,scale=-11.)
    v[-1,-1,-1,-1] = 11.  # late PE miss, fallback rewrites entire batch
    case([q,k,v],-1)
    v[-1,-1,-1,-1] = np.inf
    case([q,k,v],-1,2)
    q,k,v = inputs(1,1,1,67)
    k[0,0,-1,-1] = np.nan
    case([q,k,v],-1,2)
    case([q,k,v],-1,2,causal=True)  # invalid invisible suffix
    print('Decode and 4x8 direct entries, guards, status codes and fallback comparisons passed.')


if __name__ == '__main__':
    if len(sys.argv)>1:
        check(Path(sys.argv[1]),sys.argv[2]=='missing')
    else:
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            (tmp/'wrapper.cpp').write_text(WRAPPER)
            subprocess.run(['g++','-std=c++20','-O2','-shared','-static','-I',str(HERE),
                            str(tmp/'wrapper.cpp'),'-o',str(tmp/'wrapper.dll')],check=True)
            shutil.copyfile(HERE.parent/'native_batch_r5panels.dll',tmp/'native_batch_r5panels.dll')
            for mode in ('missing','direct'):
                if mode == 'direct': shutil.copyfile(HERE.parent/'fused_tiles.dll',tmp/'fused_tiles.dll')
                subprocess.run([sys.executable,'-B',__file__,work,mode],check=True,
                               env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
