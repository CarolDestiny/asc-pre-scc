"""Standalone tile checks (MinGW/AVX2): python -B 1/native/test_r5_dense.py
Builds a temporary DLL; no pool, BLAS, installed candidate DLL or timing.
"""
import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
WRAPPER = r'''
#include "fused.cpp"
#include "general_compute.hpp"
#include "r4_metrics.hpp"
#include "r5_dense.hpp"
struct Bias {
    struct { bool has_neg_inf; } mask;
    const double* bias; int n;
    double operator()(int64_t h,int64_t j) const { return bias[h*n+j]; }
    bool all_neg_inf(int64_t i,int rows,int64_t j,int count) const {
        for (int h=0;h<rows;++h) for (int x=0;x<count;++x)
            if ((*this)(i+h,j+x)!=neg_inf) return false;
        return true;
    }
};
extern "C" __declspec(dllexport) unsigned test(const double* q,const double* k,const double* v,
    float* out,const double* mask,int m,int n,int d,int dv,int kind,int causal,double scale,int has_inf) {
    Bias bias{{bool(has_inf)},mask,n};
    std::vector<double> acc(4*dv+2,1234567.);
    unsigned flags=_mm_getcsr(); _mm_setcsr(flags&~0x3fu);
    for (int i=0;i<m;i+=4) {
        std::fill(acc.begin()+1,acc.end()-1,std::numeric_limits<double>::quiet_NaN());
        r5_dynamic::tile(q,k,v,out,i,m,n,d,dv,scale,kind,causal,bias,acc.data()+1);
    }
    unsigned invalid=_mm_getcsr()&1u; _mm_setcsr(flags);
    return invalid | (unsigned(acc.front()!=1234567. || acc.back()!=1234567.)<<1);
}
'''


def check(dll):
    tile = C.CDLL(dll).test
    tile.argtypes = [C.c_void_p]*5 + [C.c_int]*6 + [C.c_double,C.c_int]
    tile.restype = C.c_uint
    rng = np.random.default_rng(42)
    cases = 0

    def compare(q,k,v,bias=None,kind=0,causal=False,scale=-0.375,poison_hidden=False):
        nonlocal cases
        m,d = q.shape
        n,dv = v.shape
        # sNaN in padding detects arithmetic on a fake lane even when its score
        # would later be blended to -inf. Real Q rows are never padded.
        keys = np.empty(((n+7)//8,d,8),dtype='d')
        keys.view('u8').fill(0x7ff0000000000001)
        for j in range(n):
            if not (poison_hidden and np.all(np.isneginf(bias[:,j]))):
                keys[j//8,:,j%8] = k[j]
        if bias is None:
            bias = np.zeros((m,n),'d')
        bias = np.ascontiguousarray(bias,'d')
        raw = np.full(m*dv+2,1234567.,dtype='f')
        out = raw[1:-1].reshape(m,dv)
        out.fill(np.nan)
        case = (m,n,d,dv,kind,causal)
        try:
            flags = tile(q.ctypes.data,keys.ctypes.data,v.ctypes.data,out.ctypes.data,bias.ctypes.data,
                         m,n,d,dv,kind,causal,scale,bool(np.isneginf(bias).any()))
        except OSError as exc:
            raise AssertionError(case) from exc
        assert flags == 0 and raw[0] == raw[-1] == 1234567., (case,flags)
        # Independent dense reference: unpacked K, global maximum, library exp.
        logits = np.einsum('md,nd->mn',q,k)*scale + bias
        if causal:
            logits = np.where(np.arange(n) <= np.arange(m)[:,None],logits,-np.inf)
        mx = logits.max(axis=1,keepdims=True,initial=-np.inf)
        w = np.exp(logits-np.where(np.isfinite(mx),mx,0.))
        den = w.sum(axis=1,keepdims=True)
        ref = np.einsum('mn,nv->mv',w,v)/np.where(den,den,1.)
        np.testing.assert_allclose(out,ref.astype('f'),atol=2e-7,rtol=2e-6,err_msg=str(case))
        assert (out[den[:,0]==0]==0.).all(), case
        cases += 1

    # check_small_inputs regression: empty first 512 rows, late first-visible
    # key, and a rising maximum across three blocks on the last row.
    q = np.ones((514,1)); k = rng.normal(size=(517,1)); v = rng.normal(size=(517,3))
    k[[0,256,513],0] = [1000,1001,1002]
    bias = np.full((514,517),-np.inf)
    bias[512,512:] = 0.; bias[513,[0,256,513,516]] = 0.
    compare(q,k,v,bias,1,True,1.)
    for r in range(1,5):
        for n in [0,8,16,24,32,64,*range(1,8),*range(33,40)]:
            m = 4+r
            d,dv = (0,1,6,9,65)[n%5], (1,3,4,7,8,11)[n%6]
            q,k,v = [rng.normal(size=s) for s in [(m,d),(n,d),(n,dv)]]
            for causal in [False,True]:
                compare(q,k,v,causal=causal)
                b = np.where(rng.random((m,n))<0.25,0.,-np.inf); b[0] = -np.inf
                compare(q,k,v,b,1,causal)
                b = rng.normal(size=(m,n)); compare(q,k,v,b,8,causal)
                b[::2,::2] = -np.inf; b[1] = -np.inf
                b[-1] = -np.inf; b[-1,1::8] = -10000.
                compare(q,k,v,b,8,causal)
    # Every active query/key panel has <=2 finite lanes, interspersed with
    # entirely empty blocks. A masked scalar dot would raise MXCSR.invalid.
    for m in range(1,5):
        n=101
        q,k,v = [rng.normal(size=s) for s in [(m,7),(n,7),(n,9)]]
        b=np.full((m,n),-np.inf)
        for h in range(m): b[h,[h,64+h,100]]= [-10000.,-9999.,-9998.]
        compare(q,k,v,b,8,poison_hidden=True)
    print(f'R5 tile: {cases} independent boundary comparisons passed; no invalid arithmetic or guard writes.')


if __name__ == '__main__':
    if len(sys.argv)>1:
        check(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as work:
            tmp=Path(work); src=tmp/'test.cpp'; dll=tmp/'tile.dll'
            src.write_text(WRAPPER)
            subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-static',
                            '-I',str(HERE),'-I',str(HERE.parent),str(src),'-o',str(dll)],check=True)
            subprocess.run([sys.executable,'-B',__file__,str(dll)],check=True,
                           env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
