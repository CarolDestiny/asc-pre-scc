"""Boundary and concurrent caller checks for the optional Windows P/E mode."""
import os
import unittest
from concurrent.futures import ThreadPoolExecutor

for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['SDPA_KERNEL'] = 'qk12_pe'
import numpy as np
import baseline
import candidate


class PETest(unittest.TestCase):
    def compare(self, shape, mask, causal, seed=13, scale=None, reverse=False):
        b,h,lq,lk = shape
        rng = np.random.default_rng(seed)
        q,k,v = [rng.uniform(-5,5,(b,h,n,64)).astype('f') for n in (lq,lk,lk)]
        if reverse:
            q,k,v = (a[...,::-1] for a in (q,k,v))
        kwargs = dict(attn_mask=mask, is_causal=causal, scale=scale)
        got = candidate.sdpa(q,k,v,**kwargs)
        want = baseline.sdpa(q,k,v,**kwargs)
        self.assertEqual(got.dtype,np.float32)
        np.testing.assert_allclose(got,want,rtol=1e-4,atol=2e-6)
        if mask is not None and mask.dtype == np.bool_:
            allowed = np.broadcast_to(mask,(b,h,lq,lk)).copy()
            if causal:
                allowed &= np.arange(lk) <= np.arange(lq)[:,None]
            self.assertTrue(np.all(got[~allowed.any(-1)] == 0))
        return got

    def test_query_classes(self):
        i,j = np.ogrid[:520,:512]
        for period in (1,3,7):
            mask = (i%period+j)%9<6
            mask[0] = False
            for causal in (True,False):
                self.compare((1,1,520,512),mask,causal)
        self.compare((1,1,520,512),None,False)
        self.compare((1,1,520,512),mask[:,::-1],True)
        mask[-1,-1] ^= True
        self.compare((1,1,520,512),mask,False)
        self.compare((1,1,520,512),np.zeros_like(mask),True)

    def test_parallel_period_tail(self):
        # A long rectangular mask enters the large-mask check while causal
        # clipping keeps the reference scores small. Corrupt the last visible
        # key of the final row so an incorrectly accepted period changes output.
        lq, lk = 512, 132096
        rng = np.random.default_rng(721)
        q = np.zeros((1, 1, lq, 64), np.float32)
        k = np.zeros((1, 1, lk, 64), np.float32)
        v = rng.uniform(-1, 1, k.shape).astype(np.float32)
        mask = np.empty((lq, lk), dtype=bool)
        columns = np.arange(lk)
        for phase in range(3):
            mask[phase::3] = (columns + phase) % 3 != 0
        mask[0] = False
        for iteration in range(2):
            if iteration:
                mask[-1, lq - 1] ^= True
            result = candidate.sdpa(q, k, v, attn_mask=mask, is_causal=True)
            np.testing.assert_equal(result[0, 0, 0], 0)
            visible = mask[-1, :lq]
            expected = v[0, 0, :lq][visible].mean(axis=0, dtype=np.float64)
            np.testing.assert_allclose(result[0, 0, -1], expected, atol=1e-7)

    def test_single_query(self):
        n = 4099
        mask = np.zeros(n,dtype='?'); mask[100:120] = True; mask[-1] = True
        for m in (None,mask,mask[::-1],mask & False):
            for causal in (True,False):
                self.compare((1,1,1,n),m,causal,scale=-0.75)
        self.compare((1,1,1,n),mask,False,scale=0)

    def test_many_heads_and_fallback(self):
        mask = np.random.default_rng(42).integers(0,2,(2,1,5,11),dtype='B').astype('?')
        mask[:,:,0] = False
        self.compare((2,7,5,11),mask[:,:,:,::-1],True)
        self.compare((2,7,5,11),mask[:,:,:,::-1],False,reverse=True)
        self.compare((2,7,5,11),np.where(mask,0.,-np.inf),False)

    def test_validation(self):
        q=np.zeros((1,1,1,64),'f'); k=np.ones((1,1,5000,64),'f'); v=k.copy()
        for bad in (np.nan,np.inf,-np.inf):
            v[0,0,-1,-1]=bad
            with self.assertRaises(ValueError):
                candidate.sdpa(q,k,v,is_causal=True,attn_mask=np.array(False))
        v.fill(12)
        np.testing.assert_equal(candidate.sdpa(q,k,v,is_causal=True),12)

    def test_parallel_callers(self):
        with ThreadPoolExecutor(4) as executor:
            jobs=[executor.submit(self.compare,(1,1,1,8193),None,False,s) for s in range(8)]
            for job in jobs: job.result()


if __name__ == '__main__':
    unittest.main()
