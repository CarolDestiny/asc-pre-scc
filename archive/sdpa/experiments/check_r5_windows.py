"""Check eligibility, verified windows and fallbacks with data unlike the benchmark mask."""
import os
import native_general_check as setup

def main():
    setup.prepare(False); os.environ['SDPA_KERNEL']='native_batch_r5windows'
    import numpy as np,candidate,baseline
    q,k,v=setup.bench.generate_inputs(np,8888,(2,2,64,256,64,64)); rng=np.random.default_rng(42);n=0
    for rep in range(12):
        mask=np.zeros((64,256),'?')
        for i in range(0,64,8):
            width=int(rng.integers(0,3)); first=int(rng.integers(0,9-width));mask[i:i+8,32*first:32*(first+width)]=True
        variants=[mask,mask[::-1],mask[:,::-1],np.broadcast_to(mask[:1],mask.shape),np.stack([mask,~mask])[None]]
        mixed=mask.copy();mixed[7,-1]=not mixed[7,-1];variants.append(mixed)
        for mm in variants:
            for causal in (False,True):
                opts=dict(attn_mask=mm,is_causal=causal);got=candidate.sdpa(q,k,v,**opts);ref=baseline.sdpa(q,k,v,**opts);setup.bench.check_output(np,got,ref,());allowed=np.broadcast_to(mm,(2,2,64,256));
                if causal: allowed=allowed & (np.arange(256)<=np.arange(64)[:,None]);
                assert np.all(got[~allowed.any(axis=-1)]==0);n+=1
    mask.fill(False);saved=k.flat[-1];k.flat[-1]=np.inf
    try:candidate.sdpa(q,k,v,attn_mask=mask)
    except ValueError:pass
    else:raise AssertionError('ignored invalid K in a globally empty mask')
    finally:k.flat[-1]=saved
    print(n,'window and fallback comparisons plus hidden invalid K passed')
if __name__=='__main__':main()
