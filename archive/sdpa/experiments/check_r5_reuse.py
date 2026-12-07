"""Exercise the shared scratch on simultaneous native calls and switched input shapes."""
from concurrent.futures import ThreadPoolExecutor
import os,sys,threading
import native_general_check as setup

def main():
    setup.prepare(False); os.environ['SDPA_KERNEL']='native_batch_r5'
    import numpy as np,candidate,baseline
    cases=[]
    for i,shape in enumerate([(1,4,91,117,67,39),(1,1,77,133,41,21),(1,6,64,33,63,7),(2,3,33,65,57,17)]):
        a=setup.bench.generate_inputs(np,4210+i,shape); o={'attn_mask':np.where(np.random.default_rng(i).random(shape[2:4])<.15,0.,-np.inf),'is_causal':i%2==0};cases.append((a,o,baseline.sdpa(*a,**o)))
    barrier=threading.Barrier(4)
    def run(i):
        for r in range(20):
            arrays,opts,ref=cases[(i+r)%len(cases)];barrier.wait(timeout=30)
            result=candidate.sdpa(*arrays,**opts);setup.bench.check_output(np,result,ref,())
    with ThreadPoolExecutor(4) as pool:list(pool.map(run,range(4)))
    print('80 overlapping calls passed (mixed workspace sizes and masks)')
if __name__=='__main__':main()
