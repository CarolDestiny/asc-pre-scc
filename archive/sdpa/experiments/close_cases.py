"""Two independent seed batches; for each measurement input run all six mode permutations.
Report medians, within-input wins, and positions. No kernel changes during measurement.
"""
import argparse, itertools, json, os, sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import native_r4_compare as prev
g=prev.g; modes=('qk12_pe_cv','native_batch_final','native_batch_close'); targets={'shape_head1','heads_4x8','decode'}
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--head-only',action='store_true');a=p.parse_args();assert not a.out.exists();g.prepare(True)
 import numpy as np,candidate
 hw=prev.old.bench.hardware_metadata();assert hw['cpu_affinity']==list(range(20)) and prev.old.bench.openblas_thread_limit(np)==20
 os.environ['SDPA_KERNEL']=modes[-1];checks=[g.correctness(np,candidate.sdpa),prev.old.semantic_checks(np,candidate.sdpa),g.batch_probe(np,candidate.sdpa)]
 result={'checks':checks,'hardware':hw,'hashes':{f:prev.sha(g.SRC/f) for f in ('candidate.py','_native_batch.py','native_batch_close.dll','native_batch_final.dll','native_batch_r5panels.dll','native_batch_r5windows.dll','fused_tiles.dll')},'batches':[]}; orders=list(itertools.permutations(modes))
 for batch in (0,1):
  for ix,c in enumerate(prev.old.BASE):
   if c[0] not in ({'shape_head1'} if a.head_only else targets):continue
   trials=[];warm=[]
   for seed_no in range(4):
    seed=601000+batch*10000+ix*10+seed_no;arrays,o=prev.old.inputs(np,c,seed);ref,empty=prev.old.reference(np,arrays,o,c[1]);sha=[g.digest(np,v) for v in arrays];
    for i,order in enumerate(orders):
     order=orders[(i+seed_no+batch)%6];ns={}
     for m in order:
      os.environ['SDPA_KERNEL']=m;st=perf_counter_ns();got=candidate.sdpa(*arrays,**o);ns[m]=perf_counter_ns()-st;prev.old.bench.check_output(np,got,ref,());assert not np.any(got[np.broadcast_to(empty,got.shape[:-1])]!=0)
     (trials if seed_no else warm).append(dict(seed=seed,order=order,ns=ns,sha=sha))
    assert sha==[g.digest(np,v) for v in arrays]
   ms={m:median(t['ns'][m] for t in trials)/1e6 for m in modes};wins={m:sum(t['ns'][m]>t['ns'][modes[-1]] for t in trials) for m in modes[:2]};print(c[0],batch,ms,wins,flush=True);result['batches'].append(dict(name=c[0],batch=batch,ms=ms,wins=wins,trials=trials,warmups=warm))
 with a.out.open('x') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
