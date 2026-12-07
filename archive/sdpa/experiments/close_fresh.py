"""Fresh randomized inputs instead of cycling the same buffers. Rotate all six orders; two disjoint seed batches."""
from pathlib import Path
import sys,os,itertools,json
from time import perf_counter_ns
from statistics import median
import native_r4_compare as p

def main():
 out=Path(sys.argv[1]);assert not out.exists(); new=sys.argv[2]; targets=sys.argv[3:] or ['decode','heldout_odd','heads_4x8','shape_head1'];modes=['qk12_pe_cv','native_batch_r5panels',new];assert len(set(modes))==3
 p.g.prepare(True);import numpy as np,candidate
 hw=p.old.bench.hardware_metadata();assert hw['cpu_affinity']==list(range(20)) and p.old.bench.openblas_thread_limit(np)==20
 os.environ['SDPA_KERNEL']=new;checks=[p.g.correctness(np,candidate.sdpa),p.old.semantic_checks(np,candidate.sdpa),p.g.batch_probe(np,candidate.sdpa)];dll=p.g.SRC/(new+'.dll');h=p.sha(dll)
 orders=list(itertools.permutations(modes));data={'checks':checks,'hardware':hw,'dll':dll.name,'sha256':h,'batches':[]}
 for batch in range(2):
  for ix,c in enumerate(p.old.BASE):
   if c[0] not in targets:continue
   samples=[]
   for i in range(20):
    seed=749000+ix*1000+batch*100+i;a,o=p.old.inputs(np,c,seed);ref,empty=p.old.reference(np,a,o,c[1]);arr=a if o['attn_mask'] is None else (*a,o['attn_mask']);sha=[p.g.digest(np,x) for x in arr];ns={};order=orders[(i+batch+ix)%6]
    for mode in order:
     os.environ['SDPA_KERNEL']=mode;st=perf_counter_ns();y=candidate.sdpa(*a,**o);ns[mode]=perf_counter_ns()-st;p.old.bench.check_output(np,y,ref,());assert not np.any(y[np.broadcast_to(empty,y.shape[:-1])]!=0)
    assert sha==[p.g.digest(np,x) for x in arr];samples.append(dict(seed=seed,order=order,ns=ns,sha=sha));del a,arr,o,ref,y
   t=samples[2:];ms={m:median(r['ns'][m] for r in t)/1e6 for m in modes};wins=sum(r['ns'][new]<r['ns'][modes[0]] for r in t);print(c[0],batch,ms,wins,flush=True);data['batches'].append(dict(name=c[0],batch=batch,ms=ms,wins=wins,warmups=samples[:2],trials=t))
 assert h==p.sha(dll)
 with out.open('x') as f:json.dump(data,f,indent=2)
if __name__=='__main__':main()
