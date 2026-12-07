"""Independent inputs per round; public Python API timing, balanced four-way Latin orders.
Default 45 + 7 prior cases; --only selects diagnostics. Preserves checkpoints on failure.
"""
import argparse, itertools, json, os, sys
from pathlib import Path
from statistics import median, geometric_mean
from time import perf_counter_ns
import native_r4_compare as prev
old=prev.old; g=old.general; bench=old.bench
modes=('v00','qk12_pe_cv','native_batch_r4','native_batch_r5')
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--only',nargs='+');p.add_argument('--panels',action='store_true',help='compare R5 and R5 with short multi-head panels');p.add_argument('--windows',action='store_true');p.add_argument('--final',action='store_true');p.add_argument('--close',action='store_true',help='old final vs candidate, keeping production DLL unchanged');args=p.parse_args();global modes
    if args.panels:modes=('v00','qk12_pe_cv','native_batch_r5','native_batch_r5panels')
    if args.windows:modes=('v00','qk12_pe_cv','native_batch_r5panels','native_batch_r5windows')
    if args.final:modes=('v00','qk12_pe_cv','native_batch_r5panels','native_batch_final')
    if args.close:modes=('v00','qk12_pe_cv','native_batch_final','native_batch_close')
    out=args.out; partial=out.with_suffix('.partial.json');assert not out.exists() and not partial.exists();g.prepare(True)
    import numpy as np, candidate, baseline
    hw=bench.hardware_metadata();assert hw['cpu_affinity']==list(range(20)) and bench.openblas_thread_limit(np)==20
    hashfiles=[g.SRC/f for f in ('candidate.py','_native_batch.py','native_batch_r4.dll','native_batch_r5.dll','baseline.py')];hashfiles+=list((g.SRC/'native').glob('*.hpp'))+[g.SRC/'native/batch.cpp',Path(__file__)];manifest=lambda:{str(f.relative_to(g.ROOT)):prev.sha(f) for f in hashfiles}; hashes=manifest()
    if args.panels:hashfiles.append(g.SRC/'native_batch_r5panels.dll'); hashes=manifest()
    if args.windows:hashfiles.extend(g.SRC/f for f in ('native_batch_r5panels.dll','native_batch_r5windows.dll')); hashes=manifest()
    if args.final:hashfiles.extend([g.SRC/'native/r5_dispatch.cpp',*(g.SRC/f for f in ('native_batch_final.dll','native_batch_r5panels.dll','native_batch_r5windows.dll'))]);hashes=manifest()
    if args.close:hashfiles.extend([g.SRC/'native/close_entry.cpp',*(g.SRC/f for f in ('native_batch_final.dll','native_batch_close.dll','native_batch_r5panels.dll','native_batch_r5windows.dll','fused_tiles.dll'))]);hashes=manifest()
    os.environ['SDPA_KERNEL']=modes[-1]; checks={'general':g.correctness(np,candidate.sdpa),'semantic':old.semantic_checks(np,candidate.sdpa),'entry':g.batch_probe(np,candidate.sdpa)}; print(checks['entry'],flush=True)
    reg=(*old.BASE,*old.DIRECTED,*prev.EXTRA);data=dict(complete=False,cases=[],hardware=hw,hashes=hashes,numpy=np.__version__,python=sys.version,checks=checks)
    # Four rotations of a Williams order, then their reversals. Each mode occupies each slot twice.
    orders=[tuple(modes[(v+r)%4] for v in (0,1,3,2)) for r in range(4)];orders+= [x[::-1] for x in orders];
    for ix,c in enumerate(reg):
        if args.only and c[0] not in args.only:continue
        warm=[]; tr=[]
        for i in range(10):
            seed=old.SEED+100*ix+i;free=bench.available_memory();est=bench.memory_estimate(c,stride=2 if c[0]=='stress_strided128' else 1);assert free and est<min(free*.75,free-(2<<30));a,o=old.inputs(np,c,seed);msk=o['attn_mask']; inputs=a if msk is None else (*a,msk);hs=[g.digest(np,x) for x in inputs];ref,empty=old.reference(np,a,o,c[1]);times={};errs={};order=orders[(ix+i-2)%8]
            for m in order:
                os.environ['SDPA_KERNEL']=m; fn=baseline.sdpa if m=='v00' else candidate.sdpa
                start=perf_counter_ns();got=fn(*a,**o);times[m]=perf_counter_ns()-start
                bench.check_output(np,got,ref,());assert not np.any(got[np.broadcast_to(empty,got.shape[:-1])]!=0);errs[m]=float(np.max(np.abs(got-ref))); del got
            assert hs==[g.digest(np,x) for x in inputs];(warm if i<2 else tr).append(dict(seed=seed,order=order,ns=times,err=errs,input_sha256=hs));del ref,a,o,msk,inputs
        med={m:median(t['ns'][m] for t in tr)/1e6 for m in modes}; row=dict(name=c[0],shape=c[1],median_ms=med,trials=tr,warmups=warm);data['cases'].append(row);tmp=partial.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(partial);print(c[0],med,flush=True)
    assert hashes==manifest();data['complete']=True;partial.write_text(json.dumps(data));partial.rename(out)
if __name__=='__main__':main()
