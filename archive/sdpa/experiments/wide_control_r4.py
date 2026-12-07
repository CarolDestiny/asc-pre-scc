"""Rebuild R3 control changing only general_head's by-value Bias to const ref.
The archived R3 DLL remains intact. Use this explicitly labelled control only for wide_d.
"""
import argparse,sys,tempfile,shutil,json
from pathlib import Path
import native_r4_compare as compare

def main():
    p=argparse.ArgumentParser();p.add_argument('--build',action='store_true');p.add_argument('--out',type=Path);args=p.parse_args();root=compare.ROOT
    control=root/'local-archive/native_batch_r3_wide_ref.dll'
    if args.build:
        src=root/'local-archive/native_batch_r3_src';import build_native_batch as build
        with tempfile.TemporaryDirectory() as tmp:
            sandbox=Path(tmp);shutil.copytree(src,sandbox/'native')
            for f in ('pe.cpp','fused.cpp','pe_keys_heads.inc','pe_queries.inc'):shutil.copy2(root/'1'/f,sandbox/f)
            h=sandbox/'native/general_compute.hpp';s=h.read_text();before='bool causal, Bias bias, Gemm gemm)';assert s.count(before)==1;h.write_text(s.replace(before,'bool causal, const Bias& bias, Gemm gemm)'))
            build.ROOT=sandbox;sys.argv=[sys.argv[0],'--output',str(control)];build.main()
        return
    g=compare.g;g.prepare(True);import numpy as np,candidate,_native_batch as binding
    old=compare.old; assert old.bench.hardware_metadata()['cpu_affinity']==list(range(20)) and old.bench.openblas_thread_limit(np)==20
    paths={'r3_ref':control,'r4':compare.R4};base=binding._library(); libs={k:compare.load(v,base) for k,v in paths.items()};loaders={k:(lambda x=x:x) for k,x in libs.items()};cases=[c for c in old.BASE if c[0]=='wide_d'];case,=cases;ix=old.BASE.index(case);tr=[];warm=[]
    for i in range(8):
        order=tuple(paths) if i%2==0 else tuple(reversed(paths));r=old.trial(np,candidate.sdpa,binding,loaders,case,old.SEED+100*ix+i,order,i>=2);(tr if i>=2 else warm).append(r);print(i,r['latency_ns'],flush=True)
    ms={k:compare.median(x['latency_ns'][k] for x in tr)/1e6 for k in paths};print(ms)
    with args.out.open('x') as f:json.dump(dict(complete=True,control='R3 rebuilt with general_head Bias passed by const reference',hashes={k:compare.sha(v) for k,v in paths.items()},median_ms=ms,warmups=warm,trials=tr),f,indent=2)
if __name__=='__main__':main()
