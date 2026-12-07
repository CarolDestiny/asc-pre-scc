"""Paired public calls. Reuses R3 oracles/inputs, never substitutes R3 output as reference."""
import argparse,ctypes as C,hashlib,json,sys
from pathlib import Path
from statistics import median, geometric_mean
from time import perf_counter_ns
import native_r3_compare as old

g=old.general; ROOT=old.ROOT
R3=ROOT/'local-archive/native_batch_r3_dc27587af07d.dll'; R4=ROOT/'1/native_batch_r4.dll'
EXTRA=(('split_odd_decode',(1,1,1,32769,67,39),'none',False,0),('split_short_query',(1,2,7,8193,65,33),'none',False,0),('many_tail_bool',(3,5,45,95,67,39),'boolean',False,0))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p,base):
    dll=C.CDLL(str(p)); f=dll.sdpa_batch; f.argtypes,f.restype=base[0].argtypes,base[0].restype
    return f,base[1],dll,base[3]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path);ap.add_argument('--profile',action='store_true'); ap.add_argument('--only',nargs='+');args=ap.parse_args()
    g.prepare(True);import numpy as np,candidate,_native_batch as binding
    hw=old.bench.hardware_metadata(); assert hw['cpu_affinity']==list(range(20)) and old.bench.openblas_thread_limit(np)==20
    paths={'r3':R3,'r4':R4}; hashes={m:sha(p) for m,p in paths.items()}; assert hashes['r3']=='dc27587af07d175af666712c35ef8b12253e3626a863a341e6f2b3445ef380ea'
    base=binding._library(); libs={m:load(p,base) for m,p in paths.items()}; loaders={m:(lambda t=t:t) for m,t in libs.items()};checks={}
    for m in paths:
        binding._library=loaders[m]; checks[m]={'general':g.correctness(np,candidate.sdpa),'semantic':old.semantic_checks(np,candidate.sdpa)}
    print('both correctness gates passed',flush=True)
    if args.profile:
        t=load(R4.with_name('native_batch_r4_profile.dll'),base); dll=t[2]; no=dll.r4_noop;no.argtypes=t[0].argtypes;no.restype=C.c_int
        view=(binding.View*4)();sz=(C.c_int64*6)();noop_args=(view,sz,0,0,1.,None,base[1]); ct=[]; public=[]
        a=old.bench.generate_inputs(np,42,(1,1,1,1,1,1)); binding._library=lambda:(no,*t[1:]);
        for r in range(9):
            st=perf_counter_ns()
            for i in range(2000):no(*noop_args)
            ct.append((perf_counter_ns()-st)/2000)
            st=perf_counter_ns()
            for i in range(2000):candidate.sdpa(*a)
            public.append((perf_counter_ns()-st)/2000)
        binding._library=lambda:t;metric=dll.r4_read_metrics;metric.argtypes=[C.POINTER(C.c_longlong)];metric.restype=None; buf=(C.c_longlong*10)(); prof={}
        for case in (*old.BASE,*EXTRA):
            if case[0] not in ('shape_short64','stress_width128','heldout_odd','split_short_query','decode','heads_4x8'):continue
            a,o=old.inputs(np,case,42);candidate.sdpa(*a,**o);metric(buf); st=perf_counter_ns(); candidate.sdpa(*a,**o);wall=perf_counter_ns()-st;metric(buf);prof[case[0]]={'wall_ns_instrumented':wall,'ns_summed_across_workers':list(buf)}
        data={'ctypes_noop_ns':median(ct),'public_noop_ns':median(public),'stages':['mask validation','scratch resize','pack+input validation','QK+scale+max','softmax weights','PV+final stores','split path','wide path','tiny/decode path','additive tile'],'diagnostic_sha256':sha(R4.with_name('native_batch_r4_profile.dll')),'cases':prof};print(json.dumps(data));
        if args.out:
            with args.out.open('x') as f:json.dump(data,f,indent=2)
        return
    if not args.out:return
    out=args.out; partial=out.with_suffix('.partial.json'); assert not out.exists() and not partial.exists();data={'complete':False,'hardware':hw,'threads':20,'python':sys.version,'numpy':np.__version__,'hashes':hashes,'checks':checks,'cases':[]}
    registry=(*old.BASE,*old.DIRECTED,*EXTRA)
    if args.only and not set(args.only)<={c[0] for c in registry}:raise ValueError(args.only)
    for ix,c in enumerate(registry):
        if args.only and c[0] not in args.only:continue
        warm=[];tr=[]
        for i in range(8):
            order=('r3','r4') if (ix+i)%2==0 else ('r4','r3');raw=old.trial(np,candidate.sdpa,binding,loaders,c,old.SEED+100*ix+i,order,i>=2); (warm if i<2 else tr).append(raw)
        ms={m:median(r['latency_ns'][m] for r in tr)/1e6 for m in paths};speed=ms['r3']/ms['r4']; data['cases'].append(dict(name=c[0],shape=c[1],median_ms=ms,speedup=speed,warmups=warm,trials=tr));tmp=partial.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(partial);print(c[0],ms,round(speed,3),flush=True)
    assert hashes=={m:sha(p) for m,p in paths.items()};data['complete']=True;partial.write_text(json.dumps(data,indent=2));partial.rename(out);print('geomean',geometric_mean(r['speedup'] for r in data['cases']))
if __name__=='__main__':main()
