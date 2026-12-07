"""Per-worker Windows QueryThreadCycleTime and elapsed callback ns (NOT FMA port counts)."""
import argparse,ctypes as C,json,os
from pathlib import Path
import native_r4_compare as prev

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);args=p.parse_args();assert not args.out.exists();prev.g.prepare(True)
    import numpy as np,candidate,_native_batch as binding
    lib=prev.load(prev.R4.with_name('native_batch_r5_profile.dll'),binding._library());binding._library=lambda:lib
    read=lib[2].r5_read_workers;buf=(C.c_longlong*(64*3))();read.argtypes=[C.POINTER(C.c_longlong)];read.restype=None;data={}
    for c in (*prev.old.BASE,*prev.old.DIRECTED):
        if c[0] not in ('heldout_odd','stress_width128','sparse_additive_block','shape_head16'):continue
        a,o=prev.old.inputs(np,c,720);got=candidate.sdpa(*a,**o);read(buf);st=prev.perf_counter_ns();
        for i in range(3):got=candidate.sdpa(*a,**o)
        elapsed=prev.perf_counter_ns()-st;read(buf);assert np.isfinite(got).all();data[c[0]]={'wall_ns_3_calls':elapsed,'by_cpu':[{'cpu':i,'cycles':buf[i*3],'elapsed_ns':buf[i*3+1],'worker_callbacks':buf[i*3+2]} for i in range(64) if buf[i*3+2]]};print(c[0],elapsed,len(data[c[0]]['by_cpu']))
    with args.out.open('x') as f:json.dump(data,f,indent=2)
if __name__=='__main__':main()
