"""Peak process working set for same wide input in two clean Windows processes.
Not a latency benchmark. Touch inputs, then read OS counters before and after the call.
"""
import argparse,ctypes as C,json,subprocess,sys
from pathlib import Path
import native_r4_compare as compare

def memory():
    class Counters(C.Structure):
        _fields_=[('cb',C.c_uint32),('PageFaultCount',C.c_uint32)]+[(s,C.c_size_t) for s in ('peak_ws','ws','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    result=Counters();result.cb=C.sizeof(result); fn=C.windll.psapi.GetProcessMemoryInfo
    if not fn(C.c_void_p(-1),C.byref(result),result.cb):raise C.WinError()
    return {k:getattr(result,k) for k in ('ws','peak_ws','peak_pagefile')}

def child(mode):
    compare.g.prepare(True);import numpy as np,candidate,_native_batch as binding
    base=binding._library(); lib=compare.load({'r3':compare.R3,'r4':compare.R4}[mode],base);binding._library=lambda:lib
    q=np.empty((1,1,8192,8192),dtype='f4'); k=np.empty_like(q); v=np.empty((1,1,8192,16),dtype='f4');q.fill(1);k.fill(-1);v.fill(0.25)
    before=memory();got=candidate.sdpa(q,k,v);after=memory();assert np.all(got==.25);return dict(before=before,after=after,sha256=compare.sha({'r3':compare.R3,'r4':compare.R4}[mode]))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--child',choices=['r3','r4']);ap.add_argument('--out',type=Path);args=ap.parse_args()
    if args.child:print(json.dumps(child(args.child)))
    else:
        if not args.out or args.out.exists():ap.error('specify new --out')
        result={m:json.loads(subprocess.check_output([sys.executable,__file__,'--child',m],text=True)) for m in ['r3','r4']}
        with args.out.open('x') as f:json.dump(result,f,indent=2)
        print(result)
