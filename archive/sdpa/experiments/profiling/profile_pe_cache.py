"""Normal-privilege VTune attach target. Stop marker ends the repeat loop."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import time

import _paths


def main():
    p=argparse.ArgumentParser();p.add_argument('exchange',type=Path);args=p.parse_args();d=args.exchange
    for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[v]='1'
    os.environ.update(SDPA_KERNEL='qk12_pe',PE_LAYOUT='interleaved')
    import numpy as np
    import candidate,bench_sdpa as bench
    from bench_pe import Affinity
    from bench_pe_100x import bind_cv,generate,reference,SHAPES
    assert Affinity().process(-1,(1<<20)-1)
    lib=candidate._tile_library();bind_cv(lib);candidate._pe_library=lambda:lib
    topo=(ctypes.c_int*80)();assert lib.pe_topology(topo,80)==20 and list(topo)[::4]==list(range(20))
    arrays,mask=generate(np,9040,SHAPES['periodic']); kw=dict(attn_mask=mask,is_causal=True)
    expected=reference(np,arrays,mask,'periodic');bench.check_output(np,candidate.sdpa(*arrays,**kw),expected,[0]);del expected
    (d/'ready.json').write_text(json.dumps(dict(pid=os.getpid(),topology=list(topo),seed=9040,shape=SHAPES['periodic'])))
    deadline=time.monotonic()+600; stop=d/'stop'; samples=[]
    # Run compute only while the collector is attaching/recording, idle during report generation.
    while time.monotonic()<deadline and not stop.exists():
        if not (d/'compute').exists():time.sleep(.05);continue
        start=time.time_ns();candidate.sdpa(*arrays,**kw);samples.append([start,time.time_ns()])
    (d/'calls.json').write_text(json.dumps(samples))

if __name__=='__main__':main()
