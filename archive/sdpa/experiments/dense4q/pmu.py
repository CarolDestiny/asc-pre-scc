"""Serial, unprivileged VTune EBS; pass a NEW dense4q-pmu* results directory.
Raw results and the single bench.build DLL are retained there. Do not run during timings.
"""
import ctypes as C
import json
import os
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import bench

VT = Path('C:/Program Files (x86)/Intel/oneAPI/vtune/2026.6/bin64/vtune.exe')
HERE = Path(__file__).resolve().parent
FIXED = ['CPU_CLK_UNHALTED.THREAD', 'INST_RETIRED.ANY']
P = ['UOPS_DISPATCHED.PORT_'+x for x in ('0','1','2_3_10','4_9','5_11','6','7_8')]
P += ['FP_ARITH_INST_RETIRED.'+x for x in ('256B_PACKED_DOUBLE','128B_PACKED_DOUBLE','SCALAR_DOUBLE')]
P += ['FP_ARITH_DISPATCHED.PORT_'+x for x in ('0','1','5')]
E = ['UOPS_RETIRED.ALL','UOPS_RETIRED.FPDIV','ARITH.FPDIV_ACTIVE']
N = 2048
REPS = 80
MODES = ('fused_head','dense4share')


def write(path, data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)


def worker(tmp, cpu, mode, record, reps):
    assert mode in MODES and cpu in (2,8)
    k32 = C.windll.kernel32
    handle = C.c_void_p(-1)
    mask, system = C.c_size_t(), C.c_size_t()
    if not k32.SetProcessAffinityMask(handle, C.c_size_t(1<<cpu)):
        raise C.WinError()
    if not k32.GetProcessAffinityMask(handle,C.byref(mask),C.byref(system)) or mask.value != 1<<cpu:
        raise RuntimeError('affinity mismatch')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sys.path.insert(0,str(tmp))
    import numpy as np
    import candidate
    rng = np.random.default_rng(1148)
    src = [rng.uniform(-1,1,(N,64)).astype('f') for _ in range(3)]
    q, k, v = src[0].astype('d'),candidate._pack_native_keys(src[1]),src[2]
    y = np.empty_like(v)
    f = getattr(candidate._native_library(),mode)
    f.argtypes = candidate._native_head().argtypes
    f.restype = None
    args = (q.ctypes.data,k.ctypes.data,v.ctypes.data,None,0,0,N,N,0.125,0,12,y.ctypes.data)
    # Every invocation into this DLL is the selected head. Include the first
    # (cold) call in the denominator rather than claiming an excluded warmup.
    for _ in range(reps):
        f(*args)
    assert np.isfinite(y).all() and k32.GetCurrentProcessorNumber()==cpu
    write(record,dict(pid=os.getpid(),cpu=cpu,mask=mask.value,mode=mode,calls=reps,
                      seed=1148,packed_sha256=[bench.sha(x) for x in (q,k,v)],
                      output_sha256=bench.sha(y),numpy=np.__version__))


def run(out):
    assert out.parent == HERE.parents[1]/'results' and out.name.startswith('dense4q-pmu')
    out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        bench.build(tmp)
        paths = [tmp/n for n in ('candidate.py','baseline.py','unit.cpp','fused_avx2.dll')]
        write(out/'build.json',dict(revision=bench.REV,flags=bench.FLAGS,compiler=sp.check_output(['g++','--version'],text=True),
              sha256={p.name:bench.sha(p.read_bytes()) for p in paths+[HERE/'bench.py',HERE/'dense.inc']},
              is_admin=bool(C.windll.shell32.IsUserAnAdmin()),python=sys.version,vtune=sp.check_output([VT,'-version']).decode(errors='replace')))
        shutil.copy2(tmp/'fused_avx2.dll',out)
        # Avoid path encoding issues in collector startup by using an ASCII temporary working directory.
        for cpu,extra in ((2,P),(8,E)):
            for mode in MODES:
                case=f'cpu{cpu}-{mode}'
                app=[sys.executable,'-B',__file__,'worker',str(tmp),str(cpu),mode,str(tmp/(case+'.json')),str(REPS)]
                for name,events in [('full',FIXED+extra),('fixed',FIXED)]:
                    tag=case+'-'+name
                    r=tmp/tag
                    cmd=[str(VT),'-collect-with','runsa','-knob','event-mode=user','-knob','event-config='+','.join(events),'-no-follow-child','-no-summary','-r',str(r),'--',*app]
                    proc=sp.run(cmd,cwd=tmp,capture_output=True)
                    (out/(tag+'.stdout')).write_bytes(proc.stdout)
                    (out/(tag+'.stderr')).write_bytes(proc.stderr)
                    write(out/(tag+'.json'),dict(argv=cmd,returncode=proc.returncode))
                    print(tag,proc.returncode,(proc.stderr+proc.stdout).decode(errors='replace')[-1200:],flush=True)
                    if (tmp/(case+'.json')).exists():
                        shutil.move(tmp/(case+'.json'),out/(tag+'-worker.json'))
                    if r.exists(): shutil.move(r,out/tag)
                    if proc.returncode==0: break
                    if b'privilege' in proc.stderr.lower() or b'administrator' in proc.stderr.lower(): break


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],Path(sys.argv[5]),int(sys.argv[6]))
    else:
        run(Path(sys.argv[1]).resolve())
