"""One-shot local supervisor. Wait for the existing timer; only run missing cases if it exits early."""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE.parent / 'results'
OUT = RESULTS / 'native-final-public.json'
REPORT = OUT.with_suffix('.md')
STATUS = RESULTS / 'native-final-offline-status.json'

def status(phase, **fields):
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(phase=phase, supervisor_pid=os.getpid(), **fields)), encoding='utf8')
    tmp.replace(STATUS)

def run(script, *args):
    subprocess.run([sys.executable, '-X', 'utf8', '-u', str(HERE / script), *map(str,args)], cwd=ROOT, check=True)

def main(pid):
    os.chdir(ROOT)
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[C.c_uint32,C.c_int,C.c_uint32];kernel.OpenProcess.restype=C.c_void_p
    kernel.WaitForSingleObject.argtypes=[C.c_void_p,C.c_uint32];kernel.CloseHandle.argtypes=[C.c_void_p]
    handle=kernel.OpenProcess(0x100000,False,pid)
    status('waiting_for_existing_benchmark', benchmark_pid=pid)
    if handle:
        try:
            if kernel.WaitForSingleObject(handle,0xffffffff)!=0:raise C.WinError()
        finally:kernel.CloseHandle(handle)
    elif C.get_last_error()!=87:raise C.WinError(C.get_last_error())
    if not OUT.exists():
        import native_r4_compare as prev
        expected=[c[0] for c in (*prev.old.BASE,*prev.old.DIRECTED,*prev.EXTRA)]
        partial=OUT.with_suffix('.partial.json');first=json.loads(partial.read_text()) if partial.exists() else None
        completed=[] if first is None else [r['name'] for r in first['cases']]
        if completed!=expected[:len(completed)]:raise ValueError('checkpoint order mismatch')
        left=expected[len(completed):]
        if left:
            more=RESULTS/f'native-final-offline-remainder-{os.getpid()}.json'
            status('running_missing_cases',completed=len(completed),remaining=len(left))
            run('native_r5_accept.py','--final','--out',more,'--only',*left)
            d=json.loads(more.read_text());assert d['complete'] and [r['name'] for r in d['cases']]==left
            if first is None:first=d
            else:
                for k in ('hashes','numpy','python','checks','openblas_threads'):
                    if first.get(k)!=d.get(k):raise ValueError(f'checkpoint mismatch: {k}')
                if first['hardware']['cpu_affinity']!=d['hardware']['cpu_affinity']:raise ValueError('affinity changed')
                first['cases'].extend(d['cases'])
            first['offline_remainder_file']=more.name
        first['complete']=True; assert [r['name'] for r in first['cases']]==expected
        tmp=OUT.with_suffix('.merge.tmp');tmp.write_text(json.dumps(first));tmp.rename(OUT)
    d=json.loads(OUT.read_text());assert d['complete'] and len(d['cases'])==52
    # Unique staging path also avoids racing a summary already queued by the previous session.
    tmp=RESULTS/f'native-final-summary-{os.getpid()}.tmp';run('summarize_final.py',OUT,tmp)
    if REPORT.exists():
        if REPORT.read_bytes()!=tmp.read_bytes():raise ValueError('existing report differs')
        tmp.unlink()
    else:tmp.replace(REPORT)
    status('complete',cases=len(d['cases']),report=REPORT.name,results=OUT.name)

if __name__=='__main__':
    try:main(int(sys.argv[1]))
    except BaseException as exc:
        traceback.print_exc();status('failed',error=repr(exc));raise
