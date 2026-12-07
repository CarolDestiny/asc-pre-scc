"""VTune EBS, Windows x64 i9-14900HX. Reserve the machine BEFORE running.
From repo root: .venv/Scripts/python -IB archive/sdpa/experiments/native_final_ports.py NEW_DIR --exclusive-slot
Probe only: append --probe-only. No elevation, driver installation or rebuild.
Cases exercise BOTH destinations of the actual final dispatcher. These are isolated
single-core module counts, not whole-call wall time or 20-core production metrics.
"""
import argparse
import csv
import ctypes as C
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve()
VT = Path('C:/Program Files (x86)/Intel/oneAPI/vtune/2026.6/bin64/vtune.exe')
FINAL = 'native_batch_final.dll'
# This manifest targets the promoted close_decode2 build, which computes decode in FINAL.
EXPECTED_FINAL = 'c1556486c63ef872485b23f29d618c3e6f14baf49c9729570a357b1d07c02de7'
ROUTES = {'head1': FINAL, 'decode': FINAL, 'heads4x8': FINAL,
          'panels': 'native_batch_r5panels.dll', 'windows': 'native_batch_r5windows.dll'}
MODULES = tuple(dict.fromkeys([FINAL, *ROUTES.values(), 'fused_tiles.dll']))  # reject unexpected fallback
FILES = [*MODULES, *(n+'.py' for n in ('candidate','_native_batch','_numpy_sdpa','_sleef_exp','_streaming_mask'))]
CLOCK = 'CPU_CLK_UNHALTED.THREAD'
UOPS = ['UOPS_DISPATCHED.PORT_'+s for s in ('0','1','2_3_10','4_9','5_11','6','7_8')]
FP = ['FP_ARITH_DISPATCHED.PORT_'+s for s in ('0','1','5')]
EVENTS = {2: [CLOCK,'INST_RETIRED.ANY',*UOPS,*FP],
          8: [CLOCK,'INST_RETIRED.ANY','UOPS_RETIRED.ALL','UOPS_RETIRED.FPDIV','ARITH.FPDIV_ACTIVE']}
SEED = 1148


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def cpu_classes():
    k = C.windll.kernel32
    size = C.c_ulong()
    k.GetSystemCpuSetInformation(None, 0, C.byref(size), None, 0)
    buf = C.create_string_buffer(size.value)
    if not k.GetSystemCpuSetInformation(buf, size, C.byref(size), None, 0):
        raise C.WinError()
    classes = {}
    off = 0
    while off < size.value:
        length, typ = struct.unpack_from('<II', buf.raw, off)
        require(length >= 8 and off+length <= size.value, 'bad SYSTEM_CPU_SET_INFORMATION')
        if typ == 0:
            group, logical, _, _, _, efficiency = struct.unpack_from('<HBBBBB', buf.raw, off+12)
            if group == 0:
                classes[logical] = efficiency
        off += length
    require(classes[2] == max(classes.values()) and classes[8] < classes[2], 'not CPU2=P and CPU8=E')
    return classes


def pin(cpu):
    k = C.windll.kernel32
    proc = C.c_void_p(-1)
    if not k.SetProcessAffinityMask(proc, C.c_size_t(1 << cpu)):
        raise C.WinError()
    mask, system = C.c_size_t(), C.c_size_t()
    if not k.GetProcessAffinityMask(proc, C.byref(mask), C.byref(system)):
        raise C.WinError()
    require(mask.value == 1 << cpu and k.GetCurrentProcessorNumber() == cpu, 'pin failed')
    return mask.value


def loaded(name):
    k = C.windll.kernel32
    k.GetModuleHandleW.restype = C.c_void_p
    h = k.GetModuleHandleW(name)
    if not h:
        return None
    buf = C.create_unicode_buffer(32768)
    require(0 < k.GetModuleFileNameW(C.c_void_p(h), buf, len(buf)) < len(buf), 'module path failed')
    return Path(buf.value).resolve()


def worker(site, src, cpu, case, calls, record):
    # Use the real python.exe, NOT the Windows venv launcher: -no-follow-child
    # must sample this PID. Append the caller venv's site-packages explicitly.
    mask_bits = pin(cpu)
    sys.path[:0] = [str(src), site]
    os.environ.update(SDPA_KERNEL='native_batch_final', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_DEFAULT_NUM_THREADS='1')
    os.environ.pop('PE_LAYOUT', None)
    import numpy as np
    import candidate
    rng = np.random.default_rng(SEED)
    b,h,m,n={'head1':(1,1,256,256),'heads4x8':(8,32,4,8),'decode':(1,1,1,65536)}.get(case,(1,4,256,256))
    q, k, v = [rng.uniform(-1,1,(b,h,length,64)).astype('f') for length in (m,n,n)]
    mask = np.ones((m,n), dtype=bool) if case in ('panels','windows') else None
    if case == 'windows':
        mask.fill(False)
        for i in range(0,256,8):
            j = ((i//8)%8)*32
            mask[i:i+8,j:j+32] = True
    elif case == 'panels':
        mask[:,1::4] = False  # first row > 1/3 visible: dispatcher selects panels
    arrays = [q,k,v] if mask is None else [q,k,v,mask]
    hashes = [digest(a) for a in arrays]
    for a in arrays:
        a.flags.writeable = False
    scores = (q.astype('d') @ k.astype('d').swapaxes(-1,-2)) / 8
    if mask is not None: scores = np.where(mask, scores, -np.inf)
    w = np.exp(scores-scores.max(axis=-1,keepdims=True))
    ref = (w / w.sum(axis=-1,keepdims=True)) @ v.astype('d')
    require(all(loaded(n) is None for n in MODULES), 'preloaded final or sibling')
    # First (cold) call is INCLUDED. No other call to this DLL in the worker.
    for i in range(calls):
        y = candidate.sdpa(q,k,v,attn_mask=mask)
        if i in (0,calls-1):
            require(y.shape == ref.shape and y.dtype == np.float32, 'invalid output type/shape')
            np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-6)
    require(hashes == [digest(a) for a in arrays], 'input mutated')
    paths = {n:loaded(n) for n in MODULES}
    for n,p in paths.items():
        require(p == (src/n if n in (FINAL,ROUTES[case]) else None), f'unexpected route: {paths}')
    require(C.windll.kernel32.GetCurrentProcessorNumber() == cpu, 'CPU changed')
    write(record, dict(pid=os.getpid(), exe=sys.executable,cpu=cpu,mask=mask_bits,case=case,calls=calls,
          shape=list(q.shape),seed=SEED,input_sha256=hashes,output_sha256=digest(y),
          max_abs_error=float(np.max(np.abs(y-ref))),numpy=np.__version__,
          module_paths={n:str(p) for n,p in paths.items() if p}))


def counts(report, w, module):
    data = csv.DictReader(io.StringIO(report), delimiter='\t')
    # One disjoint process/module aggregate, not a sum over a call tree.
    # CPU is restricted for the entire worker lifetime before final loads.
    rows = [r for r in data if r['PID'] == str(w['pid']) and
            r['Process'].lower() == Path(w['exe']).name.lower() and
            r['Module'].lower() == module and Path(r['Module Path']) == Path(w['module_paths'][module])]
    require(len(rows) == 1, 'expected exactly one matching PID/executable/module/path row')
    c = {e:int(rows[0]['Hardware Event Count:'+e]) for e in EVENTS[w['cpu']]}
    require(all(v >= 0 for v in c.values()) and c[CLOCK] > 0 and c['INST_RETIRED.ANY'] > 0, 'missing counts')
    result = dict(estimated_counts=c,calls_including_cold=w['calls'],cycles_per_call=c[CLOCK]/w['calls'],
                  events_per_module_unhalted_cycle={e:v/c[CLOCK] for e,v in c.items() if e != CLOCK})
    if w['cpu'] == 2:
        for events, key in [(FP,'fp_dispatch_share_pct'),(UOPS,'uop_dispatch_share_pct')]:
            total = sum(c[e] for e in events)
            require(total > 0, 'empty dispatch event group')
            result[key] = {e:100*c[e]/total for e in events}
        # Shares above are compositions, not port busy cycles or FMA-only counts.
    else:
        result['fp_port_share'] = None  # divider activity is NOT an E-core FMA-port measurement
    return result


def invoke(cmd, cwd, out, tag):
    cmd = list(map(str,cmd))
    p = sp.run(cmd,cwd=cwd,capture_output=True)
    (out/(tag+'.stdout')).write_bytes(p.stdout)
    (out/(tag+'.stderr')).write_bytes(p.stderr)
    write(out/(tag+'.json'),dict(argv=cmd,returncode=p.returncode))
    return p.returncode


def run(args):
    SRC = HERE.parents[3] / '1'  # only controller runs in the checkout
    out = args.out.resolve()
    out.mkdir()  # refuse to mix old and new results
    classes = cpu_classes()
    vt = str(args.vtune.resolve())
    py = sys._base_executable
    site = sysconfig.get_path('purelib')
    def manifest(base):
        return {n:digest((base/n).read_bytes()) for n in FILES}
    hashes = manifest(SRC)
    require(hashes[FINAL] == EXPECTED_FINAL, 'unexpected final DLL hash; do not sample')
    write(out/'manifest.json',dict(is_admin=bool(C.windll.shell32.IsUserAnAdmin()),
          version=sp.check_output([vt,'-version'],stderr=sp.STDOUT).decode(errors='replace'),
          python=sys.version,interpreter=py,site=site,efficiency_class_by_cpu=classes,
          sha256=hashes,collector_sha256=digest(HERE.read_bytes()),events=EVENTS))
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d).resolve()
        require(str(tmp).isascii(), 'set TEMP to an ASCII path for VTune')
        def collect(tag, events, app):
            raw = tmp/tag
            rc = invoke([vt,'-collect-with','runsa','-knob','event-mode=user','-knob',
                         'event-config='+','.join(events),'-no-follow-child','-no-summary',
                         '-r',raw,'--',py,'-I','-B',*app], tmp,out,tag)
            return rc,raw
        smoke = 'import ctypes as c,time; k=c.windll.kernel32; assert k.SetProcessAffinityMask(c.c_void_p(-1),c.c_size_t(4)); end=time.perf_counter()+1;\nwhile time.perf_counter()<end: sum(range(256))'
        rc,raw = collect('probe',[CLOCK],['-c',smoke])
        if raw.exists(): shutil.move(raw,out/'probe-raw')
        if rc or args.probe_only:
            write(out/'status.json',dict(probe_exit=rc,final_sampled=False))
            return rc
        # VTune's Windows path handling: stage byte-identical production binaries,
        # binding and imports together in ASCII paths; never rebuild or load siblings directly.
        src = tmp/'src'; src.mkdir()
        for n in FILES: shutil.copy2(SRC/n,src/n)
        require(hashes == manifest(src), 'staging hash mismatch')
        script = tmp/'native_final_ports.py'; shutil.copy2(HERE,script)
        # Do not let VTune relay a non-ASCII venv path as a target argument.
        site_file = tmp/'site.json'; write(site_file,site)
        signatures = {}
        all_counts = {}; failures = {}
        for cpu in (2,8):
            for case,module in ROUTES.items():
                tag = f'cpu{cpu}-{case}'
                rec = tmp/(tag+'-worker.json')
                calls = args.calls or {'head1':6000,'heads4x8':16000,'decode':1000,'panels':3000,'windows':12000}[case]
                rc,raw = collect(tag,EVENTS[cpu],[script,'worker',site_file,src,cpu,case,calls,rec])
                try:
                    require(rc == 0 and rec.is_file(), f'{tag}: collector or worker failed')
                    shutil.copy2(rec,out/rec.name)
                    w = json.loads(rec.read_text(encoding='utf-8'))
                    require((w['cpu'],w['mask'],w['calls'],w['case']) == (cpu,1<<cpu,calls,case), 'worker mismatch')
                    require(signatures.setdefault(case,w['input_sha256']) == w['input_sha256'], 'CPU inputs differ')
                    report = tmp/(tag+'.tsv')
                    rc = invoke([vt,'-report','hw-events','-r',raw,'-group-by','process,module',
                                 '-format','csv','-csv-delimiter','tab','-report-output',report],tmp,out,tag+'-report')
                    require(rc == 0, 'hw-events report failed')
                    shutil.copy2(report,out/report.name)
                    all_counts[tag] = counts(report.read_text(encoding='utf-8-sig'),w,module)
                except (ValueError, KeyError, OSError) as exc:
                    failures[tag]=str(exc)
                finally:
                    if raw.exists(): shutil.move(raw,out/tag)
        require(hashes == manifest(src) == manifest(SRC), 'binaries or bindings changed')
        write(out/'counts.json',all_counts)
        write(out/'status.json',dict(probe_exit=0,final_sampled=bool(all_counts),complete=not failures,failures=failures))
    return int(bool(failures))


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        _,_,site_file,src,cpu,case,calls,rec = sys.argv
        worker(json.loads(Path(site_file).read_text(encoding='utf-8')),Path(src),int(cpu),case,int(calls),Path(rec))
    else:
        p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument('out',type=Path); p.add_argument('--vtune',type=Path,default=VT)
        p.add_argument('--exclusive-slot',required=True,action='store_true',help='confirm coordinated idle machine')
        p.add_argument('--probe-only',action='store_true'); p.add_argument('--calls',type=int)
        args = p.parse_args(); require(args.calls is None or args.calls > 0,'calls must be positive')
        raise SystemExit(run(args))
