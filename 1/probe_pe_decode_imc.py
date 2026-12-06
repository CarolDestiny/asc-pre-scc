"""Measure package DRAM CAS traffic for the full CV decode call on one hot input.

Run `collect --session NEW_DIRECTORY` through sdpa_pe20_bench_lock.py. After
that process exits, run `report --session DIRECTORY --output NEW_JSON` outside
the lock. Only the installed vtune.exe is launched with the Windows runas verb.
Collector attaches to this normal-privilege Python. A fixed burst fits strictly
inside each collection. The report verifies both boundaries before dividing
by the integer call count. Idle subtraction uses the whole collection time.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes as C
from ctypes import wintypes as W
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from unittest.mock import patch

from bench_pe import Affinity, fingerprints, observe
from bench_pe_100x import generate, reference
from bench_pe_keys_heads import load_pool, SHAPES
from bench_sdpa import THREAD_VARS, check_output

ROOT = Path(__file__).resolve().parent
VTUNE = Path('C:/Program Files (x86)/Intel/oneAPI/vtune/latest/bin64/vtune.exe')
EVENTS = [f'UNC_MC{i}_{direction}CAS_COUNT_FREERUN' for direction in ('RD', 'WR') for i in (0, 1)]
MODES = ('old', 'idle', 'new')


class ShellExecuteInfo(C.Structure):
    _fields_ = [('cbSize', W.DWORD), ('fMask', W.ULONG), ('hwnd', W.HWND), ('lpVerb', W.LPCWSTR),
                ('lpFile', W.LPCWSTR), ('lpParameters', W.LPCWSTR), ('lpDirectory', W.LPCWSTR),
                ('nShow', C.c_int), ('hInstApp', W.HINSTANCE), ('lpIDList', C.c_void_p),
                ('lpClass', W.LPCWSTR), ('hkeyClass', W.HKEY), ('dwHotKey', W.DWORD),
                ('hIcon', W.HANDLE), ('hProcess', W.HANDLE)]


def elevated_vtune(args, work=None):
    shell = C.WinDLL('shell32', use_last_error=True)
    kernel = C.WinDLL('kernel32', use_last_error=True)
    shell.ShellExecuteExW.argtypes = [C.POINTER(ShellExecuteInfo)]
    kernel.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
    kernel.WaitForSingleObject.restype = W.DWORD
    kernel.GetExitCodeProcess.argtypes = [W.HANDLE, C.POINTER(W.DWORD)]
    kernel.CloseHandle.argtypes = [W.HANDLE]
    info = ShellExecuteInfo(cbSize=C.sizeof(ShellExecuteInfo), fMask=0x40 | 0x100,
                            lpVerb='runas', lpFile=str(VTUNE), lpParameters=subprocess.list2cmdline(args), nShow=1)
    if not shell.ShellExecuteExW(C.byref(info)):
        raise C.WinError(C.get_last_error())
    def running():
        status = kernel.WaitForSingleObject(info.hProcess, 0)
        if status not in (0, 258):
            raise C.WinError(C.get_last_error())
        return status == 258
    try:
        if work and running():
            work(running)
    finally:
        # The caller keeps the exclusive window until the collector itself exits.
        waited = kernel.WaitForSingleObject(info.hProcess, 0xffffffff)
        code = W.DWORD()
        ok = kernel.GetExitCodeProcess(info.hProcess, C.byref(code))
        kernel.CloseHandle(info.hProcess)
        if waited != 0 or not ok:
            raise RuntimeError(f'Wait/GetExitCodeProcess failed, wait={waited}, rc={ok}')
        if code.value:
            raise RuntimeError(f'vtune {args[0]} exited with code {code.value} for {args[args.index("-r")+1]}')


def write_new(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def collect(args):
    session = args.session.resolve()
    session.mkdir()
    if C.windll.shell32.IsUserAnAdmin():
        raise RuntimeError('target must run without elevation')
    mask = (1 << 20)-1
    affinity = Affinity()
    if affinity.masks()[0] & mask != mask or not affinity.process(-1, mask) or affinity.masks()[0] != mask:
        raise RuntimeError('CPU 0..19 unavailable')
    for key in THREAD_VARS:
        os.environ[key] = '1'
    os.environ.update(SDPA_KERNEL='qk12_pe', PE_LAYOUT='interleaved')
    import numpy as np
    import candidate
    control = json.loads((ROOT/'results/pe-kh-decode-paired.json').read_text())
    case = control['cases']['decode100']
    paths = {'old': args.before.resolve(), 'new': args.after.resolve()}
    hashes = {tag: sha256(p.read_bytes()).hexdigest() for tag, p in paths.items()}
    if hashes != {'old': control['sha256']['before'], 'new': control['sha256']['after']}:
        raise ValueError('binary fingerprints differ from paired decode100')
    record = dict(vtune=str(VTUNE), pid=os.getpid(), shape=SHAPES['decode100'], seed=case['seed'],
                  hashes=hashes, paths={k:str(v) for k,v in paths.items()}, vtune_duration_s=20,
                  events=EVENTS, bytes_per_CAS=64, timings={}, cpu_set=list(range(20)),
                  candidate_sha256=sha256(Path(candidate.__file__).read_bytes()).hexdigest())
    with ExitStack() as stack:
        folder = stack.enter_context(tempfile.TemporaryDirectory(prefix='decode_imc_dlls_'))
        libs = {}
        for name, path in paths.items():
            libs[name], topology = load_pool(stack, folder, path, 20, 'before' if name=='old' else 'after')
            if bool(candidate._single_query_checked(libs[name])) != (name == 'new'):
                raise RuntimeError(f'unexpected checked decode interface on {name}')
        record['topology'] = topology
        arrays, attn_mask = generate(np, case['seed'], SHAPES['decode100'])
        record['input_sha256'] = fingerprints(arrays, attn_mask)
        if record['input_sha256'] != case['input_sha256']:
            raise ValueError('input differs from paired decode100')
        ref = reference(np, arrays, None, 'decode')
        expected = {}
        for name, lib in libs.items():
            with patch.object(candidate, '_pe_library', lambda: lib):
                routes = Counter()
                with observe(candidate, routes):
                    out = candidate.sdpa(*arrays)
                if routes['_pe_dispatch:True'] != 1:
                    raise RuntimeError(f'native route missing for {name}')
                check_output(np, out, ref, [])
                expected[name] = out.copy()
        record['output_sha256'] = {k:sha256(v).hexdigest() for k,v in expected.items()}
        for name in MODES:
            print(f'collect {name}', flush=True)
            intervals = []
            def burst(running):
                if name == 'idle':
                    return
                # Permit attach/startup on a fully initialized, resident target.
                # Report rejects any burst outside the actual VTune timestamps.
                time.sleep(6)
                if not running():
                    raise RuntimeError(f'{name} collector exited before the burst')
                with patch.object(candidate, '_pe_library', lambda: libs[name]):
                    for _ in range(80):
                        start = time.time_ns()
                        out = candidate.sdpa(*arrays)
                        intervals.append((start,time.time_ns()))
                if not np.array_equal(out,expected[name]):
                    raise RuntimeError(f'{name} output changed')
            if name != 'idle':
                with patch.object(candidate, '_pe_library', lambda: libs[name]):
                    for _ in range(3):
                        candidate.sdpa(*arrays)
            elevated_vtune(['-collect-with','runsa','-knob','event-config='+','.join(EVENTS),
                            '-knob','enable-stack-collection=false','-duration','20','-finalization-mode','none',
                            '-no-summary','-r',str(session/('r_'+name)),'-target-pid',str(os.getpid())], burst)
            record['timings'][name] = intervals
            write_new(session/(name+'-calls.json'), intervals)
        write_new(session/'windows.json', record)
        print('all collection windows closed', flush=True)


def summary_export(session, name):
    command = [VTUNE, '-report', 'summary', '-r', session/('r_'+name)]
    proc = subprocess.run(command, capture_output=True)
    if proc.returncode:
        raise RuntimeError(f'VTune report {name} exited {proc.returncode}: {os.fsdecode(proc.stderr)}')
    export = session/(name+'-stdout.txt')
    export.write_bytes(proc.stdout)
    return export


def parse_report(path, intervals, imc=True):
    b = path.read_bytes()
    text = b.decode('utf-16' if b.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig', errors='replace')
    def field(pattern):
        match = re.search(pattern,text,re.MULTILINE)
        if not match:
            raise ValueError(f'{path.name}: no match for {pattern}')
        return match.group(1)
    seconds = float(field(r'^\s*Elapsed Time:\s+([\d.]+)'))
    counts = {e:int(field(r'^\s*'+e+r'\s+(\d+)\s*$')) for e in EVENTS} if imc else {}
    stamp = field(r'^\s*Collection start time\s+(\d+:\d+:\d+ \d+/\d+/\d+ UTC)')
    # VTune dates may use local D/M or M/D order. The current collection
    # happened today; reject an ambiguous *instant* except equivalent dates.
    anchors = [(a+b)/2e9 for a,b in intervals] or [path.stat().st_mtime]
    dates = set()
    for fmt in ('%H:%M:%S %d/%m/%Y UTC','%H:%M:%S %m/%d/%Y UTC'):
        try:
            dates.add(datetime.strptime(stamp,fmt).replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            pass
    start = min(dates,key=lambda value:abs(value-anchors[0]))
    if intervals and (intervals[0][0]/1e9 <= start+1 or intervals[-1][1]/1e9 >= start+seconds-1):
        raise RuntimeError(f'{path.name}: full burst is not strictly inside the counter window with 1 s margins')
    return dict(seconds=seconds, reported_start=stamp, events=counts, calls=len(intervals),
                first_call_s_from_reported_start=intervals[0][0]/1e9-start if intervals else None,
                last_call_s_from_reported_start=intervals[-1][1]/1e9-start if intervals else None,
                package_bytes={k:64*sum(value for event,value in counts.items() if token in event)
                               for k,token in [('read','RDCAS'),('write','WRCAS')]})


def report(args):
    session = args.session.resolve()
    meta = json.loads((session/'windows.json').read_text())
    records = {}
    for name in MODES:
        export = summary_export(session, name)
        records[name] = parse_report(export, meta['timings'][name])
    idle = records['idle']
    rates = {k:v/idle['seconds'] for k,v in idle['package_bytes'].items()}
    for mode in ('old','new'):
        r = records[mode]
        if r['calls'] != 80:
            raise ValueError(f'{mode} missing complete calls')
        r['gross_bytes_per_call'] = {k:v/r['calls'] for k,v in r['package_bytes'].items()}
        r['idle_subtracted_bytes_per_call'] = {k:(v-rates[k]*r['seconds'])/r['calls'] for k,v in r['package_bytes'].items()}
    write_new(args.output, dict(meta=meta, windows=records, idle_bytes_per_s=rates,
        method='Package-wide IMC read/write CAS x64 bytes, full 20 s window minus duration-scaled resident idle, divided by 80 complete calls. Single collection per condition.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('collect','report'))
    parser.add_argument('--session',required=True,type=Path)
    parser.add_argument('--before',type=Path)
    parser.add_argument('--after',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.action == 'collect' and (args.session.exists() or not args.before or not args.after):
        parser.error('collect requires both DLLs and a new session directory')
    if args.action == 'report' and (not args.output or args.output.exists()):
        parser.error('report requires a new output document')
    try:
        (collect if args.action == 'collect' else report)(args)
    except Exception as exc:
        if args.session.is_dir():
            write_new(args.session/(args.action+'-failure.json'),dict(stage=args.action,error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
