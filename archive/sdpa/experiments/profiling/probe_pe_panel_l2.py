"""Compare full-call P-core L2 line fills with the 20480-square panel disabled/enabled.

Build the isolated CV target before taking the lock. Run collect through the
shared sdpa_pe20_bench_lock.py, then run report once the target has exited.
Each collect window contains a fixed number of complete calls with margins.
"""
import argparse
from collections import Counter
import ctypes as C
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

from probe_pe_decode_imc import elevated_vtune, parse_report, summary_export, write_new

from bench_pe import Affinity, fingerprints, observe
from bench_pe_100x import SHAPES, bind_cv, generate, reference
from bench_pe_panels import build
from bench_sdpa import THREAD_VARS, check_output

MODES = ('off', '8x128')
EVENT = 'L2_LINES_IN.ALL'


def prepare(folder):
    folder.mkdir()
    dll = build(folder)
    src = (folder/'pe_queries.inc').read_text()
    if 'std::strcmp(mask_mode,"0")!=0' not in src:
        raise RuntimeError('frozen target must treat PE_MASK_PARALLEL=0 as serial')
    write_new(folder/'build.json',dict(dll=str(dll), sha256=sha256(dll.read_bytes()).hexdigest(),
        sources={f.name:sha256(f.read_bytes()).hexdigest() for f in folder.iterdir() if f.suffix in ('.inc','.hpp','.cpp')}))


def collect(folder):
    if C.windll.shell32.IsUserAnAdmin():
        raise RuntimeError('privileged Python target')
    if (folder/'windows.json').exists() or any((folder/('r_'+m)).exists() for m in MODES):
        raise FileExistsError('collection requires fresh windows')
    affinity = Affinity()
    mask20 = (1<<20)-1
    if affinity.masks()[0]&mask20 != mask20 or not affinity.process(-1,mask20):
        raise RuntimeError('CPU 0..19 unavailable')
    for key in THREAD_VARS:
        os.environ[key] = '1'
    os.environ.update(SDPA_KERNEL='qk12_pe', PE_LAYOUT='interleaved', PE_MASK_PARALLEL='0')
    import numpy as np
    import candidate
    info = json.loads((folder/'build.json').read_text())
    dll = Path(info['dll'])
    if sha256(dll.read_bytes()).hexdigest() != info['sha256']:
        raise RuntimeError('CV binary changed')
    lib = C.CDLL(str(dll))
    bind_cv(lib)
    lib.choose_panel.argtypes = [C.c_char_p]
    lib.choose_panel.restype = None
    topology = (C.c_int*80)()
    try:
        if lib.pe_topology(topology,len(topology)) != 20 or list(topology)[::4] != list(range(20)) or list(topology)[3::4] != [0]*8+[1]*12:
            raise RuntimeError('20-core P/E topology mismatch')
        arrays, mask = generate(np,9040,SHAPES['periodic'])
        ref = reference(np,arrays,mask,'periodic')
        kwargs = dict(is_causal=True,attn_mask=mask)
        report = dict(build=info,topology=list(topology),shape=SHAPES['periodic'],seed=9040,
                      input_sha256=fingerprints(arrays,mask),PE_MASK_PARALLEL='0',event=EVENT,timings={})
        golden = None
        with patch.object(candidate,'_pe_library',lambda:lib):
            for mode in MODES:
                lib.choose_panel(mode.encode('ascii'))
                counts = Counter()
                with observe(candidate,counts):
                    out = candidate.sdpa(*arrays,**kwargs)
                if counts['_pe_dispatch:True'] != 1:
                    raise RuntimeError('query path mismatch')
                check_output(np,out,ref,[0])
                digest = sha256(out).hexdigest()
                if golden is not None and digest != golden:
                    raise RuntimeError('panel output mismatch')
                golden = digest
                for _ in range(3):
                    candidate.sdpa(*arrays,**kwargs)
                times = []
                def burst(running):
                    time.sleep(6)
                    if not running():
                        raise RuntimeError(f'{mode} collector exited before work')
                    for _ in range(40):
                        start = time.time_ns()
                        result = candidate.sdpa(*arrays,**kwargs)
                        times.append((start,time.time_ns()))
                    if not np.array_equal(out,result):
                        raise RuntimeError('timed output mismatch')
                print('collect',mode,flush=True)
                elevated_vtune(['-collect-with','runsa','-knob','event-config='+EVENT,
                    '-knob','enable-stack-collection=false','-duration','20','-finalization-mode','none',
                    '-no-summary','-r',str(folder/('r_'+mode)),'-target-pid',str(os.getpid())], burst)
                report['timings'][mode] = times
        report['output_sha256'] = golden
        write_new(folder/'windows.json', report)
    finally:
        lib.pe_shutdown()


def report(folder, output):
    meta = json.loads((folder/'windows.json').read_text())
    results = {}
    for mode in MODES:
        export = summary_export(folder, mode)
        stats = parse_report(export, meta['timings'][mode], imc=False)
        del stats['events'], stats['package_bytes']
        text = export.read_text(encoding='utf8',errors='replace')
        rows = re.findall(r'^\s*L2_LINES_IN\.ALL\s+([PE]-Core)\s+(\d+)\s+(\d+)\s+(\d+)',text,re.MULTILINE)
        events = {core:dict(count=int(count),samples=int(samples),sample_after=int(period)) for core,count,samples,period in rows}
        if 'P-Core' not in events or not events['P-Core']['samples'] or stats['calls'] != 40:
            raise RuntimeError('P-core event coverage or full-call count missing')
        stats.update(observed_core_events=events,p_lines_per_call=events['P-Core']['count']/stats['calls'])
        results[mode] = stats
    ratio = results['8x128']['p_lines_per_call']/results['off']['p_lines_per_call']
    write_new(output,dict(meta=meta,windows=results,panel_over_off=ratio,p_line_reduction=1-ratio,
        source='VTune summary core-type event count divided by exact complete calls; 1 row = one P-core L2 line fill; 64 bytes/line. E-core counters are only included if reported. One window per mode.'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('build','collect','report'))
    p.add_argument('--session',required=True,type=Path)
    p.add_argument('--output',type=Path)
    args = p.parse_args()
    folder = args.session.resolve()
    if args.action=='build':
        prepare(folder)
    elif args.action=='collect':
        collect(folder)
    else:
        if not args.output or args.output.exists():
            p.error('require a fresh output')
        report(folder,args.output)


if __name__=='__main__':
    main()
