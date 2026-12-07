"""Build the isolated cross-head SIMD/dispatch probe or run paired full-call tests on CPU0–19."""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

from _paths import PROFILING, ROOT
from bench_pe_keys_heads import load_pool, scan, SHAPES
import bench_pe as pe
import bench_sdpa as bench
from build_pe_tiles import cv_header


def build(args):
    if args.output.exists():
        raise ValueError('new output DLL path required')
    with tempfile.TemporaryDirectory(prefix='cross_heads_build_') as tmp:
        d=Path(tmp)
        for name in ('fused.cpp','pe.cpp','pe_queries.inc','pe_keys_heads.inc'):
            shutil.copyfile(args.source/name,d/name)
        if (args.source/'pe_pool.hpp').is_file() and args.source != ROOT:
            shutil.copyfile(args.source/'pe_pool.hpp',d/'pe_pool.hpp')
        else:
            (d/'pe_pool.hpp').write_text(cv_header())
        shutil.copyfile(PROFILING/'probe_pe_cross_heads.inc',d/'probe_pe_cross_heads.inc')
        src=d/'pe_keys_heads.inc'
        source=src.read_text(encoding='utf-8')
        cross_dispatch='''if (pe_cross_probe::mode==1 && count%4==0 && lq==4 && lk==8 && !mask && !causal)
                return pe_cross_probe::run(q,k,v,count,scale,out);
            '''
        patches=[('namespace pe_kh {','#include "probe_pe_cross_heads.inc"\nnamespace pe_kh {')]
        if 'if (count<=256 && lq==4' in source:
            patches.append(('if (count<=256 && lq==4',cross_dispatch+
                            'if ((pe_cross_probe::mode==2 || (pe_cross_probe::mode!=3 && count<=256)) && lq==4'))
        else:
            patches.extend([
                ('if (dense4x8 && (count<=1024 || count>=25600))',cross_dispatch+
                 'if (dense4x8 && (pe_cross_probe::mode==2 || (pe_cross_probe::mode==0 && (count<=1024 || count>=25600))))'),
                ('if (count>=25600) {','if (pe_cross_probe::mode==0 && count>=25600) {'),
            ])
        for key,replacement in patches:
            if source.count(key)!=1:
                raise ValueError('expected production dispatch marker once: '+key)
            source=source.replace(key,replacement)
        src.write_text(source,encoding='utf-8')
        subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread',
                        '-static','-Wno-ignored-attributes',str(d/'pe.cpp'),'-o',str(args.output)],check=True)


def run(args):
    if args.output.exists() or args.rounds<2 or args.rounds%2:
        raise ValueError('use a fresh output and an even number of rounds >= 2')
    for env in bench.THREAD_VARS:
        os.environ[env]='1'
    os.environ.update(PE_LAYOUT='interleaved',SDPA_KERNEL='qk12_pe')
    mask=(1<<20)-1
    affinity=pe.Affinity()
    if affinity.masks()[0]&mask!=mask or not affinity.process(-1,mask):
        raise RuntimeError('requires CPU0-19')
    import numpy as np
    import candidate
    SHAPES.update({f'heads{n}x':(n//32,32,4,8,64,64) for n in (512,1024,4096)})
    trials=[]
    with tempfile.TemporaryDirectory(prefix='cross_heads_timing_') as tmp, ExitStack() as stack:
        libs={}
        for label,mode in [('production',0),('cross',1),('direct',2),('pool',3)]:
            lib,topo=load_pool(stack,tmp,args.production if mode==0 else args.probe,20,label)
            if mode:
                lib.pe_cross_probe_mode.argtypes=[C.c_int]
                lib.pe_cross_probe_mode.restype=None
                lib.pe_cross_probe_mode(mode)
            libs[label]=lib
        for seed in args.seeds:
            for pair,cases in [(('production','cross'),['heads','heads100']),
                               (('direct','pool'),['heads','heads512x','heads1024x','heads4096x'])]:
                cases_data=scan({20:dict(before=libs[pair[0]],after=libs[pair[1]])},cases,[20],args.rounds,seed)
                for c in cases_data.values():
                    samples=c['ns_trials']
                    a=[t['ns'] for t in samples if t['variant']=='before']
                    b=[t['ns'] for t in samples if t['variant']=='after']
                    c['paired_median_before_over_after']=statistics.median(x/y for x,y in zip(a,b))
                    c['pair_wins_after']=sum(x>y for x,y in zip(a,b))
                trials.append(dict(seed=seed,before=pair[0],after=pair[1],cases=cases_data))
        data=dict(rounds=args.rounds,workers=topo,method='Resident identical input per seed; alternate paired order; full Python sdpa includes input validation, AoS-to-lanes transposition, output transpose and dispatch. Production/cross: direct <=256 and CV20 otherwise; direct/pool: force production direct head4x8 / pooled tiny_head<8>.',
                  numpy=np.__version__,blas_threads=pe.blas_limit(np),samples=trials,
                  sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (args.production,args.probe,Path(candidate.__file__),Path(__file__),PROFILING/'probe_pe_cross_heads.inc')})
    args.output.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    b=sub.add_parser('build'); b.add_argument('--source',type=Path,default=ROOT); b.set_defaults(func=build)
    r=sub.add_parser('run'); r.add_argument('--production',type=Path,required=True); r.add_argument('--probe',type=Path,required=True)
    r.add_argument('--rounds',type=int,default=16); r.add_argument('--seeds',type=int,nargs='+',default=[84920,85370]); r.set_defaults(func=run)
    for parser in (b,r): parser.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.func(args)


if __name__=='__main__':
    main()
