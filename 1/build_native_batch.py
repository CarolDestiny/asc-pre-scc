"""Build the opt-in whole-batch DLL using the same P/E CV pool as bench.cmd."""
from pathlib import Path
import shutil
import subprocess
import tempfile
from build_pe_tiles import cv_header

ROOT=Path(__file__).resolve().parent

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'native_batch_r5.dll')
    parser.add_argument('--profile', action='store_true', help='instrument stages in a separate diagnostic DLL')
    parser.add_argument('--short-panels',action='store_true',help='enable experimental shared multi-head query panels')
    parser.add_argument('--sparse-windows',action='store_true',help='also try verified contiguous visible windows')
    args=parser.parse_args()
    if args.sparse_windows:args.short_panels=True
    if args.profile and args.output.resolve()==(ROOT/'native_batch.dll').resolve():
        parser.error('specify a separate --output for the diagnostic DLL')
    with tempfile.TemporaryDirectory() as work:
        d=Path(work)
        for name in ('pe.cpp','fused.cpp','pe_keys_heads.inc','pe_queries.inc'):
            shutil.copyfile(ROOT/name,d/name)
        for src in [ROOT/'native'/'batch.cpp', *(ROOT/'native').glob('*.hpp')]:
            shutil.copyfile(src,d/src.name)
        (d/'pe_pool.hpp').write_text(cv_header())
        p=d/'pe.cpp'; s=p.read_text(); marker='#include "pe_queries.inc"'; assert s.count(marker)==1
        p.write_text(s.replace(marker,'#include "dense4_batch.hpp"\n'+marker))
        p=d/'pe_queries.inc'; s=p.read_text(); marker='    pool.run([&](int w){\n        const bool nearest='; assert s.count(marker)==1
        p.write_text(s.replace(marker,'''    if(!mask && !causal && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST){
        auto tiles=pool.boundaries(lq/8,nullptr);
        pool.run([&](int w){ auto s=tiles[w]; alignas(32) double query[8*64];
          for(int tile=s.begin;tile<s.end;tile+=s.step){
            int i=tile*8; for(int h=0;h<8;++h) widen(q+ptrdiff_t(i+h)*64,query+64*h);
            dense<3>(query,classes[0].keys.get(),v,8,keys,scale,out+ptrdiff_t(i)*64);
          }
        }); return 1;
    }
'''+marker))
        out=d/'native_batch.dll'
        subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',*(['-DR4_PROFILE'] if args.profile else []),*(['-DR5_SHORT_PANELS'] if args.short_panels else []),*(['-DR5_WINDOWS'] if args.sparse_windows else []),str(d/'batch.cpp'),'-o',str(out)],check=True)
        shutil.copyfile(out,args.output)

if __name__=='__main__':main()
