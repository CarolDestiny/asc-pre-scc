"""Build opt-in closeout kernel beside the measured final and R5 workers."""
from pathlib import Path
import argparse, tempfile, shutil, subprocess
from build_pe_tiles import cv_header
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--head-only',action='store_true');p.add_argument('--microheads',action='store_true');p.add_argument('--output',type=Path,default=ROOT/'native_batch_close.dll');a=p.parse_args()
 with tempfile.TemporaryDirectory() as w:
    w=Path(w)
    for name in ('pe.cpp','fused.cpp','pe_keys_heads.inc','pe_queries.inc'):shutil.copy2(ROOT/name,w/name)
    for name in ['close_entry.cpp','r5_dispatch.cpp','dense4_batch.hpp','close_head.hpp','compact_bias.hpp']+([] if a.head_only else ['close_tiny.hpp','close_decode.hpp','close_stream.hpp','promote_heads.hpp','close_decode2.hpp'])+(['close_microheads.hpp'] if a.microheads else []):shutil.copy2(ROOT/'native'/name,w/name)
    (w/'pe_pool.hpp').write_text(cv_header());src=w/'pe.cpp';src.write_text(src.read_text().replace('#include "pe_queries.inc"','#include "dense4_batch.hpp"\n#include "pe_queries.inc"'))
    out=w/'close.dll';subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',*([] if a.head_only else ['-DCLOSE_TINY']),*(['-DUSE_MICROHEADS'] if a.microheads else []),str(w/'close_entry.cpp'),'-o',str(out)],check=True);shutil.copy2(out,a.output)
