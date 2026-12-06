"""Build the two-dimensional experiment with the 20-core layout and the frozen CV dispatcher."""
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def cv_header():
    # Both cuts call the identical pool in this DLL. Reuse the existing topology
    # budget and keep the historical, individually fingerprinted control intact.
    layout = (ROOT/'pe_pool.hpp').read_text()
    cv = (ROOT/'controls/pe_pool_cv.hpp').read_text()
    boundary = 'inline bool& in_worker()'
    if layout.count(boundary) != 1 or cv.count(boundary) != 1:
        raise RuntimeError('unexpected pool layout/dispatcher boundary')
    end = 'class Pool {'
    if layout.count(end) != 1 or cv.count(end) != 1:
        raise RuntimeError('unexpected pool API boundary')
    return layout.split(boundary)[0] + boundary + cv.split(boundary)[1].split(end)[0] + end + layout.split(end)[1]


def main():
    with tempfile.TemporaryDirectory(prefix='pe_tiles_build_') as tmp:
        d = Path(tmp)
        (d/'pe_pool.hpp').write_text(cv_header())
        for f in ('pe.cpp','fused.cpp','pe_keys_heads.inc','pe_queries.inc','pe_tiles.inc'):
            shutil.copyfile(ROOT/f, d/f)
        (d/'tiles.cpp').write_text('#include "pe.cpp"\n#include "pe_tiles.inc"\n')
        binary = d/'fused_tiles.dll'
        subprocess.run(['g++','-std=c++20','-O3','-mavx2','-mfma','-mstackrealign','-shared','-pthread','-static','-Wno-ignored-attributes',str(d/'tiles.cpp'),'-o',str(binary)],check=True)
        shutil.copyfile(binary,ROOT/binary.name)


if __name__ == '__main__': main()
