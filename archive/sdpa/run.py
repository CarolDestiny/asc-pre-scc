"""Run archived SDPA scripts against an isolated copy of the current task."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ARCHIVE = Path(__file__).resolve().parent
ROOT = ARCHIVE.parents[1]
TASK = ROOT / '1'
LOCAL_DLLS = ROOT / 'local-archive' / 'freeze-local' / 'dlls'
DLLS = ('_sleef_exp.dll', '_streaming_mask.dll', 'fused_avx2.dll', 'fused_pe.dll', 'fused_tiles.dll')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-only', action='store_true', help='do not copy any local DLLs')
    parser.add_argument('script', help='Python script relative to archive/sdpa')
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    entry = (ARCHIVE / args.script).resolve()
    if args.script == 'bench_sdpa.py':
        script_path = Path(args.script)
    elif entry.is_relative_to(ARCHIVE) and entry.is_file() and entry.suffix == '.py' and entry != Path(__file__):
        script_path = entry.relative_to(ARCHIVE)
    else:
        parser.error('choose bench_sdpa.py or an archived Python script')
    git_dir = subprocess.check_output(['git', 'rev-parse', '--absolute-git-dir'], cwd=ROOT, text=True, encoding='utf-8').strip()
    env = dict(os.environ, GIT_DIR=git_dir, GIT_WORK_TREE=str(ROOT))
    with tempfile.TemporaryDirectory(prefix='sdpa_archive_') as folder:
        workspace = Path(folder) / '1'
        shutil.copytree(TASK, workspace, ignore=shutil.ignore_patterns('.venv', '__pycache__', '*.dll'))
        shutil.copytree(ARCHIVE, workspace, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        if not args.source_only:
            for name in DLLS:
                for source in (TASK / name, LOCAL_DLLS / name):
                    if source.is_file():
                        shutil.copy2(source, workspace / name)
                        break
        for name in ('sleef_exp.cpp', 'streaming_mask.cpp'):
            shutil.copy2(TASK / 'native' / name, workspace / 'experiments' / name)
        script = workspace / script_path
        return subprocess.run([sys.executable, '-B', '-X', 'utf8', str(script), *args.script_args], env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
