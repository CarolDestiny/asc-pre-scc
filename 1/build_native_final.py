"""Build the two final CPU kernels and their single-call dispatcher beside candidate.py."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent

def main():
    for flags, output in [('--short-panels','native_batch_r5panels.dll'),('--sparse-windows','native_batch_r5windows.dll')]:
        subprocess.run([sys.executable,str(ROOT/'build_native_batch.py'),flags,'--output',str(ROOT/output)],check=True)
    subprocess.run([sys.executable,str(ROOT/'build_close.py'),'--microheads','--output',str(ROOT/'native_batch_final.dll')],check=True)

if __name__=='__main__':main()
