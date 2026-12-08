"""Isolated official G1 case1 FFN BF16 validation. Run on AutoDL using env/bin/python."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PIN = '3e198de68de55f93f24b3ad623dd499390aaee45'
CASE = Path('unitree_g1_pack_camera/case1')
LAUNCH = 'run_world_model_interaction.sh'
REF = 'unitree_g1_pack_camera_case1.mp4'
PRED = Path('output/inference/0_full_fs6.mp4')
CONFIG = Path('configs/inference/world_model_interaction.yaml')
ENTRY = Path('scripts/evaluation/world_model_interaction.py')
BASE = 'g1-case1-rerun.sZXNbg'


def seconds(log):
    times = re.findall(r'^real\s+(\d+)m(\d+(?:\.\d+)?)s\s*$', log, re.M)
    if len(times) != 1:
        raise ValueError(f'Expected one official real time, got {times}')
    m, s = times[0]
    value = 60 * int(m) + float(s)
    if value <= 0:
        raise ValueError('Invalid real time')
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def patch_entry(text):
    anchor = '    model = model.cuda(gpu_no)\n'
    if text.count(anchor) != 1:
        raise ValueError('Unexpected inference setup; not patching')
    return text.replace(anchor, anchor + '''    # Inference only: same 66 BF16 linears as the paired microbenchmark.
    from wma_ffn_bf16 import prepare as prepare_bf16_ffn
    if torch.is_autocast_enabled() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Unexpected BF16 runtime")
    with torch.no_grad():
        entries, counts, _ = prepare_bf16_ffn(model.model.diffusion_model, torch)
        for layer, forward, _ in entries:
            layer.forward = forward
    print(f"BF16_ACTIVE linears={len(entries)} counts={counts} matmul_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)
''')


def frame_count(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (320, 512):
                raise ValueError(f'Unexpected resolution in {path}: {frame.shape}')
            count += 1
    finally:
        cap.release()
    return count


def checked_log(cmd, cwd, env, log):
    with log.open('xb') as fp:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            while chunk := p.stdout.read1(16384):
                fp.write(chunk); fp.flush()
                sys.stdout.buffer.write(chunk); sys.stdout.buffer.flush()
            if p.wait():
                raise RuntimeError(f'Command failed ({p.returncode}); see {log}')
        finally:
            p.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    src = root/'src'; base = root/BASE; old = src/CASE
    helper = Path(__file__).resolve().with_name('wma_ffn_bf16.py')
    gt, pred = old/REF, old/PRED
    for f in (helper, old/LAUNCH, gt, pred, base/'launcher.log',base/'psnr_result.json',
              base/'gpu.csv',src/CONFIG,src/'ckpts/unifolm_wma_dual.ckpt'):
        if not f.is_file() or not f.stat().st_size:
            raise FileNotFoundError(f)
    if Path(sys.executable).parent != root/'env/bin':
        raise RuntimeError('Use the original env/bin/python')
    if subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip() != PIN:
        raise ValueError('Wrong upstream revision')
    subprocess.run(['git','-C',src,'diff','--quiet','HEAD','--','scripts','src/unifolm_wma'],check=True)
    original_s = seconds((base/'launcher.log').read_text(errors='replace'))
    base_score = json.loads((base/'psnr_result.json').read_text())
    if Path(base_score['pred_video']).resolve() != pred.resolve() or Path(base_score['gt_video']).resolve() != gt.resolve():
        raise ValueError('Baseline score paths do not match')
    scorers = [f for assets in root.glob('asc-assets.*') for f in assets.rglob('psnr_score_for_challenge.py')]
    if len(scorers) != 1:
        raise ValueError(f'Expected one scorer, got {scorers}')
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)
    if list(csv.reader(gpu.splitlines())) != list(csv.reader((base/'gpu.csv').read_text().splitlines())):
        raise ValueError('GPU/driver no longer matches baseline')
    if frame_count(gt) != 176 or frame_count(pred) != 176:
        raise ValueError('Expected complete 176-frame reference and baseline')
    run = Path(tempfile.mkdtemp(prefix='g1-ffn-official.',dir=root)); work = run/'src'; case = work/CASE
    print(f'VALIDATION_DIR: {run}',flush=True)
    # Private checkout: publishing or altering the existing baseline tree is unnecessary.
    subprocess.run(['git','clone','--quiet','--local','--no-checkout',src,work],check=True)
    subprocess.run(['git','-C',work,'checkout','--quiet','--detach',PIN],check=True)
    shutil.copyfile(src/CONFIG,work/CONFIG)
    (work/'ckpts').mkdir(exist_ok=True)
    (work/'ckpts/unifolm_wma_dual.ckpt').symlink_to(src/'ckpts/unifolm_wma_dual.ckpt')
    shutil.copytree(old,case,ignore=shutil.ignore_patterns('output','output.log','psnr_result.json'))
    if digest(case/LAUNCH)!=digest(old/LAUNCH) or digest(case/REF)!=digest(gt):
        raise ValueError('Case copy differs')
    entry = work/ENTRY; entry.write_text(patch_entry(entry.read_text()))
    shutil.copyfile(helper,entry.parent/helper.name)
    (run/'entry.patch').write_bytes(subprocess.check_output(['git','-C',work,'diff','--',ENTRY]))
    (run/'gpu.csv').write_text(gpu)
    env = dict(os.environ, PATH=str(root/'env/bin')+':'+os.environ['PATH'], HF_HUB_OFFLINE='1',
               HF_HUB_CACHE='/root/.cache/huggingface/hub',LC_ALL='C')
    checked_log(['timeout','--kill-after=30s','30m','bash','-o','pipefail',str(case/LAUNCH)],work,env,run/'launcher.log')
    log = (run/'launcher.log').read_text(errors='replace'); optimized_s = seconds(log)
    if log.count('BF16_ACTIVE linears=66 ') != 1:
        raise ValueError('No unique 66-linear activation marker')
    if frame_count(case/PRED) != 176:
        raise ValueError('Optimized output is not complete')
    scorefile = run/'psnr_result.json'
    checked_log([sys.executable,str(scorers[0]),'--gt_video',str(gt),'--pred_video',str(case/PRED),
                 '--output_file',str(scorefile)],work,env,run/'scoring.log')
    psnr = float(json.loads(scorefile.read_text())['psnr'])
    if not math.isfinite(psnr):
        raise ValueError('Unexpected nonfinite score')
    result = dict(case='unitree_g1_pack_camera/case1', upstream_commit=PIN,
                  launcher_sha256=digest(case/LAUNCH), helper_sha256=digest(helper), reference_sha256=digest(gt),
                  optimized_mp4_sha256=digest(case/PRED), baseline_psnr=float(base_score['psnr']),
                  optimized_psnr=psnr, original_real_s=original_s, optimized_real_s=optimized_s,
                  saved_s=original_s-optimized_s, speedup=original_s/optimized_s,
                  saved_pct=100*(1-optimized_s/original_s), frames=176, psnr_pass=psnr>=25,
                  valid_speedup=psnr>=25 and optimized_s<original_s)
    text = json.dumps(result,indent=2); (run/'comparison.json').write_text(text+'\n'); print(text)
    print('FFN_CASE_DONE:',run/'comparison.json',flush=True)


if __name__=='__main__':
    main()
