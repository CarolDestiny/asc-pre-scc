"""Recover the interrupted offline paired queue in place. Linux/AutoDL only."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

QUEUE = [('unitree_g1_pack_camera', i, 11, 6) for i in (2, 3, 4)] + [('unitree_z1_dual_arm_stackbox', 1, 7, 4)]


def locate(case, stride, frames, decode):
    files = sorted((case/'output').rglob(f'*_full_fs{stride}.mp4'))
    info = [(p, decode(p)) for p in files]
    print('VIDEO_CHECK:', [(str(p.relative_to(case)), n) for p,n in info], 'expected:', frames, flush=True)
    if len(info)>1:
        raise ValueError(f'Ambiguous full videos in {case}; not choosing or overwriting')
    return info[0][0] if info and info[0][1] == frames else None


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    run = parser.parse_args().run.resolve(); root = run.parent
    if not (run/'pairs.json').is_file(): raise ValueError('Need existing queue result directory')
    lock=(root/'.resume-pairs.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    tools=runpy.run_path(str(root/'wma_validate_ffn.py')); assets=root/'asc-assets.clean'
    if subprocess.run(['pgrep','-af','[w]ma_two_hour_queue[.]py']).returncode!=1:
        raise RuntimeError('Original queue is still active or process check failed')
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)
    if list(csv.reader(gpu.splitlines())) != list(csv.reader((run/'gpu.csv').read_text().splitlines())):
        raise ValueError('GPU or driver changed')
    saved=json.loads((run/'pairs.json').read_text()); prev=saved['existing_g1_case1']
    # queue.log was created before the queue started. Use its birth time if available.
    birth=int(subprocess.check_output(['stat','-c','%W',root/'queue.log'],text=True))
    start=birth if birth>0 else (run/'gpu.csv').stat().st_mtime
    deadline=start+7200
    env=dict(os.environ,PATH=str(root/'env/bin')+':'+os.environ['PATH'],HF_HUB_OFFLINE='1',HF_HUB_CACHE='/root/.cache/huggingface/hub',LC_ALL='C',GIT_ALLOW_PROTOCOL='file')
    def child(cmd, cwd, log):
        left=int(deadline-time.time())-5
        if left<1: raise RuntimeError('Original two-hour budget exhausted; results retained')
        tools['checked_log'](['timeout','--kill-after=5s',str(left),*cmd],cwd,env,log)
    def publish():
        temp=run/'pairs.resume.tmp'; temp.write_text(json.dumps(saved,indent=2)+'\n'); temp.replace(run/'pairs.json')
    for mode in ('original','bf16'):
        work=run/mode
        if subprocess.check_output(['git','-C',work,'rev-parse','HEAD'],text=True).strip()!=tools['PIN']:
            raise ValueError(f'Wrong checkout: {work}')
        if mode=='bf16' and tools['digest'](work/tools['ENTRY'].parent/'wma_ffn_bf16.py')!=prev['helper_sha256']:
            raise ValueError('BF16 helper changed')
    print('RESUME_DIR:', run, 'remaining_minutes:', round((deadline-time.time())/60,1),flush=True)
    for scenario,i,n,fs in QUEUE:
        name=f'{scenario}/case{i}'; source=assets/name; ref=source/f'{scenario}_case{i}.mp4'
        if any(row['case']==name for row in saved['pairs']):
            print('PAIR_ALREADY_RECORDED:',name,flush=True); continue
        if scenario!='unitree_g1_pack_camera' and deadline-time.time()<22*60 and not (run/'original'/name).exists():
            print('SKIP_OPTIONAL:',name,flush=True); break
        if tools['frame_count'](ref)!=n*16: raise ValueError(f'Invalid reference: {ref}')
        rows={}
        for mode in ('original','bf16'):
            work=run/mode; case=work/name; log=case/'paired-launcher.log'
            def verify_log():
                text=log.read_text(errors='replace'); sec=tools['seconds'](text)
                if text.count('BF16_ACTIVE linears=66 ')!=int(mode=='bf16') or 'Traceback (most recent call last)' in text:
                    raise ValueError(f'Unexpected launcher log: {log}')
                return sec
            pred=None
            if case.exists():
                if tools['digest'](case/tools['LAUNCH'])!=tools['digest'](source/tools['LAUNCH']):
                    raise ValueError('Launcher mismatch')
                pred=locate(case,fs,n*16,tools['frame_count'])
                if pred:
                    sec=verify_log(); print('REUSE_COMPLETE:',name,mode,sec,pred.name,flush=True)
                else:
                    # Archive once; never erase incomplete output or retry endlessly.
                    archive=run/'incomplete'/mode/name
                    if archive.exists() or deadline-time.time()<60:
                        raise RuntimeError(f'Incomplete output: {case}; not retrying again or beyond deadline')
                    archive.parent.mkdir(parents=True,exist_ok=True); case.rename(archive)
                    print('ARCHIVED_INCOMPLETE:',archive,flush=True)
            if pred is None:
                if deadline-time.time()<60: raise RuntimeError('Budget exhausted; not starting another launcher')
                shutil.copytree(source,case,ignore=shutil.ignore_patterns('output','output.log','psnr_result.json'))
                if tools['digest'](case/tools['LAUNCH'])!=tools['digest'](source/tools['LAUNCH']): raise ValueError('Launcher mismatch')
                print('CASE_START:',name,mode,flush=True)
                child(['bash','-o','pipefail',str(case/tools['LAUNCH'])],work,log)
                sec=verify_log(); pred=locate(case,fs,n*16,tools['frame_count'])
                if pred is None: raise RuntimeError(f'No complete final video: {case}')
            # Fresh scoring output tied to exactly the video just decoded; do not touch old score files.
            scores=Path(tempfile.mkdtemp(prefix='resume-score.',dir=case)); score=scores/'psnr.json'
            child([sys.executable,str(assets/'psnr_score_for_challenge.py'),'--gt_video',str(ref),'--pred_video',str(pred),'--output_file',str(score)],work,scores/'score.log')
            psnr=float(json.loads(score.read_text())['psnr'])
            if not math.isfinite(psnr): raise ValueError(f'Invalid PSNR {score}')
            rows[mode]=dict(real_s=sec,psnr=psnr,frames=n*16,mp4_sha256=tools['digest'](pred),pred_video=str(pred),score_file=str(score))
        a,b=rows['original'],rows['bf16']; result=dict(case=name,**rows,speedup=a['real_s']/b['real_s'],psnr_pass=b['psnr']>=25,valid_speedup=b['psnr']>=25 and b['real_s']<a['real_s'])
        saved['pairs'].append(result); publish(); print('PAIR_DONE:',json.dumps(result),flush=True)
    print('QUEUE_DONE:',run/'pairs.json',flush=True)


if __name__=='__main__': main()
