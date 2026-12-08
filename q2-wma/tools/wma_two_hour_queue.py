"""Run 3 G1 pairs, then one short Z1 pair if budget permits. Use external timeout."""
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

ASSET_PIN = 'ca15cc593b17e1c2874c36c209b9e526d53484b4'
QUEUE = [('unitree_g1_pack_camera', i, 11, 6) for i in (2, 3, 4)] + [('unitree_z1_dual_arm_stackbox', 1, 7, 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root.resolve()
    t0 = time.monotonic()
    src = root/'src'; helperdir = Path(__file__).resolve().parent
    tools = runpy.run_path(str(helperdir/'wma_validate_ffn.py'))
    helper = helperdir/'wma_ffn_bf16.py'
    baseline = root/tools['BASE']; prior = root/'g1-ffn-official.rb3nfdns/comparison.json'
    previous = json.loads(prior.read_text())
    if not previous['valid_speedup'] or tools['digest'](helper) != previous['helper_sha256']:
        raise ValueError('Missing verified G1 result or FFN implementation changed')
    if Path(sys.executable).parent != root/'env/bin':
        raise ValueError('Use the original environment')
    assets, = [p for p in root.glob('asc-assets.*') if (p/'.git').is_dir()]
    for repo, pin in ((src, tools['PIN']), (assets, ASSET_PIN)):
        if subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()!=pin:
            raise ValueError(f'Revision mismatch: {repo}')
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)
    if list(csv.reader(gpu.splitlines())) != list(csv.reader((baseline/'gpu.csv').read_text().splitlines())):
        raise ValueError('GPU or driver changed')
    scorer = assets/'psnr_score_for_challenge.py'
    if not scorer.is_file(): raise FileNotFoundError(scorer)
    paths = [f'{s}/case{i}' for s,i,_,_ in QUEUE]
    # Extend sparse checkout, never replace existing case1 or baseline outputs.
    subprocess.run(['git','-C',assets,'-c','http.version=HTTP/1.1','sparse-checkout','add',
                    *[f'/{p}/' for p in paths]], check=True, timeout=300)
    for (s,i,n,fs), name in zip(QUEUE,paths):
        d=assets/name; launcher=d/tools['LAUNCH']; ref=d/f'{s}_case{i}.mp4'
        if not launcher.is_file() or tools['frame_count'](ref)!=16*n:
            raise ValueError(f'Incomplete or unexpected case: {name}')
        txt=launcher.read_text()
        import re
        for flag,val in (('frame_stride',fs),('n_iter',n)):
            if not re.search(r'--'+flag+r'\s+'+str(val)+r'\b',txt): raise ValueError(f'{name}: unexpected {flag}')
    run=Path(tempfile.mkdtemp(prefix='representative-pairs.',dir=root))
    print('QUEUE_DIR:',run,flush=True); (run/'gpu.csv').write_text(gpu)
    env=dict(os.environ,PATH=str(root/'env/bin')+':'+os.environ['PATH'], LC_ALL='C',HF_HUB_OFFLINE='1',HF_HUB_CACHE='/root/.cache/huggingface/hub')
    for mode in ('original','bf16'):
        work=run/mode
        subprocess.run(['git','clone','--local','--quiet','--no-checkout',src,work],check=True)
        subprocess.run(['git','-C',work,'checkout','--quiet','--detach',tools['PIN']],check=True)
        shutil.copyfile(src/tools['CONFIG'],work/tools['CONFIG'])
        (work/'ckpts').mkdir(exist_ok=True); (work/'ckpts/unifolm_wma_dual.ckpt').symlink_to(src/'ckpts/unifolm_wma_dual.ckpt')
        if mode=='bf16':
            entry=work/tools['ENTRY']; entry.write_text(tools['patch_entry'](entry.read_text())); shutil.copyfile(helper,entry.parent/helper.name)
    pairs=[]
    def save():
        tmp=run/'pairs.tmp'; tmp.write_text(json.dumps(dict(existing_g1_case1=previous,pairs=pairs),indent=2)+'\n'); tmp.replace(run/'pairs.json')
    save()
    for (s,i,n,fs), name in zip(QUEUE,paths):
        if s!='unitree_g1_pack_camera' and 7200-(time.monotonic()-t0)<22*60:
            print('SKIP_OPTIONAL: less than 22 minutes remaining',flush=True); break
        ref=assets/name/f'{s}_case{i}.mp4'; rows={}
        for mode in ('original','bf16'):
            work=run/mode; case=work/name; shutil.copytree(assets/name,case,ignore=shutil.ignore_patterns('output','output.log','psnr_result.json'))
            if tools['digest'](case/tools['LAUNCH'])!=tools['digest'](assets/name/tools['LAUNCH']): raise ValueError('Launcher mismatch')
            log=case/'paired-launcher.log'; print(f'CASE_START: {name} {mode}',flush=True)
            tools['checked_log'](['bash','-o','pipefail',str(case/tools['LAUNCH'])],work,env,log)
            text=log.read_text(errors='replace'); sec=tools['seconds'](text)
            if text.count('BF16_ACTIVE linears=66 ')!=int(mode=='bf16'): raise ValueError('Incorrect activation marker')
            pred=case/f'output/inference/0_full_fs{fs}.mp4'; score=case/'paired-psnr.json'
            if tools['frame_count'](pred)!=n*16: raise ValueError('Incomplete output')
            tools['checked_log']([sys.executable,str(scorer),'--gt_video',str(ref),'--pred_video',str(pred),'--output_file',str(score)],work,env,case/'paired-score.log')
            psnr=float(json.loads(score.read_text())['psnr']);
            if not math.isfinite(psnr): raise ValueError('Nonfinite score')
            rows[mode]=dict(real_s=sec,psnr=psnr,frames=n*16,mp4_sha256=tools['digest'](pred))
        a,b=rows['original'],rows['bf16']; result=dict(case=name,**rows,speedup=a['real_s']/b['real_s'],psnr_pass=b['psnr']>=25,valid_speedup=b['psnr']>=25 and b['real_s']<a['real_s'])
        pairs.append(result); save(); print('PAIR_DONE:',json.dumps(result),flush=True)
    print('QUEUE_DONE:',run/'pairs.json',flush=True)


if __name__=='__main__': main()
