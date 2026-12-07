"""Time only the original vs. revised NumPy mask application (not native SDPA)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import native_general_check as setup


def original(np):
    # Take the actual v00 statements, so the control is not a reconstruction.
    src = (setup.SRC / 'baseline.py').read_text(encoding='utf8')
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'sdpa')
    body = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'attn_mask is not None')
    wrapper = ast.parse('def apply(scores, attn_mask):\n    return scores\n')
    wrapper.body[0].body.insert(0, body)
    env = {'np': np}
    exec(compile(wrapper, '<baseline.py mask statements>', 'exec'), env)
    return env['apply']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('new_output', type=Path)
    args = ap.parse_args()
    if args.new_output.exists():
        raise FileExistsError(args.new_output)
    setup.prepare(True)
    import numpy as np
    from baseline_masking import apply_mask
    control = original(np)
    rng = np.random.default_rng(42)
    scores = rng.normal(size=(2, 4, 256, 512))
    data = {'scope': 'NumPy mask validation plus addition only; no QK, causal or PV',
            'hardware': setup.bench.hardware_metadata(), 'numpy': np.__version__, 'cases': []}
    if data['hardware']['cpu_affinity'] != list(range(20)):
        raise RuntimeError('wrong CPU set')
    for key, shape, dtype, expanded in [('full', scores.shape, 'f4', False), ('shared', (256,512), 'f4', False),
                                         ('expanded', (256,512), 'f4', True), ('swapped_key', (512,), '>f2', False)]:
        mask = rng.uniform(-5,5,shape).astype(dtype)[...,::-1]; mask[...,::17] = -np.inf
        if expanded: mask = np.broadcast_to(mask, scores.shape)
        before=[setup.digest(np,x) for x in (scores, mask)]
        raw=[]
        for r in range(10):
            ns={}; out={}
            for k in (('v00','new') if r%2==0 else ('new','v00')):
                start=perf_counter_ns()
                got=control(scores, mask) if k=='v00' else apply_mask(scores, attn_mask=mask)
                ns[k]=perf_counter_ns()-start; out[k]=got
            np.testing.assert_array_equal(out['v00'], out['new']); del got, out
            if r>=2: raw.append(ns)
        assert before == [setup.digest(np,x) for x in (scores,mask)]
        ms={k:median(x[k] for x in raw)/1e6 for k in ('v00','new')}
        data['cases'].append(dict(name=key, median_ms=ms, trials_ns=raw, sha256=before))
        print(key,ms,flush=True)
    with args.new_output.open('x',encoding='utf8') as f: json.dump(data,f,indent=2)


if __name__ == '__main__': main()
