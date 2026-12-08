"""Compare local BF16 FFN linears against original G1 case1 WM apply_model."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

PIN = '3e198de68de55f93f24b3ad623dd499390aaee45'
ENTRY = 'scripts/evaluation/world_model_interaction.py'


class Done(Exception):
    pass


def prepare(model, torch):
    entries, counts, shapes = [], {}, {}
    for parent in model.modules():
        scope = type(parent).__name__
        if scope not in ('TemporalTransformer', 'SpatialTransformer'):
            continue
        for block in parent.transformer_blocks:
            ff = block.ff
            layers = [(n, m) for n, m in ff.named_modules() if type(m) is torch.nn.Linear]
            if type(ff).__name__ != 'FeedForward' or len(layers) != 2 or ff.training:
                raise RuntimeError(f'Unexpected FFN structure: {scope}, {ff}')
            counts[scope] = counts.get(scope, 0) + 1
            for name, layer in layers:
                weight = layer.weight
                if not weight.is_cuda or weight.dtype != torch.float32 or layer.training:
                    raise RuntimeError('Expected original FP32 CUDA linear in eval mode')
                w = weight.detach().to(torch.bfloat16)
                b = layer.bias.detach().to(torch.bfloat16) if layer.bias is not None else None
                def forward(x, w=w, b=b):
                    if x.dtype != torch.float32 or torch.is_autocast_enabled():
                        raise RuntimeError('Expected FP32 FFN boundary without autocast')
                    return torch.nn.functional.linear(x.to(torch.bfloat16), w, b).float()
                size = w.numel()*w.element_size() + (b.numel()*b.element_size() if b is not None else 0)
                entries.append((layer, forward, size))
                key = f'{scope}:{name}:{list(w.shape)}'
                shapes[key] = shapes.get(key, 0) + 1
    if counts != {'TemporalTransformer': 17, 'SpatialTransformer': 16} or len({id(m) for m,_,_ in entries}) != 66:
        raise RuntimeError(f'Expected 33 distinct FFNs and 66 linears; got {counts}')
    return entries, counts, shapes


def summarize(samples):
    orig = [p['original']['ms'] for p in samples]
    opt = [p['bf16']['ms'] for p in samples]
    gains = [(a-b)/a for a,b in zip(orig,opt)]
    wins = sum(g > 0 for g in gains)
    saving = statistics.median(gains)
    return dict(original_median_ms=statistics.median(orig), bf16_median_ms=statistics.median(opt),
                paired_median_saving_pct=100*saving, faster_pairs=wins,
                speed_gate_passed=(wins > len(samples)/2 and saving >= .05))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=6)
    a = p.parse_args()
    src, out = a.src.resolve(), a.out.resolve()
    if a.repeats < 2 or out.exists() or out == src or src in out.parents:
        p.error('Require >=2 pairs and new output directory outside checkout')
    case_args = runpy.run_path(str(Path(__file__).resolve().with_name('wma_forward_profile.py')))['args_for_case']
    os.chdir(src)
    if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip() != PIN:
        p.error('Unexpected upstream commit')
    subprocess.run(['git','diff','--quiet','HEAD','--',ENTRY,'src/unifolm_wma'],check=True)
    sys.path[:0] = [str(src/'src'), str(src/'scripts/evaluation')]
    import torch
    from unifolm_wma.models.ddpms import LatentVisualDiffusion
    if not torch.cuda.is_bf16_supported():
        p.error('GPU BF16 unsupported')
    out.mkdir()
    original = LatentVisualDiffusion.apply_model
    seen = 0

    def paired(self, *args, **kwargs):
        nonlocal seen
        seen += 1
        if seen != 61:
            return original(self, *args, **kwargs)
        x = args[0]
        if tuple(x.shape) != (1,4,16,40,64) or torch.is_grad_enabled() or torch.is_autocast_enabled():
            raise RuntimeError('Unexpected input or execution mode')
        dev = x.device
        sync = lambda: torch.cuda.synchronize(dev)
        cpu_rng, gpu_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state(dev)
        sync(); t = time.perf_counter()
        entries, counts, shapes = prepare(self.model.diffusion_model, torch)
        sync(); setup_ms = 1000*(time.perf_counter()-t)
        print('FFN_PAIR_START:', counts, flush=True)

        def replay(mode):
            with ExitStack() as stack:
                if mode == 'bf16':
                    for m, f, _ in entries:
                        stack.enter_context(patch.object(m, 'forward', f))
                torch.random.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng, dev)
                sync(); torch.cuda.reset_peak_memory_stats(dev)
                t = time.perf_counter()
                y = original(self, *args, **kwargs)
                sync(); ms = 1000*(time.perf_counter()-t)
                return y, dict(ms=ms, peak_allocated_bytes=torch.cuda.max_memory_allocated(dev))

        try:
            # Warm both implementations and compare all three model outputs outside timing.
            y, _ = replay('original')
            refs = [v.detach().cpu() for v in y]; del y
            y, _ = replay('bf16')
            errors = {}
            for name, ref, v in zip(('video','action','state'),refs,y,strict=True):
                if ref.shape != v.shape or ref.dtype != v.dtype:
                    raise RuntimeError(f'Changed {name} shape or dtype')
                diff = ref.float() - v.detach().cpu().float()
                if not torch.isfinite(diff).all():
                    raise RuntimeError(f'Nonfinite {name} difference')
                errors[name] = dict(max_abs=diff.abs().max().item(), rmse=diff.square().mean().sqrt().item(),
                                    reference_rms=ref.float().square().mean().sqrt().item())
            del v,y
            samples = []
            for i in range(a.repeats):
                pair = {}
                for mode in (('original','bf16') if i%2==0 else ('bf16','original')):
                    y, pair[mode] = replay(mode); del y
                samples.append(pair)
        finally:
            torch.random.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng,dev)
        report = dict(upstream_commit=PIN, gpu=torch.cuda.get_device_name(dev), torch_version=str(torch.__version__),
                      cuda_version=torch.version.cuda, autocast=False, matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_allow_tf32=torch.backends.cudnn.allow_tf32, matmul_precision=torch.get_float32_matmul_precision(),
                      sampler='first WM, step 11', ffn_counts=counts, weight_shapes=shapes,
                      bf16_copy_bytes=sum(size for _,_,size in entries), setup_ms=setup_ms,
                      both_modes_keep_bf16_copies_resident=True, output_errors=errors, samples=samples, **summarize(samples))
        text = json.dumps(report, indent=2)
        (out/'ffn_pair.json').write_text(text+'\n',encoding='utf8')
        print(text); print('FFN_PAIR_DONE:',out/'ffn_pair.json',flush=True)
        raise Done

    sys.argv = case_args(out/'diagnostic_outputs')
    with patch.object(LatentVisualDiffusion,'apply_model',paired):
        try:
            runpy.run_path(ENTRY,run_name='__main__')
        except Done:
            return
    raise SystemExit('Did not reach first WM step 11')


if __name__=='__main__':
    main()
