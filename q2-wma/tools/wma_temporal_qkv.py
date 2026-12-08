"""Pair original and packed temporal QKV on one real G1 case1 WM input."""

import argparse
import functools
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

PIN = "3e198de68de55f93f24b3ad623dd499390aaee45"
ENTRY = "scripts/evaluation/world_model_interaction.py"


class Done(Exception):
    pass


def packed_forward(module, weight, torch, rearrange):
    original = module.forward

    @functools.wraps(original)
    def forward(x, context=None, mask=None):
        if context is not None or mask is not None or module.training or torch.is_grad_enabled():
            return original(x, context=context, mask=mask)
        qkv = torch.nn.functional.linear(x, weight)
        q, k, v = (rearrange(part, 'b n (h d) -> (b h) n d', h=module.heads)
                   for part in qkv.chunk(3, dim=-1))
        sim = torch.einsum('b i d, b j d -> b i j', q, k) * module.scale
        out = torch.einsum('b i j, b j d -> b i d', sim.softmax(dim=-1), v)
        return module.to_out(rearrange(out, '(b h) n d -> b n (h d)', h=module.heads))

    return forward


def prepare(model, torch, rearrange):
    candidates = []
    seen = set()
    with torch.no_grad():
        for block in model.modules():
            if (type(block).__name__ != 'TemporalTransformer' or not block.only_self_att
                    or block.relative_position or block.causal_attention):
                continue
            for module in block.modules():
                if type(module).__name__ != 'CrossAttention' or id(module) in seen:
                    continue
                if (module.image_cross_attention or module.relative_position or module.training
                        or getattr(module.forward, '__func__', None) is not type(module).forward):
                    continue
                linears = (module.to_q, module.to_k, module.to_v)
                weights = [layer.weight for layer in linears]
                if (any(layer.bias is not None for layer in linears)
                        or any(w.shape != weights[0].shape or w.dtype != weights[0].dtype
                               or w.device != weights[0].device for w in weights)):
                    continue
                seen.add(id(module))
                packed = torch.cat(weights, dim=0)
                candidates.append((module, module.forward, packed_forward(module, packed, torch, rearrange),
                                   packed.numel() * packed.element_size()))
    if not candidates:
        raise RuntimeError('No eligible temporal self-attention modules')
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('--repeats must be at least 2')
    src, out = args.src.resolve(), args.out.resolve()
    if out == src or src in out.parents or out.exists():
        parser.error('--out must be a new directory outside --src')
    # Reuse the same pinned G1 launch arguments as the existing diagnostic.
    case_args = runpy.run_path(str(Path(__file__).resolve().with_name('wma_forward_profile.py')))['args_for_case']
    os.chdir(src)
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != PIN:
        parser.error('Unexpected upstream commit')
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', ENTRY, 'src/unifolm_wma'], check=True)
    out.mkdir()
    sys.path[:0] = [str(src / 'src'), str(src / 'scripts/evaluation')]
    import torch
    from einops import rearrange
    from unifolm_wma.models.ddpms import LatentVisualDiffusion

    original = LatentVisualDiffusion.apply_model
    seen = 0

    @functools.wraps(original)
    def paired(self, *inputs, **kwargs):
        nonlocal seen
        seen += 1
        if seen != 61:
            return original(self, *inputs, **kwargs)
        x = inputs[0]
        if tuple(x.shape) != (1, 4, 16, 40, 64) or not x.is_cuda or torch.is_grad_enabled():
            raise RuntimeError('Unexpected WM input or grad mode')
        device = x.device
        sync = lambda: torch.cuda.synchronize(device)
        sync()
        prep_start = time.perf_counter()
        candidates = prepare(self.model.diffusion_model, torch, rearrange)
        sync()
        prep_ms = (time.perf_counter() - prep_start) * 1000
        print(f'QKV_PAIR_START: {len(candidates)} modules', flush=True)

        def measure(mode):
            for module, base, packed, _ in candidates:
                module.forward = packed if mode == 'packed' else base
            sync()
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            value = original(self, *inputs, **kwargs)
            sync()
            return value, dict(wall_ms=(time.perf_counter() - started) * 1000,
                               peak_allocated_bytes=torch.cuda.max_memory_allocated(device))

        rng_cpu, rng_cuda = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)

        def replay(mode):
            torch.random.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_cuda, device)
            return measure(mode)

        try:
            base, _ = replay('original')
            reference = [y.detach().float().cpu() for y in base]
            del base
            opt, _ = replay('packed')
            errors = {}
            for name, expected, observed in zip(('video', 'action', 'state'), reference, opt, strict=True):
                actual = observed.detach().float().cpu()
                if actual.shape != expected.shape:
                    raise RuntimeError(f'{name} output shape changed')
                diff = actual - expected
                if not torch.isfinite(diff).all():
                    raise RuntimeError(f'{name} has non-finite differences')
                errors[name] = dict(max_abs=diff.abs().max().item(), rmse=diff.square().mean().sqrt().item(),
                                    reference_rms=expected.square().mean().sqrt().item())
            del observed, opt
            samples = []
            for i in range(args.repeats):
                pair = {}
                for mode in (('original', 'packed') if i % 2 == 0 else ('packed', 'original')):
                    value, row = replay(mode)
                    del value
                    pair[mode] = row
                samples.append(pair)
        finally:
            for module, base, _, _ in candidates:
                module.forward = base
            torch.random.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_cuda, device)

        med = {mode: statistics.median(p[mode]['wall_ms'] for p in samples)
               for mode in ('original', 'packed')}
        report = dict(upstream_commit=PIN, gpu=torch.cuda.get_device_name(device),
                      torch_version=str(torch.__version__), input_dtype=str(x.dtype),
                      model_parameter_dtype=str(next(self.model.diffusion_model.parameters()).dtype),
                      cuda_autocast=torch.is_autocast_enabled(), sampler='first WM', step_one_based=11,
                      modules=len(candidates), packed_weight_bytes=sum(c[-1] for c in candidates),
                      pack_setup_ms=prep_ms, original_timing_includes_resident_packed_weights=True,
                      samples=samples, median_ms=med,
                      median_paired_saving_ms=statistics.median(p['original']['wall_ms'] - p['packed']['wall_ms']
                                                                for p in samples),
                      speedup=med['original'] / med['packed'], output_errors=errors)
        path = out / 'qkv_pair.json'
        text = json.dumps(report, indent=2)
        path.write_text(text + '\n', encoding='utf-8')
        print(text)
        print(f'QKV_PAIR_DONE: {path}', flush=True)
        raise Done

    sys.argv = case_args(out / 'diagnostic_outputs')
    with patch.object(LatentVisualDiffusion, 'apply_model', paired):
        try:
            runpy.run_path(ENTRY, run_name='__main__')
        except Done:
            return
    raise SystemExit('WM step 11 was not reached')


if __name__ == '__main__':
    main()
