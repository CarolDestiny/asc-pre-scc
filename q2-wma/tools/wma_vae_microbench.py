"""Diagnostic only: benchmark VAE on the first G1 case1 WM latent, then stop."""

import argparse
import functools
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time


PIN = "3e198de68de55f93f24b3ad623dd499390aaee45"
ENTRY = Path("scripts/evaluation/world_model_interaction.py")
CASE = Path("unitree_g1_pack_camera/case1")
CONFIG = Path("configs/inference/world_model_interaction.yaml")
CKPT = Path("ckpts/unifolm_wma_dual.ckpt")


class BenchmarkFinished(Exception):
    pass


def args_for_case(savedir):
    return [str(ENTRY), "--seed", "123", "--ckpt_path", str(CKPT),
            "--config", str(CONFIG), "--savedir", str(savedir),
            "--bs", "1", "--height", "320", "--width", "512",
            "--unconditional_guidance_scale", "1.0", "--ddim_steps", "50",
            "--ddim_eta", "1.0", "--prompt_dir",
            str(CASE / "world_model_interaction_prompts"),
            "--dataset", "unitree_g1_pack_camera", "--video_length", "16",
            "--frame_stride", "6", "--n_action_steps", "16", "--exe_steps", "16",
            "--n_iter", "11", "--timestep_spacing", "uniform_trailing",
            "--guidance_rescale", "0.7", "--perframe_ae"]


def benchmark(model, original, latent, kwargs, batch, warmups, repeats):
    import torch
    from einops import rearrange

    if tuple(latent.shape) != (1, 4, 16, 40, 64) or not latent.is_cuda:
        raise ValueError(f"Unexpected G1 latent: {latent.shape}, {latent.device}")
    if model.encoder_type != "2d" or not model.perframe_ae or model.training:
        raise ValueError("Expected original framewise 2D decoder in eval mode")

    def candidate():
        frames = rearrange(latent, "b c t h w -> (b t) c h w")
        chunks = [model.first_stage_model.decode(1. / model.scale_factor * chunk,
                                                  **kwargs)
                  for chunk in frames.split(batch, dim=0)]
        return rearrange(torch.cat(chunks, dim=0), "(b t) c h w -> b c t h w",
                         b=1, t=16)

    calls = {1: lambda: original(model, latent, **kwargs), batch: candidate}
    device = latent.device
    synchronize = lambda: torch.cuda.synchronize(device)
    rows = {1: [], batch: []}
    with torch.no_grad(), torch.cuda.device(device):
        for _ in range(warmups):
            for decode in calls.values():
                value = decode()
                synchronize()
                del value
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for i in range(repeats):
            for size in ((1, batch) if i % 2 == 0 else (batch, 1)):
                synchronize()
                free, total = torch.cuda.mem_get_info(device)
                before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                start.record()
                value = calls[size]()
                end.record()
                synchronize()
                wall = (time.perf_counter() - t0) * 1000
                peak = torch.cuda.max_memory_allocated(device)
                rows[size].append(dict(event_ms=start.elapsed_time(end), wall_ms=wall,
                                       allocated_before_bytes=before,
                                       peak_allocated_bytes=peak,
                                       extra_peak_allocated_bytes=peak - before,
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                                       device_free_before_bytes=free))
                del value

        # Compare outputs outside timing; transfer sequentially to avoid keeping two on GPU.
        ref_gpu = calls[1]()
        output_dtype = str(ref_gpu.dtype)
        ref = ref_gpu.cpu().float()
        del ref_gpu
        got_gpu = calls[batch]()
        candidate_dtype = str(got_gpu.dtype)
        got = got_gpu.cpu().float()
        del got_gpu
        if ref.shape != got.shape or output_dtype != candidate_dtype:
            raise ValueError("Candidate changed decoded shape or dtype")
        diff = got - ref
        if not torch.isfinite(diff).all():
            raise ValueError("Non-finite decoded values or errors")
        mse = diff.square().mean().item()
        groups = {}
        for size, samples in rows.items():
            groups[size] = dict(samples=samples,
                                median_event_ms=statistics.median(r["event_ms"] for r in samples),
                                median_wall_ms=statistics.median(r["wall_ms"] for r in samples),
                                max_extra_allocated_bytes=max(r["extra_peak_allocated_bytes"]
                                                              for r in samples),
                                max_peak_allocated_bytes=max(r["peak_allocated_bytes"]
                                                             for r in samples),
                                max_peak_reserved_bytes=max(r["peak_reserved_bytes"]
                                                            for r in samples))
        return dict(gpu=torch.cuda.get_device_name(device), device_total_bytes=total,
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    latent_shape=list(latent.shape), latent_dtype=str(latent.dtype),
                    latent_source="G1 case1, first WM prediction after 50 DDIM steps",
                    vae_parameter_dtype=str(next(model.first_stage_model.parameters()).dtype),
                    cuda_autocast=torch.is_autocast_enabled(),
                    output_dtype=output_dtype, decoded_shape=list(ref.shape),
                    warmups=warmups, repeats=repeats, groups=groups,
                    median_wall_speedup=groups[1]["median_wall_ms"] / groups[batch]["median_wall_ms"],
                    median_event_speedup=(groups[1]["median_event_ms"] /
                                          groups[batch]["median_event_ms"]),
                    max_abs_error=diff.abs().max().item(), mae=diff.abs().mean().item(),
                    rmse=math.sqrt(mse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Pinned upstream checkout")
    parser.add_argument("--out", type=Path, required=True, help="New diagnostic directory")
    parser.add_argument("--batch", type=int, choices=(4, 16), default=4)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 2:
        parser.error("Require at least one warm-up and two measured repeats")

    src, out = args.src.resolve(), args.out.resolve()
    os.chdir(src)
    if out == src or src in out.parents or out.exists():
        parser.error("--out must be a new directory outside --src")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != PIN:
        parser.error("Unexpected upstream commit")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(ENTRY),
                    "src/unifolm_wma"], check=True)
    for path in (ENTRY, CONFIG, CKPT, CASE / "world_model_interaction_prompts"):
        if not path.exists():
            parser.error(f"Missing input: {path}")

    out.mkdir()
    sys.path.insert(0, str(src / "src"))
    sys.path.insert(0, str(src / ENTRY.parent))
    from unifolm_wma.models.ddpms import LatentVisualDiffusion

    original = LatentVisualDiffusion.decode_first_stage
    seen = 0
    entry = (src / ENTRY).resolve()

    @functools.wraps(original)
    def capture(model, latent, **kwargs):
        caller = sys._getframe(1)
        if (caller.f_code.co_name != "image_guided_synthesis_sim_mode" or
                Path(caller.f_code.co_filename).resolve() != entry):
            return original(model, latent, **kwargs)
        nonlocal seen
        seen += 1
        if seen == 1:  # Original DM decode; needed to reach the first WM call normally.
            return original(model, latent, **kwargs)
        print("VAE_MICROBENCH_START: first WM decode", flush=True)
        result = benchmark(model, original, latent, kwargs, args.batch,
                           args.warmups, args.repeats)
        result["upstream_commit"] = PIN
        (out / "vae_microbench.json").write_text(json.dumps(result, indent=2) + "\n",
                                                encoding="utf-8")
        for size, values in result["groups"].items():
            print(f"batch={size} event_median_ms={values['median_event_ms']:.3f} "
                  f"wall_median_ms={values['median_wall_ms']:.3f} "
                  f"extra_peak_MiB={values['max_extra_allocated_bytes'] / 2**20:.1f}")
        print(f"wall_speedup={result['median_wall_speedup']:.3f}x "
              f"max_abs_error={result['max_abs_error']:.6g} rmse={result['rmse']:.6g}")
        raise BenchmarkFinished

    LatentVisualDiffusion.decode_first_stage = capture
    sys.argv = args_for_case(out / "diagnostic_outputs")
    try:
        runpy.run_path(str(ENTRY), run_name="__main__")
    except BenchmarkFinished:
        print(f"VAE_MICROBENCH_DONE: {out / 'vae_microbench.json'}", flush=True)
    finally:
        LatentVisualDiffusion.decode_first_stage = original
    if not (out / "vae_microbench.json").is_file():
        raise SystemExit("No benchmark result: first WM decode was not intercepted")


if __name__ == "__main__":
    main()
