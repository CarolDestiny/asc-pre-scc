"""Diagnostic: attribute CUDA time inside G1 case1 DDIM model forwards."""

import argparse
from collections import Counter
from contextlib import ExitStack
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
ENTRY = Path("scripts/evaluation/world_model_interaction.py")
CASE = Path("unitree_g1_pack_camera/case1")
CONFIG = Path("configs/inference/world_model_interaction.yaml")
CKPT = Path("ckpts/unifolm_wma_dual.ckpt")
SCHEDULE_STEPS = 50
PREFIX = "wma_profile:"
TOP = ("video_backbone", "action_token_projector", "action_head", "state_head",
       "wma_other", "apply_model_other")
VIDEO = ("spatial_cross_kv", "spatial_cross_other", "spatial_self_attention",
         "spatial_feedforward", "spatial_other", "temporal_transformer", "resblock",
         "video_other")
TEMPORAL = ("input_output_projection", "qkv_projection", "attention_output_projection",
            "attention_core", "attention_other", "feedforward", "normalization",
            "copies_and_layout", "other")
TEMPORAL_COPY_OPS = {"aten::copy_", "aten::clone", "aten::contiguous", "aten::_to_copy",
                     "aten::transpose", "aten::permute", "aten::reshape"}
TEMPORAL_NORM_OPS = {"aten::group_norm", "aten::native_group_norm", "aten::layer_norm",
                     "aten::native_layer_norm"}


class ProfileFinished(Exception):
    pass


def args_for_case(savedir):
    return [str(ENTRY), "--seed", "123", "--ckpt_path", str(CKPT),
            "--config", str(CONFIG), "--savedir", str(savedir),
            "--bs", "1", "--height", "320", "--width", "512",
            "--unconditional_guidance_scale", "1.0", "--ddim_steps", str(SCHEDULE_STEPS),
            "--ddim_eta", "1.0", "--prompt_dir", str(CASE / "world_model_interaction_prompts"),
            "--dataset", "unitree_g1_pack_camera", "--video_length", "16",
            "--frame_stride", "6", "--n_action_steps", "16", "--exe_steps", "16",
            "--n_iter", "11", "--timestep_spacing", "uniform_trailing",
            "--guidance_rescale", "0.7", "--perframe_ae"]


def install_labels(stack, model, record):
    def wrap(module, label):
        original = module.forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            tag = label
            if tag == "attention":
                ctx = args[1] if len(args) > 1 else kwargs.get("context")
                tag = "cross" if ctx is not None else "self"
            with record(PREFIX + tag):
                return original(*args, **kwargs)

        stack.enter_context(patch.object(module, "forward", forward))

    # These are direct children of the denoiser, not of its wrapper.
    for name, label in (("action_token_projector", "action_token_projector"),
                        ("action_unet", "action_head"), ("state_unet", "state_head")):
        wrap(getattr(model, name), label)
    wrap(model, "wma")
    for name in ("input_blocks", "output_blocks"):
        for block in getattr(model, name):
            wrap(block, "video")
    for name in ("init_attn", "middle_block", "out"):
        if hasattr(model, name):
            wrap(getattr(model, name), "video")

    # Only descendants of actual spatial transformers can get a K/V label.
    for module in model.modules():
        cls = type(module).__name__
        if cls == "SpatialTransformer":
            wrap(module, "spatial")
            for child in module.modules():
                kind = type(child).__name__
                if kind == "CrossAttention":
                    wrap(child, "attention")
                    for name in ("to_k", "to_v", "to_k_ip", "to_v_ip", "to_k_as",
                                 "to_v_as", "to_k_aa", "to_v_aa"):
                        if hasattr(child, name):
                            wrap(getattr(child, name), "kv")
                elif kind == "FeedForward":
                    wrap(child, "ff")
        elif cls == "TemporalTransformer":
            wrap(module, "temporal")
            for name in ("proj_in", "proj_out"):
                wrap(getattr(module, name), "temporal_io")
            for child in module.modules():
                kind = type(child).__name__
                if kind == "CrossAttention":
                    wrap(child, "temporal_attention")
                    for name in ("to_q", "to_k", "to_v"):
                        wrap(getattr(child, name), "temporal_qkv")
                    wrap(child.to_out, "temporal_attn_out")
                elif kind == "FeedForward":
                    wrap(child, "temporal_ff")
        elif cls == "ResBlock":
            wrap(module, "resblock")


def classify(tags):
    for head in ("action_head", "state_head", "action_token_projector"):
        if head in tags:
            return head, None
    if "video" not in tags:
        return ("wma_other" if "wma" in tags else "apply_model_other"), None
    if "spatial" in tags:
        if "cross" in tags:
            detail = "spatial_cross_kv" if "kv" in tags else "spatial_cross_other"
        elif "self" in tags:
            detail = "spatial_self_attention"
        else:
            detail = "spatial_feedforward" if "ff" in tags else "spatial_other"
    elif "temporal" in tags:
        detail = "temporal_transformer"
    else:
        detail = "resblock" if "resblock" in tags else "video_other"
    return "video_backbone", detail


def classify_temporal(tags, op):
    if op in TEMPORAL_COPY_OPS:
        return "copies_and_layout"
    if op in TEMPORAL_NORM_OPS:
        return "normalization"
    for tag, name in (("temporal_io", "input_output_projection"),
                      ("temporal_qkv", "qkv_projection"),
                      ("temporal_attn_out", "attention_output_projection"),
                      ("temporal_ff", "feedforward")):
        if tag in tags:
            return name
    if "temporal_attention" in tags:
        if (op in ("aten::bmm", "aten::einsum", "aten::matmul", "aten::mm", "aten::mul")
                or "softmax" in op or "attention" in op):
            return "attention_core"
        return "attention_other"
    return "other"


def collect(events):
    """Attribute each CPU event's exclusive CUDA time exactly once.

    Raw device events also describe those launches; do not count them again.
    CUDA durations are sums, not the union of GPU busy intervals.
    """
    top, video, temporal, temporal_ops, ops, calls = (Counter() for _ in range(6))
    for event in events:
        if event.device_type.name != "CPU":
            continue
        if event.name.startswith(PREFIX):
            calls[event.name[len(PREFIX):]] += 1
        us = getattr(event, "self_device_time_total", None)
        if us is None:
            us = event.self_cuda_time_total  # Legacy PyTorch naming.
        if us <= 0:
            continue
        tags = set()
        parent = event
        while parent is not None:
            if parent.name.startswith(PREFIX):
                tags.add(parent.name[len(PREFIX):])
            parent = parent.cpu_parent
        group, detail = classify(tags)
        top[group] += us
        if detail:
            video[detail] += us
        if detail == "temporal_transformer":
            temporal[classify_temporal(tags, event.name)] += us
            temporal_ops[event.name] += us
        ops[event.name] += us
    return dict(top=top, video=video, temporal=temporal, temporal_ops=temporal_ops,
                ops=ops, label_calls=calls)


def summary(samples, plain, meta):
    totals = {key: Counter() for key in ("top", "video", "temporal", "temporal_ops",
                                         "ops", "label_calls")}
    for sample in samples:
        for key, counter in totals.items():
            counter.update(sample[key])
    cuda_us = sum(totals["top"].values())
    required = ("wma", "action_token_projector", "action_head", "state_head", "cross", "kv")
    if not cuda_us or any(not row["label_calls"][name]
                          for row in samples for name in required):
        raise RuntimeError("No CUDA data or expected module labels missing; cannot attribute timings")
    if not totals["video"]["spatial_cross_kv"] or any(not totals["top"][name]
                                                      for name in TOP[:4]):
        raise RuntimeError("Expected CUDA attribution missing for a main module or spatial cross K/V")

    temporal_us = totals["video"]["temporal_transformer"]
    if not temporal_us or not all(totals["temporal"][key] for key in
                                  ("input_output_projection", "qkv_projection",
                                   "attention_output_projection", "attention_core", "feedforward")):
        raise RuntimeError("Expected CUDA attribution missing in temporal Transformer")

    def rows(counter, keys, temporal_scope=False):
        result = []
        for key in keys:
            row = dict(name=key, cuda_ms_per_forward=counter[key] / len(samples) / 1000,
                       share_of_cuda_sum=counter[key] / cuda_us)
            if temporal_scope:
                row["share_of_temporal_cuda"] = counter[key] / temporal_us
            result.append(row)
        return sorted(result, key=lambda row: row["cuda_ms_per_forward"], reverse=True)

    return dict(**meta, profiled_forward_count=len(samples), plain_wall_ms=plain,
                plain_wall_ms_median=statistics.median(plain),
                cuda_sum_ms_per_forward=cuda_us / len(samples) / 1000,
                top_level=rows(totals["top"], TOP),
                video_breakdown=rows(totals["video"], VIDEO),
                temporal_breakdown=rows(totals["temporal"], TEMPORAL, temporal_scope=True),
                temporal_operators=rows(totals["temporal_ops"], totals["temporal_ops"],
                                        temporal_scope=True)[:40],
                top_operators=rows(totals["ops"], totals["ops"])[:40],
                profile_samples_cuda_us=samples)


def print_rows(title, rows):
    print(f"\n{title}")
    for row in rows:
        temporal = (f"  {row['share_of_temporal_cuda']:6.2%} 模块内"
                    if "share_of_temporal_cuda" in row else "")
        print(f"  {row['name'][:52]:52s} {row['cuda_ms_per_forward']:9.3f} ms/次"
              f"  {row['share_of_cuda_sum']:6.2%}{temporal}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Pinned upstream checkout")
    parser.add_argument("--out", type=Path, required=True, help="New diagnostic directory")
    parser.add_argument("--sampler", type=int, default=2, choices=(1, 2), help="1 = DM, 2 = WM")
    parser.add_argument("--start-step", type=int, default=10, help="First profiled step, zero-based")
    parser.add_argument("--steps", type=int, default=5, help="Samples in each timing window")
    parser.add_argument("--trace", action="store_true", help="Export last sample's Chrome trace")
    args = parser.parse_args()
    if args.steps < 1 or not args.steps <= args.start_step <= SCHEDULE_STEPS - args.steps:
        parser.error("Need --steps plain forwards before --start-step and room for --steps profiles")

    src, out = args.src.resolve(), args.out.resolve()
    os.chdir(src)
    if out == src or src in out.parents or out.exists():
        parser.error("--out must be a new directory outside --src")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != PIN:
        parser.error("Unexpected upstream commit")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(ENTRY), "src/unifolm_wma"], check=True)
    for path in (ENTRY, CONFIG, CKPT, CASE / "world_model_interaction_prompts"):
        if not path.exists():
            parser.error(f"Missing input: {path}")

    out.mkdir()
    sys.path.insert(0, str(src / "src"))
    sys.path.insert(0, str(src / ENTRY.parent))
    import torch
    from unifolm_wma.models.ddpms import LatentVisualDiffusion

    original = LatentVisualDiffusion.apply_model
    window = range(args.start_step, args.start_step + args.steps)
    plain_window = range(args.start_step - args.steps, args.start_step)
    seen, plain, samples = 0, [], []

    @functools.wraps(original)
    def apply_model(self, *call_args, **call_kwargs):
        nonlocal seen
        sampler_idx, step = divmod(seen, SCHEDULE_STEPS)
        seen += 1
        if sampler_idx + 1 != args.sampler or step not in (*plain_window, *window):
            return original(self, *call_args, **call_kwargs)

        x = call_args[0] if call_args else call_kwargs["x_noisy"]
        if tuple(x.shape) != (1, 4, 16, 40, 64) or not x.is_cuda:
            raise ValueError(f"Unexpected video latent: {x.shape}, {x.device}")
        torch.cuda.synchronize(x.device)
        if step in plain_window:
            started = time.perf_counter()
            result = original(self, *call_args, **call_kwargs)
            torch.cuda.synchronize(x.device)
            plain.append((time.perf_counter() - started) * 1000)
            return result

        with ExitStack() as stack:
            install_labels(stack, self.model.diffusion_model, torch.profiler.record_function)
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA]) as prof:
                result = original(self, *call_args, **call_kwargs)
                torch.cuda.synchronize(x.device)
        samples.append(collect(prof.events()))
        if step != window[-1]:
            return result

        meta = dict(upstream_commit=PIN, gpu=torch.cuda.get_device_name(x.device),
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    latent_shape=list(x.shape), latent_dtype=str(x.dtype),
                    sampler="WM" if args.sampler == 2 else "DM",
                    plain_steps_zero_based=list(plain_window), profiled_steps_zero_based=list(window),
                    cuda_autocast=torch.is_autocast_enabled(),
                    wma_parameter_dtype=str(next(self.model.diffusion_model.parameters()).dtype))
        result = summary(samples, plain, meta)
        path = out / "forward_profile.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\n无 profiler 前向墙钟中位数：{result['plain_wall_ms_median']:.1f} ms")
        print(f"CUDA 累计时间：{result['cuda_sum_ms_per_forward']:.1f} ms/次（不是 GPU 利用率）")
        print_rows("顶层分账（不重叠；百分比分母为全部前向的 CUDA 累计时间）", result["top_level"])
        print_rows("视频主干细分（是顶层视频主干的子项，不重复相加）", result["video_breakdown"])
        print_rows("时间 Transformer 细分（全前向占比、模块内占比）", result["temporal_breakdown"])
        print_rows("时间 Transformer 算子榜（同一批时间，不与细分相加）", result["temporal_operators"][:12])
        print_rows("按 PyTorch 算子归类（与模块分账是同一批时间）", result["top_operators"][:18])
        if args.trace:
            prof.export_chrome_trace(str(out / "forward_profile_trace.json"))
        print(f"\nPROFILE_DONE: {path}", flush=True)
        raise ProfileFinished

    sys.argv = args_for_case(out / "diagnostic_outputs")
    with patch.object(LatentVisualDiffusion, "apply_model", apply_model):
        try:
            runpy.run_path(str(ENTRY), run_name="__main__")
        except ProfileFinished:
            return
    raise SystemExit("No profile result: sampled step was never reached")


if __name__ == "__main__":
    main()
