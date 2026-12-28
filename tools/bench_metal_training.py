"""Compare warm Metal training in balanced, fresh processes against one frozen batch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

import bench_competitors as suite
from bench_metal_order import ORDER
from compare_benchmarks import exclusion

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RUNNERS = dict(A="marrow", B="pytorch_mps", C="mlx_compiled", D="marrow_baseline")
AMP_ORDERS = ("AB", "BA", "BA", "AB", "AB", "BA")
THREE = ("ABC", "BCA", "CAB", "CBA", "ACB", "BAC")
WARMUP, ITERS = 10, 30


def fingerprint(directory):
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.bin")):
        if path.name != "cfg.bin":
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def sample(which, model, precision, runner):
    name, tag, data, config, meta, mlx = next(case for case in suite.training_cases() if case[0] == model)
    if which in ("A", "D"):
        amp = precision == "amp_fp16"
        mode = 2 if precision in ("fp16", "amp_fp16") else 0
        row = suite.bench_marrow_train(Path(runner), tag, data, meta, mode, WARMUP, ITERS,
                                      128.0 if amp else 1.0, amp)
    elif which == "B":
        row = suite.bench_torch_train(name, config, data, "mps", precision, WARMUP, ITERS)
    else:
        row = mlx(config, data, precision, WARMUP, ITERS)
    if precision == "amp_fp16":
        row.update(loss_scale=128.0, check_inf_nan=True)
    row.update(precision=precision, master_dtype="f32", adamw_bias_correction=True)
    return row


def measure(model, precision, runner, baseline, reference):
    orders = AMP_ORDERS if precision == "amp_fp16" else (ORDER if baseline else THREE)
    runs = {name: [] for key, name in RUNNERS.items() if key in orders[0]}
    for order in orders:
        entries = {"torch_f32": reference.copy()}
        for which in order:
            exe = baseline if which == "D" else runner
            cmd = [sys.executable, __file__, "--worker", which, model, precision, str(exe)]
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            entries[RUNNERS[which]] = json.loads(result.stdout.strip().splitlines()[-1])
        suite.gate_training(entries, "torch_f32", WARMUP, ITERS)
        for name, records in runs.items():
            row = entries[name]
            issue = exclusion(row, True)
            if issue:
                raise ValueError(f"{model} {precision} {name} failed validation ({issue}): {row}")
            records.append(row)
    return {
        name: {
            "median_ms": median(row["host_med_ms"] for row in rows),
            "noisy": any(row["host_cv_pct"] > 10 for row in rows),
            "runs": rows,
        }
        for name, rows in runs.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--amp-only", action="store_true", help="Compare scaled decoder training with PyTorch MPS")
    group.add_argument("--baseline", type=Path, help="Optional earlier p12_train executable")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("requires macOS with Metal")
    os.environ["MLX_ENABLE_TF32"] = "0"
    os.environ["MARROW_METAL_COMPILE"] = "1"
    if args.worker:
        print(json.dumps(sample(*args.worker), allow_nan=False))
        return
    if not args.output:
        parser.error("--output is required")
    baseline = args.baseline.resolve(strict=True) if args.baseline else None
    runner = suite.build_marrow_train_dual_runner()
    orders = AMP_ORDERS if args.amp_only else (ORDER if baseline else THREE)
    data = {"platform": platform.platform(), "order": orders, "warmup": WARMUP, "iters": ITERS,
            "runners": {k: v for k, v in RUNNERS.items() if k in orders[0]},
            "mlx_enable_tf32": False, "metric": "median of synchronized host medians in ms",
            "references": {}, "input_sha256": {}, "cases": {}}
    if baseline:
        data["baseline_sha256"] = hashlib.sha256(baseline.read_bytes()).hexdigest()
    for model, _, directory, *_ in suite.training_cases():
        if args.amp_only and model != "llama_4l":
            continue
        data["input_sha256"][model] = fingerprint(directory)
        cmd = [sys.executable, __file__, "--worker", "B", model, "f32", str(runner)]
        ref = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
        reference = json.loads(ref.stdout.strip().splitlines()[-1])
        data["references"][model] = reference
        modes = ("amp_fp16",) if args.amp_only else ("f32", "fp16")
        for precision in modes:
            key = f"{model}_{precision}"
            rows = measure(model, precision, runner, baseline, reference)
            data["cases"][key] = rows
            print(key, {k: v["median_ms"] for k, v in rows.items()}, flush=True)
        if fingerprint(directory) != data["input_sha256"][model]:
            raise RuntimeError("training inputs changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
