"""Balanced, fresh-process repeats for the Metal Transformer inference comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys

import numpy as np

import bench_competitors as suite
from compare_benchmarks import exclusion

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Each implementation runs in each position and follows every other one once.
ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
RUNNERS = dict(A="marrow_metal_graph", B="pytorch_mps_eager", C="mlx_eager", D="mlx_compile")


# A six-way Williams design balances position and carryover. CoreML has
# independent device placement and remains a separate comparison in reports.
EXTENDED = {**RUNNERS, "E": "candle_metal", "F": "ort_coreml"}
SIX = tuple("".join("ABCDEF"[(offset + index) % 6] for index in (0, 1, 5, 2, 4, 3))
            for offset in range(6))


ENCODER = dict(A="marrow_metal_graph", B="pytorch_mps_eager", F="ort_coreml", P="previous_metal_graph")
ENCODER_ORDERS = tuple(order.translate(str.maketrans("CD", "FP")) for order in ORDER)


PREFILL = {**RUNNERS, "E": "candle_metal", "P": "previous_metal_graph"}
PREFILL_ORDERS = tuple(order.replace("F", "P") for order in SIX)


PAIR = {letter: RUNNERS[letter] for letter in ("A", "B")}
PAIRED_ORDERS = ("AB", "BA", "BA", "AB", "AB", "BA")


WARMUP, ITERS = 10, 30


def sample(which, model, precision, runner):
    reference = np.load(suite.COMP_DIR / f"{model}_ref_out.npy")
    common = (WARMUP, ITERS, reference)
    if which == "A":
        return suite.bench_marrow_inf(runner, model, int(precision == "fp16"), precision, WARMUP, ITERS)
    if which == "B":
        return suite.bench_pytorch_inf(model, "mps", precision, *common)
    if which == "E":
        return suite.bench_candle_inf(model, "metal", precision, WARMUP, ITERS)
    if which == "F":
        return suite.bench_ort(model, "coreml", precision, *common)
    return suite.bench_mlx_inf(model, precision, which == "D", *common)


def measure(model, precision, runner, runners=RUNNERS, orders=ORDER, baseline=None):
    runs = {name: [] for name in runners.values()}
    for order in orders:
        for which in order:
            worker, binary = ("A", baseline) if which == "P" else (which, runner)
            cmd = [sys.executable, __file__, "--worker", worker, model, precision, str(binary)]
            if ITERS == 360:
                cmd.append("--steady")
            if ITERS == 180:
                cmd.append("--long")
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            row = json.loads(result.stdout.strip().splitlines()[-1])
            row.update(warmup=WARMUP, iters=ITERS)
            issue = exclusion(row, False)
            if issue or row["precision"] != precision:
                raise RuntimeError(f"{model} {precision} {which} failed validation ({issue}): {row}")
            path = "mpp_encoder" if model.startswith("bge") else "mpp_prefill"
            if baseline and worker == "A" and not (row[path] and row["used_static_graph"]):
                raise RuntimeError(f"{which} missed the {path} path")
            runs[runners[which]].append(row)
    return {
        name: {
            "median_ms": statistics.median(row["host_med_ms"] for row in rows),
            "launch_median_cv_pct": 100 * statistics.stdev(row["host_med_ms"] for row in rows)
            / statistics.mean(row["host_med_ms"] for row in rows),
            "noisy": any(row["host_cv_pct"] > 10 for row in rows),
            "runs": rows,
        }
        for name, rows in runs.items()
    }


def main():
    global WARMUP, ITERS
    parser = argparse.ArgumentParser()
    parser.add_argument("--steady", action="store_true", help="240 warmups, 360 samples and per-replay timing diagnostics")
    parser.add_argument("--long", action="store_true", help="Use 40 warmups and 180 timed iterations per process")
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prefill-pair", action="store_true", help="Repeat F32 prefill against PyTorch MPS")
    group.add_argument("--extended", action="store_true", help="Include Candle Metal and ONNX Runtime CoreML")
    group.add_argument("--encoder-pair", action="store_true", help="Isolate FP16 BGE against PyTorch MPS")
    group.add_argument("--encoder-six", action="store_true", help="Run all six implementations on FP16 BGE")
    group.add_argument("--prefill-baseline", type=Path, help="Compare both prefill precisions with previous MPP, MPS, MLX and Candle")
    group.add_argument("--encoder-baseline", type=Path, help="Compare FP16 encoder with a saved MPP binary, PyTorch MPS and ORT CoreML")
    args = parser.parse_args()
    if args.steady and args.long:
        parser.error("select either --long or --steady")
    if args.steady:
        WARMUP, ITERS = 240, 360
        os.environ["MARROW_BENCH_TRACE"] = "1"
    if args.long:
        WARMUP, ITERS = 40, 180
    if sys.platform != "darwin":
        parser.error("requires Metal on macOS")
    os.environ["MLX_ENABLE_TF32"] = "0"
    if args.worker:
        print(json.dumps(sample(*args.worker), allow_nan=False))
        return
    if not args.output:
        parser.error("--output is required")
    baseline = args.encoder_baseline or args.prefill_baseline
    if baseline:
        baseline = baseline.resolve(strict=True)
        if baseline.is_relative_to(suite.REPO_ROOT / "build"):
            parser.error("keep the previous binary outside the build directory")
    runner = suite.build_marrow_inf_dual_runner()
    runners, orders = (EXTENDED, SIX) if args.extended else (RUNNERS, ORDER)
    models = ("bge_small_en_v1_5", "llama_85m_prefill")
    precisions = ("f32", "fp16")
    if args.prefill_pair:
        runners, orders = PAIR, PAIRED_ORDERS
        models, precisions = ("llama_85m_prefill",), ("f32",)
    if args.encoder_pair:
        runners, orders = PAIR, PAIRED_ORDERS
        models, precisions = ("bge_small_en_v1_5",), ("fp16",)
    if args.encoder_baseline:
        runners, orders = ENCODER, ENCODER_ORDERS
        models, precisions = ("bge_small_en_v1_5",), ("fp16",)
    if args.encoder_six:
        runners, orders = EXTENDED, SIX
        models, precisions = ("bge_small_en_v1_5",), ("fp16",)
    if args.prefill_baseline:
        runners, orders = PREFILL, PREFILL_ORDERS
        models = ("llama_85m_prefill",)
    results = {}
    for model in models:
        for precision in precisions:
            label = f"{model}_{precision}"
            results[label] = measure(model, precision, runner, runners, orders, baseline)
            print(label, [row["median_ms"] for row in results[label].values()], flush=True)
    data = {"order": orders, "runners": runners, "platform": platform.platform(),
            "mlx_enable_tf32": False, "warmup": WARMUP, "iters": ITERS, "cases": results}
    if baseline or args.encoder_six or args.prefill_pair or args.encoder_pair:
        import torch
        if "F" in runners:
            import onnxruntime as ort
            data["ort"] = ort.__version__
        data.update(torch=torch.__version__,
                    chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip())
        paths = {"current": runner,
                 "input": suite.COMP_DIR / f"{models[0]}_input.npy",
                 "pt2": suite.COMP_DIR / f"{models[0]}.pt2"}
        if baseline:
            paths["previous"] = baseline
        if "E" in runners:
            import mlx.core as mx
            data["mlx"] = mx.__version__
            paths["candle"] = suite.REPO_ROOT / "tools" / "candle_bench" / "target" / "release" / "candle_bench"
        data["sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
