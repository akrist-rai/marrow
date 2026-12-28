"""Counterbalanced, warm inference on Windows. Each runner has its own process."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

import bench_competitors as suite
from compare_benchmarks import exclusion

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ORDER = ("ABDC", "BCAD", "CDBA", "DACB")
RUNNERS = dict(A="marrow_cuda_graph", B="pytorch_cuda_graph", C="ort_cuda_graph", D="previous_cuda_graph")
PREFILL_PAIR = {key: RUNNERS[key] for key in ("A", "D")}
PREFILL_PAIR_ORDERS = ("AD", "DA", "DA", "AD", "AD", "DA")
CONV_RUNNERS = {**RUNNERS, "E": "pytorch_cuda_compile", "F": "pytorch_cuda_eager"}
CONV_ORDERS = tuple("".join("ABCDEF"[(offset + index) % 6] for index in (0, 1, 5, 2, 4, 3))
                    for offset in range(6))
MODELS = ("bge_small_en_v1_5", "llama_85m_prefill")
WARMUP, ITERS = 10, 30
MODES = {"f32": 0, "tf32": 1, "fp16": 2}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(which, model, runner, cubin, precision):
    if which in "AD":
        return suite.bench_marrow_inf(Path(runner), model, MODES[precision], precision, WARMUP, ITERS, cuda_cubin=Path(cubin))
    reference = np.load(suite.COMP_DIR / f"{model}_ref_out.npy")
    if which == "B":
        return suite.bench_pytorch_cuda_graph(model, precision, WARMUP, ITERS, reference)
    if which == "E":
        return suite.bench_pytorch_cuda_compile(model, precision, WARMUP, ITERS, reference)
    if which == "F":
        return suite.bench_pytorch_inf(model, "cuda", precision, WARMUP, ITERS, reference)
    return suite.bench_ort(model, "cuda_graph", precision, WARMUP, ITERS, reference)


def measure(model, current, baseline, runners=RUNNERS, orders=ORDER, precision="fp16"):
    runs = {name: [] for name in runners.values()}
    for order in orders:
        for which in order:
            runner, cubin = baseline if which == "D" else current
            cmd = [sys.executable, __file__, "--worker", which, model, str(runner), str(cubin), precision]
            if ITERS == 360:
                cmd.append("--steady")
            if ITERS == 180:
                cmd.append("--long")
            proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            row.update(warmup=WARMUP, iters=ITERS)
            issue = exclusion(row, False)
            tier = {"E": "compiled", "F": "eager"}.get(which, "static_graph")
            if issue or row["precision"] != precision or row["tier"] != tier:
                raise RuntimeError(f"{model} {which} failed validation ({issue}): {row}")
            if which in "AD" and not row["used_static_graph"]:
                raise RuntimeError(f"{model} {which} fell back to manual replay")
            runs[runners[which]].append(row)
        print(model, order, [rows[-1]["host_med_ms"] for rows in runs.values()], flush=True)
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


def startup(model, current, baseline, precision="fp16"):
    """Separate whole-process cost from warm latency. Driver and file caches may be warm."""
    runs = {"current": [], "previous": []}
    for order in ("AD", "DA", "DA", "AD"):
        for which in order:
            runner, cubin = current if which == "A" else baseline
            row = suite.bench_marrow_inf(runner, model, MODES[precision], precision, 0, 1, cuda_cubin=cubin)
            if not row.get("parity_pass") or not row.get("used_static_graph"):
                raise RuntimeError((model, which, row))
            runs["current" if which == "A" else "previous"].append(row["process_ms_including_all_iterations"])
    return {key: {"median_ms": statistics.median(values), "runs_ms": values} for key, values in runs.items()}


def main():
    global WARMUP, ITERS
    parser = argparse.ArgumentParser()
    parser.add_argument("--steady", action="store_true", help="240 warmups, 360 samples and per-replay timing diagnostics")
    parser.add_argument("--long", action="store_true", help="Use 40 warmups and 180 timed iterations per process")
    parser.add_argument("--worker", nargs=5, help=argparse.SUPPRESS)
    parser.add_argument("--precision", choices=tuple(MODES), default="fp16")
    parser.add_argument("--baseline", type=Path, help="Previous p12_inf executable")
    parser.add_argument("--baseline-cubin", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--startup", action="store_true", help="Also measure process start, setup, capture, one replay and exit")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prefill-pair", action="store_true", help="Alternate current and previous Llama binaries in six orders")
    group.add_argument("--resnet", action="store_true", help="Compare ResNet18 including eager and compiled PyTorch")
    group.add_argument("--prefill", action="store_true", help="Compare Llama including eager and compiled PyTorch")
    args = parser.parse_args()
    if args.steady and args.long:
        parser.error("select either --long or --steady")
    if args.steady:
        WARMUP, ITERS = 240, 360
        os.environ["MARROW_BENCH_TRACE"] = "1"
    if args.long:
        WARMUP, ITERS = 40, 180
    if args.worker:
        print(json.dumps(sample(*args.worker), allow_nan=False))
        return
    if not (args.baseline and args.baseline_cubin and args.output):
        parser.error("pass --baseline, --baseline-cubin and --output")
    import torch
    import onnxruntime as ort

    baseline = args.baseline.resolve(), args.baseline_cubin.resolve()
    current_cubin = suite.REPO_ROOT / "build" / "marrow_cuda_graph_ops.cubin"
    if baseline[0].is_relative_to(suite.REPO_ROOT / "build" / "p12_cg_dual_ws"):
        parser.error("keep the previous executable outside the build workspace")
    current = suite.build_marrow_inf_dual_runner(), current_cubin
    dev = torch.cuda.get_device_name(0)
    models, runners, orders = MODELS, RUNNERS, ORDER
    if args.prefill_pair:
        models, runners, orders = ("llama_85m_prefill",), PREFILL_PAIR, PREFILL_PAIR_ORDERS
    if args.resnet or args.prefill:
        model = "resnet18_224" if args.resnet else "llama_85m_prefill"
        models, runners, orders = (model,), CONV_RUNNERS, CONV_ORDERS
    data = {"precision": args.precision, "order": orders, "runners": runners, "cuda_device": dev, "torch": torch.__version__,
            "ort": ort.__version__, "warmup": WARMUP, "iters": ITERS,
            "binary_sha256": {key: [digest(path) for path in pair]
                              for key, pair in (("previous", baseline), ("current", current))},
            "inputs": {name: digest(suite.COMP_DIR / f"{name}_input.npy") for name in models},
            "model_sha256": {name: {suffix: digest(suite.COMP_DIR / f"{name}{suffix}") for suffix in
                                     (".pt2", ".safetensors", "_ref_out.npy",
                                      "_fp16.onnx" if args.precision == "fp16" else "_f32.onnx")}
                             for name in models},
            "cases": {name: measure(name, current, baseline, runners, orders, args.precision) for name in models}}
    if args.resnet or args.prefill:
        from importlib.metadata import version
        data["triton_windows"] = version("triton-windows")
        data["pt2"] = digest(suite.COMP_DIR / f"{models[0]}.pt2")
    if args.startup:
        data["startup_order"] = ["AD", "DA", "DA", "AD"]
        data["process_including_capture_and_one_replay"] = {name: startup(name, current, baseline, args.precision) for name in models}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
