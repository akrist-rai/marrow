"""Paired Metal graph ablation with the same binary, input and optimizer for each pair."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys

import bench_competitors as bench

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def paired(measure, training, precision, layout):
    records = []
    for side in layout:
        os.environ["MARROW_METAL_COMPILE"] = side
        sample = measure()
        if "error" in sample:
            raise RuntimeError(sample["error"])
        if not math.isfinite(sample["host_med_ms"]) or sample["host_med_ms"] <= 0:
            raise ValueError("Invalid latency")
        if training:
            if not all(math.isfinite(value) for value in [sample["loss0"], *sample["loss_samples"]]):
                raise ValueError("Invalid training loss")
            if sample["effective_precision"] != precision:
                raise ValueError("Unmatched precision")
            if sample["updates"] != 40 or len(sample["loss_samples"]) != 30:
                raise ValueError("Incomplete optimizer run")
        elif not sample["parity_pass"] or not sample["used_static_graph"]:
            raise ValueError("Output mismatch")
        records.append(dict(compiled=bool(int(side)), **sample))
    if training:
        ref = records[0]
        for other in records[1:]:
            losses = zip(ref["loss_samples"], other["loss_samples"], strict=True)
            if abs(ref["loss0"] - other["loss0"]) > 1e-3 or max(abs(a-b) for a,b in losses) > 0.01:
                raise ValueError("Loss mismatch")
    baseline, compiled = (
        median(row["host_med_ms"] for row in records if row["compiled"] == enabled)
        for enabled in (False, True)
    )
    return {"native_ms": baseline, "compiled_ms": compiled, "speedup": baseline / compiled,
            "noisy": any(row["host_cv_pct"] > 10 for row in records), "runs": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("requires Metal on macOS")
    inference = bench.build_marrow_inf_dual_runner()
    training = bench.build_marrow_train_dual_runner()
    results = {}
    original = os.environ.get("MARROW_METAL_COMPILE")
    try:
        for name in ("bge_small_en_v1_5", "llama_85m_prefill"):
            for mode, precision in enumerate(("f32", "fp16")):
                label = f"inference_{name}_{precision}"
                results[label] = paired(
                    lambda: bench.bench_marrow_inf(inference, name, mode, precision, 10, 30),
                    False, precision, "01101001")
                print(label, results[label]["speedup"], flush=True)
        for name, tag, data, _, meta, _ in bench.training_cases():
            for precision, mode in (("f32", 0), ("fp16", 2)):
                # Native MiniResNet routes all FP16 requests to F32.
                if tag == "resnet" and mode == 2:
                    continue
                label = f"train_{name}_{precision}"
                results[label] = paired(
                    lambda: bench.bench_marrow_train(training, tag, data, meta, mode, 10, 30),
                    True, precision, "01101001")
                print(label, results[label]["speedup"], flush=True)
    finally:
        if original is None:
            os.environ.pop("MARROW_METAL_COMPILE", None)
        else:
            os.environ["MARROW_METAL_COMPILE"] = original
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data = {"platform": platform.platform(), "warmup": 10, "iters": 30,
            "order": "ABBA BAAB", "A": "individual operators", "B": "compiled stack",
            "metric": "median of per-process host medians in ms", "cases": results}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
