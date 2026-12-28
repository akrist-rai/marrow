"""Measure time and peak process RSS for Metal QKV packing or Metal 4 kernels."""
import argparse
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np

import bench_competitors as suite

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
MODEL = "llama_85m_prefill"


def sample(runner, out, enabled, reference, model, precision, compare_mpp):
    fixtures = suite.COMP_DIR
    cmd = ["/usr/bin/time", "-l", str(runner), str(fixtures / f"{model}.pt2"),
           str(fixtures / f"{model}_input.npy"), str(out), str(int(precision == "fp16")), "10", "30"]
    env = dict(os.environ, MARROW_METAL_COMPILE="1", MARROW_METAL_PACK_QKV=str(int(enabled or compare_mpp)),
               MARROW_METAL_MPP=str(int(compare_mpp and enabled)), MARROW_METAL_REPORT_PATH="1")
    result = subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)
    active = "marrow_metal_encoder=mpp" in result.stderr or "marrow_metal_prefill=mpp" in result.stderr
    if active != (compare_mpp and enabled):
        raise RuntimeError("Requested and observed Metal execution paths differ")
    raw = json.loads(result.stdout.strip().splitlines()[-1])
    peak = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
    measured = np.load(out)
    if measured.shape == (reference.size,):
        measured = measured.reshape(reference.shape)
    quality = suite.inference_quality(measured, reference, precision)
    if not quality["parity_pass"] or not raw["used_cuda_graph"] or not peak:
        raise RuntimeError(f"Invalid Metal measurement {quality}")
    return dict(quality, mpp=active, packed=enabled if not compare_mpp else None, host_med_ms=raw["host_med_ms"],
                host_cv_pct=raw["host_cv_pct"], peak_rss_bytes=int(peak[1]))


def measure(runner, model, precision, compare_mpp):
    reference = np.load(suite.COMP_DIR / f"{model}_ref_out.npy")
    with tempfile.TemporaryDirectory() as tmp:
        runs = [sample(runner, Path(tmp) / f"{i}.npy", flag == "1", reference, model, precision, compare_mpp)
                for i, flag in enumerate("01101001")]
    data = {"platform": platform.platform(), "model": model, "precision": precision,
            "warmup": 10, "iters": 30, "runs": runs}
    names = ("mpsgraph", "metal4") if compare_mpp else ("separate", "packed")
    for enabled, key in enumerate(names):
        rows = [row for row in runs if row["mpp" if compare_mpp else "packed"] == enabled]
        data[key] = {
            "median_ms": median(row["host_med_ms"] for row in rows),
            "median_peak_rss_bytes": median(row["peak_rss_bytes"] for row in rows),
            "noisy": any(row["host_cv_pct"] > 10 for row in rows),
        }
        print(model, precision, key, data[key], flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compare-mpp", action="store_true", help="Compare Metal 4 with the previous compiler")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("requires Metal on macOS")
    runner = suite.build_marrow_inf_dual_runner()
    if args.compare_mpp:
        data = {f"{model}_{precision}": measure(runner, model, precision, True)
                for model in ("bge_small_en_v1_5", MODEL) for precision in ("f32", "fp16")}
    else:
        data = measure(runner, MODEL, "fp16", False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
