"""Compare two release marrow_run binaries on identical exported CPU models."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from bench_competitors import COMP_DIR, cosine_sim, measure_cmd_cold, summarize_times

MODELS = ("bge_small_en_v1_5", "llama_85m_prefill", "resnet18_224")
COLD_RUNS = 5


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(name: str, models: Path, binaries: dict[str, Path], out: Path) -> dict:
    model = models / f"{name}.pt2"
    inputs = models / f"{name}_input.npy"
    reference = np.load(models / f"{name}_ref_out.npy", allow_pickle=False)
    output_hash = None
    cold = {key: [] for key in binaries}
    rss = {key: [] for key in binaries}
    commands = {
        key: [str(exe), str(model), "--in", str(inputs), "--out", str(out)]
        for key, exe in binaries.items()
    }

    def verify() -> None:
        nonlocal output_hash
        current = digest(out)
        if output_hash is None:
            output_hash = current
        if current != output_hash:
            raise ValueError(f"{name} output changed between runs or binaries")
        out.unlink()

    for run in range(COLD_RUNS):
        for key in (list(binaries) if run % 2 == 0 else list(reversed(binaries))):
            if sys.platform == "darwin":
                time.sleep(0.5)
            ms, mib = measure_cmd_cold(commands[key])
            if output_hash is None:
                actual = np.load(out, allow_pickle=False)
                cosine = cosine_sim(actual, reference)
                if actual.shape != reference.shape or not cosine >= 0.9999:
                    raise ValueError(f"{name} failed the F32 reference check ({cosine})")
            verify()
            cold[key].append(ms)
            rss[key].append(mib)

    rows = {}
    for key, samples in cold.items():
        rows[key] = {
            **summarize_times(samples),
            "cold_ms": samples,
            "peak_rss_mib": max(rss[key]),
        }
        if name == MODELS[0]:
            # Preserve the native CLI statistic (upper middle sample for even counts).
            args = [*commands[key], "--warmup", "10", "--iters", "30", "--bench"]
            if sys.platform == "darwin":
                time.sleep(3)
            rows[key]["native_bench"] = json.loads(subprocess.check_output(args))
            verify()
    return {
        "model_sha256": digest(model),
        "input_sha256": digest(inputs),
        "output_sha256": output_hash,
        "cosine_vs_pytorch_f32": cosine,
        "all_outputs_identical": True,
        **rows,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--models", type=Path, default=COMP_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-ref", required=True)
    args = parser.parse_args()
    binaries = {"before": args.before.resolve(), "after": args.after.resolve()}
    results = {
        "baseline_ref": args.baseline_ref,
        "system": platform.system(),
        "architecture": platform.machine(),
        "backend": "CpuSimd F32",
        "cold_runs_per_binary": COLD_RUNS,
        "binaries": {key: {"bytes": exe.stat().st_size, "sha256": digest(exe)}
                     for key, exe in binaries.items()},
        "models": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODELS:
            row = compare(name, args.models, binaries, Path(tmp) / "out.npy")
            if any(row[key]["host_cv_pct"] > 10 for key in binaries):
                first = row
                time.sleep(3)
                row = compare(name, args.models, binaries, Path(tmp) / "out.npy")
                if first["output_sha256"] != row["output_sha256"]:
                    raise ValueError(f"{name} output changed on retry")
                row["first_attempt"] = {key: first[key] for key in binaries}
            row["retried"] = "first_attempt" in row
            results["models"][name] = row
            print(name, row["before"]["host_med_ms"], row["after"]["host_med_ms"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
