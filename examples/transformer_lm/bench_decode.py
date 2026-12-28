"""Compare two release builds of the same CPU decode workload."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sample(binary: Path) -> tuple[list[float], list[int]]:
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with subprocess.Popen([str(binary)], stdout=subprocess.PIPE, creationflags=flags) as child:
        timestamps = []
        lines = []
        for row in child.stdout:
            timestamps.append(time.perf_counter_ns())
            lines.append(row)
        if child.wait() or len(lines) != 8:
            raise RuntimeError(f"{binary.name} did not complete eight generations")
    tokens = []
    for index, row in enumerate(lines):
        trial, *ids = map(int, row.split())
        if trial != index or len(ids) != 128 or (index and ids != tokens):
            raise RuntimeError(f"{binary.name} produced inconsistent tokens on run {index}")
        tokens = ids
    # The first line marks the end of the warmup. Each later line ends a generation.
    elapsed = [(end - start) / 1e6 for start, end in zip(timestamps, timestamps[1:])]
    return elapsed, tokens


def compare(baseline: Path, candidate: Path) -> dict:
    binaries = {"A": baseline.resolve(strict=True), "B": candidate.resolve(strict=True)}
    records = []
    samples = {"A": [], "B": []}
    reference = None
    for label in "ABBABAAB":
        elapsed, tokens = sample(binaries[label])
        if reference is not None and reference != tokens:
            raise RuntimeError("Different greedy tokens. Refusing to compare latencies.")
        reference = tokens
        records.append({"build": label, "warm_ms": elapsed})
        samples[label].extend(elapsed)

    medians = {key: statistics.median(values) for key, values in samples.items()}
    return {
        "workload": "marrow_transformer_lm.decode.main",
        "hardware": {"os": platform.system(), "arch": platform.machine(), "cpu": platform.processor()},
        "backend": "CpuSimd",
        "precision": "f32",
        "batch": 1,
        "prompt_tokens": 64,
        "generated_tokens": 128,
        "timing": "Wall time between output lines, including prefill, decode and output",
        "warmup_per_process": 1,
        "sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in binaries.items()},
        "measurements": records,
        "greedy_tokens": reference,
        "median_ms": medians,
        "speedup_of_B_vs_A": medians["A"] / medians["B"],
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
