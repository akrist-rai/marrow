"""Diagnose steady inference runs without reclassifying noisy latency as clean."""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np


def jitter(values):
    return statistics.stdev(values) * 100 / statistics.mean(values)


def summarize_trace(trace):
    host = np.asarray(trace["host_ms"], dtype=float)
    if host.shape != (360,) or not np.all(np.isfinite(host) & (host > 0)):
        raise ValueError("expected 360 positive, finite times")
    # Every replay counts, including stalls. Keep the single-request metric.
    windows = host.reshape(12, 30).mean(axis=1)
    result = {"window_mean_cv_pct": jitter(windows)}
    if "device_ms" not in trace:
        return result
    device = np.asarray(trace["device_ms"], dtype=float)
    if device.shape != host.shape or not np.all(np.isfinite(device) & (device >= 0)):
        raise ValueError("invalid device samples")
    if np.std(device) and np.std(host):
        result["host_device_correlation"] = float(np.corrcoef(host, device)[0, 1])
    # Elapsed host time approximates completion timestamps. It excludes
    # inter-replay bookkeeping, so the peak is a diagnostic, not a clock.
    excess = np.maximum(device - np.median(device), 0)
    if excess.sum() > 0:
        frequencies = np.arange(20, 301)
        angles = np.outer(frequencies, host.cumsum()) * (2 * np.pi / 1000)
        coherence = np.abs((np.exp(1j * angles) * excess).sum(axis=1)) / excess.sum()
        peak = int(coherence.argmax())
        result["peak_hz"] = int(frequencies[peak])
        result["peak_concentration"] = float(coherence[peak])
    return result


def describe(entry):
    runs = entry["runs"]
    metrics = {
        "launch_median_cv_pct": jitter([row["host_med_ms"] for row in runs]),
        "request_cv_pct": [row["host_cv_pct"] for row in runs],
    }
    if all("timing_trace" in row for row in runs):
        metrics["traces"] = [summarize_trace(row["timing_trace"]) for row in runs]
    return metrics


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {}
    for path in args.files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["warmup"], data["iters"]) != (240, 360):
            parser.error("use --steady when collecting samples")
        result[path.name] = {
            name: {runner: describe(entry) for runner, entry in case.items()}
            for name, case in data["cases"].items()
        }
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
