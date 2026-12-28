"""Report the fastest measured peer per model and precision in one benchmark run."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from itertools import permutations
from statistics import median
import json
import math
from numbers import Real
import sys
from pathlib import Path


def finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def exclusion(row: dict, training: bool) -> str:
    if "error" in row:
        return "runner error"
    if row.get("parity_pass") is not True:
        return "failed or missing parity"
    if not finite(row.get("host_med_ms")) or row["host_med_ms"] <= 0:
        return "invalid host time"
    if not finite(row.get("host_cv_pct")) or row["host_cv_pct"] < 0:
        return "invalid host CV"
    if row.get("used_static_graph") is False:
        return "graph fallback"
    if row.get("precision") not in ("f32", "tf32", "fp16", "amp_fp16") or precision(row) != row["precision"]:
        return "unmatched effective precision"
    if not isinstance(row.get("warmup"), int) or not isinstance(row.get("iters"), int):
        return "legacy or missing sample counts"
    if row["warmup"] < 1 or row["iters"] < 2:
        return "insufficient samples"
    if training:
        if row.get("master_dtype") != "f32" or row.get("adamw_bias_correction") is not True:
            return "optimizer mismatch"
        if row.get("updates") != row["warmup"] + row["iters"]:
            return "skipped updates"
        losses = row.get("loss_samples")
        if not isinstance(losses, list) or len(losses) != row["iters"] or not all(map(finite, losses)):
            return "incomplete loss trajectory"
        if not finite(row.get("loss0")) or not row.get("reference"):
            return "missing initial loss or reference"
    elif not finite(row.get("cosine_sim")) or not finite(row.get("relative_l2")):
        return "missing inference quality"
    return ""


def eligible(row: dict, training: bool) -> bool:
    return not exclusion(row, training)


def precision(row: dict) -> str:
    requested = row["precision"]
    effective = row.get("effective_precision", requested)
    if requested == "amp_fp16" and effective == "fp16":
        return requested
    return effective


def accelerator(name: str) -> str:
    if "_cuda_" in name:
        return "cuda"
    if "_metal_" in name or "_mps_" in name or name in ("candle_metal", "pytorch_mps") or name.startswith("mlx_"):
        return "metal"
    # ORT CoreML allows CPU and Neural Engine execution. CPU rows have their own scope.
    return ""


def matches(name: str, row: dict, peer: str, other: dict) -> bool:
    return (
        not peer.startswith("marrow_")
        and bool(accelerator(name)) and accelerator(name) == accelerator(peer)
        and precision(row) == precision(other)
        and row["warmup"] == other["warmup"] and row["iters"] == other["iters"]
        and row.get("reference") == other.get("reference")
    )


def compare(data: dict):
    for track in ("track1_inference", "track2_training"):
        training = track == "track2_training"
        for model, entries in data.get(track, {}).items():
            rows = {k: v for k, v in entries.items() if eligible(v, training)}
            for name, row in rows.items():
                if not name.startswith("marrow_"):
                    continue
                peers = [
                    (v["host_med_ms"], k, v) for k, v in rows.items()
                    if matches(name, row, k, v)
                ]
                if not peers:
                    yield model, name, row["host_med_ms"], "unmatched", None, "no matched peer"
                    continue
                ms, peer, other = min(peers)
                status = "lower" if row["host_med_ms"] < ms else "higher"
                if row["host_med_ms"] == ms:
                    status = "equal"
                cv = max(row["host_cv_pct"], other["host_cv_pct"])
                gap_pct = 100 * abs(row["host_med_ms"] - ms) / min(row["host_med_ms"], ms)
                if 0 < gap_pct <= cv:
                    status = "close"
                if cv > 10:
                    status = "noisy"
                if training and row["reference"] not in rows:
                    status = "missing reference"
                yield model, name, row["host_med_ms"], peer, ms, status


def balanced_comparisons(data: dict):
    """Compare process medians only after validating all reported orders."""
    runners, orders = data.get("runners"), data.get("order")
    if not runners or not orders or len(runners) < 2 or len(orders) % len(runners):
        raise ValueError("incomplete runner schedule")
    repeat = len(orders) // len(runners)
    expected = Counter({key: repeat for key in runners})
    width = len(runners)
    if any(len(order) != width or set(order) != set(runners) for order in orders):
        raise ValueError("order is not a permutation of the runners")
    pairs = Counter(pair for order in orders for pair in zip(order, order[1:]))
    if any(Counter(column) != expected for column in zip(*orders)):
        raise ValueError("unbalanced positions")
    if pairs != Counter({pair: repeat for pair in permutations(runners, 2)}):
        raise ValueError("unbalanced adjacent pairs")
    if len(set(runners.values())) != width:
        raise ValueError("duplicate runner name")
    for model, entries in data["cases"].items():
        if set(entries) != set(runners.values()):
            raise ValueError(f"{model} runner list differs from schedule")
        current = [key for key in entries if key in ("marrow", "marrow_cuda_graph", "marrow_metal_graph")]
        if len(current) != 1:
            raise ValueError(f"{model} needs one current marrow runner")
        name = current[0]
        training = name == "marrow"
        device = "metal" if training else accelerator(name)
        timings = {}
        modes = set()
        noisy = {}
        for key, entry in entries.items():
            runs = entry.get("runs", [])
            if len(runs) != len(orders):
                raise ValueError(f"{model} {key} missing process")
            if len({row.get("tier") for row in runs}) != 1:
                raise ValueError(f"{model} {key} mixed execution tiers")
            for row in runs:
                reason = exclusion(row, training)
                if reason:
                    raise ValueError(f"{model} {key} {reason}")
                if (row["warmup"], row["iters"]) != (data["warmup"], data["iters"]):
                    raise ValueError(f"{model} {key} sampling mismatch")
                modes.add((precision(row), row.get("reference")))
            timings[key] = [Decimal(str(r["host_med_ms"])) for r in runs]
            noisy[key] = max(r["host_cv_pct"] for r in runs)
        if len(modes) != 1:
            raise ValueError(f"{model} mixed precision or reference")
        # Older binaries and hybrid providers are controls, not same-device peers.
        peers = [key for key in timings if key != name and accelerator(key) == device
                 and key.startswith(("pytorch_", "mlx_", "candle_", "ort_"))]
        # Only the explicit two-build control can compare against old marrow.
        if set(timings) == {"marrow_cuda_graph", "previous_cuda_graph"}:
            peers = ["previous_cuda_graph"]
        if not peers:
            raise ValueError(f"{model} has no matched same-device competitor")
        peer = min(peers, key=lambda key: (median(timings[key]), key))
        a, b = timings[name], timings[peer]
        left, right = median(a), median(b)
        wins = sum(x < y for x, y in zip(a, b))
        ties = sum(x == y for x, y in zip(a, b))
        cv = max(noisy[name], noisy[peer])
        gap = float(100 * abs(left - right) / min(left, right))
        status = "equal" if left == right else "lower" if left < right else "higher"
        if 0 < gap <= cv:
            status = "close"
        if cv > 10:
            status = "noisy"
        yield (model, next(iter(modes))[0], name, left, peer, right,
               f"{wins}/{ties}/{len(a) - wins - ties}", status)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "cases" in data:
            try:
                lines = list(balanced_comparisons(data))
            except (KeyError, ValueError) as exc:
                parser.error(f"{path.name} {exc}")
            print(path.name)
            print("model\tprecision\tmarrow run\tms\tcomparison runner\tms\torders W/T/L\tmarrow latency")
            for line in lines:
                print(*line, sep="\t")
            continue
        if not any(k in data for k in ("track1_inference", "track2_training")):
            parser.error(f"{path.name} has no warm inference or training records")
        print(path.name)
        print("model\tmarrow run\tms\tfastest measured peer\tms\tmarrow latency")
        for pair in compare(data):
            print(*pair, sep="\t")
        for track in ("track1_inference", "track2_training"):
            for model, entries in data.get(track, {}).items():
                for name, row in entries.items():
                    reason = exclusion(row, track == "track2_training")
                    if not reason and not accelerator(name):
                        reason = "separate CPU or hybrid provider"
                    if reason:
                        print(f"excluded {model} {name} ({reason})", file=sys.stderr)


if __name__ == "__main__":
    main()
