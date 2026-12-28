"""Exercise the installed training CLI in a clean directory, without a GPU."""
from __future__ import annotations

import json
import math
import struct
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def tensors(path: Path) -> dict:
    with path.open("rb") as file:
        return json.loads(file.read(int.from_bytes(file.read(8), "little")))


def checkpoint(path: Path) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in path.iterdir() if file.is_file()}


def history(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def initial_gradient(path: Path, norm: float) -> list[float]:
    # AdamW's first moment has the direction of the first gradient. Restore its
    # pre-clip length from telemetry, then compare independent microbatches.
    shard = path / "optim-1-of-1.safetensors"
    raw = shard.read_bytes()
    offset = 8 + int.from_bytes(raw[:8], "little")
    entries = tensors(shard)
    vector = []
    for name, meta in sorted(entries.items()):
        if name.endswith(".m"):
            lo, hi = meta["data_offsets"]
            vector.extend(struct.unpack_from(f"<{(hi - lo) // 4}f", raw, offset + lo))
    size = math.hypot(*vector)
    assert size > 0
    return [value * norm / size for value in vector]


def run_suite(exe: Path, work: Path) -> None:
    def cli(*args: str, success: bool = True) -> dict:
        result = subprocess.run(
            [str(exe), *args, "--format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=work,
            timeout=60,
            check=False,
        )
        assert (result.returncode == 0) == success, (args, result)
        data = json.loads(result.stdout or result.stderr)
        if success:
            assert data["status"] == "ok"
        else:
            assert data["status"] == "error" and data["code"] == result.returncode
            assert data["message"]
        return data

    def train(*args: str, steps: int = 4, success: bool = True) -> dict:
        return cli("train", "--device", "cpu", "--steps", str(steps), *args, success=success)

    for case, answer in (("red", "red"), ("blue", "blue")):
        content = {"messages": [{"role": "user", "content": "What color?"}, {"role": "assistant", "content": answer}]}
        (work / f"{case}.jsonl").write_text(json.dumps(content) + "\n", encoding="utf-8")
        train("--data", f"{case}.jsonl", "--save-ckpt", case)
    shard = "model-1-of-1.safetensors"
    assert (work / "red" / shard).read_bytes() != (work / "blue" / shard).read_bytes()
    (work / "empty.jsonl").write_text("{}\n", encoding="utf-8")
    for bad in (
        ("--data", "missing.jsonl"), ("--data", "empty.jsonl"), ("--lr", "invalid"),
        ("--arch", "unknown"), ("--typo",), ("--grad-checkpoint",), ("--seq-len", "0"),
        ("--data", "blue.jsonl", "--resume", "red"), ("--resume", "red", "--arch", "small"),
        ("--save-ckpt", "red.jsonl"), ("--telemetry", "red.jsonl/log"),
    ):
        train(*bad, success=False)
    cli("eval", "missing", "--device", "cpu", "--data", "missing.jsonl", success=False)
    help_run = subprocess.run([str(exe), "train", "--device", "cpu", "--help"], cwd=work, capture_output=True, check=True)
    assert b"usage" in help_run.stdout and b"TRAIN_OK" not in help_run.stdout
    train("--data", "red.jsonl", "--save-ckpt", "full", "--telemetry", "full.jsonl", steps=12)
    train("--data", "red.jsonl", "--resume", "red", "--save-ckpt", "resumed", "--telemetry", "tail.jsonl", steps=8)
    assert checkpoint(work / "full") == checkpoint(work / "resumed")
    for before, after in zip(history(work / "full.jsonl")[4:], history(work / "tail.jsonl"), strict=True):
        for key in ("step", "loss", "grad_norm", "lr"):
            assert before[key] == after[key], key
    index = read_json(work / "full" / "optim.index.json")["weight_map"]
    states = tensors(work / "full" / "optim-1-of-1.safetensors")
    assert set(states) == set(index) and "__step__" in states
    assert set(index.values()) == {"optim-1-of-1.safetensors"}
    if os.name == "nt":
        prior = checkpoint(work / "red")
        for held in (shard, "optim-1-of-1.safetensors", "weights.index.json", "meta.json"):
            with (work / "red" / held).open("rb"):
                train("--data", "red.jsonl", "--save-ckpt", "red", steps=12, success=False)
            assert checkpoint(work / "red") == prior
            assert not (work / "red" / ".marrow-saving").exists()
    train("--data", "red.jsonl", "--save-ckpt", "red", steps=12)
    assert checkpoint(work / "red") == checkpoint(work / "full")
    (work / "red" / shard).write_bytes((work / "blue" / shard).read_bytes())
    train("--resume", "red", "--data", "red.jsonl", success=False)
    train("--demo", "--save-ckpt", "one", "--telemetry", "one.log", "--lr", "5e-4", steps=2)
    result = train("--grad-accum", "4", "--save-ckpt", "four", "--telemetry", "four.log", "--lr", "5e-4", steps=2)
    assert result["step"] == 2 and result["microbatches"] == 8 and result["first_loss"] > 0
    assert abs(history(work / "one.log")[0]["grad_norm"] - history(work / "four.log")[0]["grad_norm"]) < 1e-4
    assert (work / "one" / shard).read_bytes() == (work / "four" / shard).read_bytes()
    vectors = []
    for name, text, accum in (("left", "abcde", 1), ("right", "efghi", 1), ("both", "abcdefghi", 2)):
        (work / f"{name}.jsonl").write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
        train("--data", f"{name}.jsonl", "--seq-len", "4", "--grad-accum", str(accum),
              "--save-ckpt", name, "--telemetry", f"{name}.log", steps=1)
        norm = history(work / f"{name}.log")[0]["grad_norm"]
        vectors.append(initial_gradient(work / name, norm))
    error = math.hypot(*[(a + b) / 2 - mean for a, b, mean in zip(*vectors, strict=True)])
    assert error < 1e-4, error
    print("PASS train JSONL, errors, checkpoint rollback, resume, AdamW and gradient accumulation")
    print(f"First update, L2 error against the mean of two independent gradients: {error:.8g}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    with tempfile.TemporaryDirectory(prefix="marrow-train-") as tmp:
        run_suite(Path(sys.argv[1]).resolve(), Path(tmp))
