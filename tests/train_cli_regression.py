"""Exercise the installed training CLI in a clean directory, without a GPU."""
from __future__ import annotations

import json
import math
import os
import struct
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


def check_resume_data(train, work: Path) -> None:
    rows = [{"text": "Đá ☕🌴\U0010ffff"}, {"prompt": "X", "completion": "Y"}, {"text": "z"}]
    original = "\r\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
    escaped = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows).encode()
    messages = {"messages": [{"role": "user", "content": "X"}, {"role": "assistant", "content": "Y"}]}
    chat = "\n".join(json.dumps(row) for row in (rows[0], messages, rows[2])).encode()
    (work / "original.jsonl").write_bytes(original)
    train("--data", "original.jsonl", "--save-ckpt", "partial", steps=2)
    train("--data", "original.jsonl", "--save-ckpt", "reference", steps=3)
    reference = checkpoint(work / "reference")
    for same in (original.replace(b"\r\n", b"\n"), b"\xef\xbb\xbf\n" + escaped + b"\n\n", chat):
        (work / "alternate.jsonl").write_bytes(same)
        resumed = train("--data", "alternate.jsonl", "--resume", "partial", "--save-ckpt", "alternate", steps=1)
        assert resumed["step"] == 3
        actual = checkpoint(work / "alternate")
        for name in reference:
            if name != "meta.json":
                assert actual[name] == reference[name]
    (work / "invalid.jsonl").write_bytes(b'{"text":"\xfb"}')
    assert train("--data", "invalid.jsonl", success=False)["code"] == 5
    for change in (
        [*rows[:-1], {"text": "Z"}],
        [rows[0], {"messages": [{"role": "system", "content": "X"}, {"role": "assistant", "content": "Y"}]}, rows[2]],
        [rows[0], rows[2], rows[1]],
        [{"text": "Đá"}, {"text": " ☕🌴\U0010ffff"}, *rows[1:]],
    ):
        text = "\n".join(json.dumps(row) for row in change)
        (work / "changed.jsonl").write_text(text, encoding="utf-8")
        err = train("--data", "changed.jsonl", "--resume", "partial", success=False)
        assert err["code"] == 6 and "--data" in err["message"]
    meta_file = work / "partial" / "meta.json"
    meta = read_json(meta_file)
    fingerprint = meta["token_crc32"]
    meta["token_crc32"] = fingerprint ^ 1
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    assert train("--data", "original.jsonl", "--resume", "partial", success=False)["code"] == 6
    meta["token_crc32"] = None
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    assert train("--data", "original.jsonl", "--resume", "partial", success=False)["code"] == 6
    del meta["token_crc32"]  # Previous releases stored only the raw JSONL checksum.
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    train("--data", "changed.jsonl", "--resume", "partial", success=False)
    err = train("--data", "alternate.jsonl", "--resume", "partial", success=False)
    assert err["code"] == 6 and "original --data" in err["message"]
    train("--data", "original.jsonl", "--resume", "partial", "--save-ckpt", "upgraded", steps=1)
    assert checkpoint(work / "upgraded") == reference
    assert train("--data", "alternate.jsonl", "--resume", "upgraded", steps=1)["step"] == 4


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
    before = (work / "red.jsonl").read_bytes()
    (work / "bom.jsonl").write_bytes(b"\xef\xbb\xbf" + before)
    train("--data", "bom.jsonl", "--save-ckpt", "with-bom")
    assert (work / "red" / shard).read_bytes() == (work / "with-bom" / shard).read_bytes()
    train("--data", "-", success=False)
    check_resume_data(train, work)
    saved = checkpoint(work / "red")
    aliases = ["red.jsonl", "./red.jsonl", str(work / "red.jsonl"), "blue/../red.jsonl"]
    if os.name == "nt":
        aliases.append("RED.JSONL")
    for name, make_link in (("hard.jsonl", os.link), ("soft.jsonl", os.symlink)):
        try:
            make_link(work / "red.jsonl", work / name)
        except OSError:
            continue  # Some filesystems or accounts do not support links.
        aliases.append(name)
    for alias in aliases:
        err = train("--data", "red.jsonl", "--telemetry", alias, success=False)
        assert err["code"] == 2 and "--telemetry" in err["message"]
        assert (work / "red.jsonl").read_bytes() == before
    for name in saved:
        for flag in ("--resume", "--save-ckpt"):
            err = train("--data", "red.jsonl", flag, "red", "--telemetry", f"./red/{name}", success=False)
            assert err["code"] == 2 and "--telemetry" in err["message"]
            assert checkpoint(work / "red") == saved
    train("--save-ckpt", "unused", "--telemetry", "./unused", success=False)
    assert not (work / "unused").exists()
    (work / "empty").mkdir()
    train("--save-ckpt", "empty", "--telemetry", str(work / "empty" / "meta.json"), success=False)
    assert not list((work / "empty").iterdir())
    (work / "source").mkdir()
    (work / "source" / "meta.json").write_bytes(before)
    err = train("--data", "source/./meta.json", "--save-ckpt", "source", success=False)
    assert err["code"] == 2 and "--data" in err["message"]
    assert checkpoint(work / "source") == {"meta.json": before}
    (work / "base").mkdir()
    (work / "base" / "model-1-of-2.safetensors").write_bytes(b"protected weights")
    for name in ("./red.jsonl", "empty/adapter_model.safetensors", "empty/adapter_config.json",
                 "base/./model-1-of-2.safetensors"):
        err = cli("finetune", "base", "--device", "cpu", "--data", "red.jsonl",
                  "--out", "empty", "--telemetry", name, success=False)
        assert err["code"] == 2 and "--telemetry" in err["message"]
    assert (work / "red.jsonl").read_bytes() == before
    assert (work / "base" / "model-1-of-2.safetensors").read_bytes() == b"protected weights"
    assert not list((work / "empty").iterdir())
    original = checkpoint(work / "blue")
    stage = work / "blue" / ".marrow-saving"
    stage.mkdir()
    (stage / "old-meta.json").write_bytes(b"recovery data")
    for flag, code in (("--resume", 6), ("--save-ckpt", 8)):
        err = train("--data", "blue.jsonl", flag, "blue", "--telemetry", "blocked.log", success=False)
        assert err["code"] == code and "copy" in err["suggested_fix"].lower()
        assert not (work / "blocked.log").exists()
        assert checkpoint(work / "blue") == original
        assert (stage / "old-meta.json").read_bytes() == b"recovery data"
    (work / "recovered").mkdir()
    for name, content in original.items():
        (work / "recovered" / name).write_bytes(content)
    resumed = train("--data", "blue.jsonl", "--resume", "recovered", steps=1)
    assert resumed["step"] == 5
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
    (work / "blocked").write_bytes(b"regular file")
    err = train("--save-ckpt", "blocked", "--telemetry", "uncommitted.log", success=False)
    assert err["code"] == 8 and "cannot save" in err["message"]
    assert not (work / "uncommitted.log").exists()
    err = train("--data", "red.jsonl", "--save-ckpt", "committed", "--telemetry", "blocked/log", success=False)
    assert err["code"] == 8 and "Saved checkpoint at step 4" in err["message"]
    assert checkpoint(work / "committed") == checkpoint(work / "red")
    assert train("--data", "red.jsonl", "--resume", "committed", steps=1)["step"] == 5
    if os.name == "nt":
        prior = checkpoint(work / "red")
        prior_log = (work / "tail.jsonl").read_bytes()
        for held in (shard, "optim-1-of-1.safetensors", "weights.index.json", "meta.json"):
            with (work / "red" / held).open("rb"):
                train("--data", "red.jsonl", "--save-ckpt", "red", "--telemetry", "tail.jsonl", steps=12, success=False)
            assert (work / "tail.jsonl").read_bytes() == prior_log
            assert checkpoint(work / "red") == prior
            assert not (work / "red" / ".marrow-saving").exists()
    train("--data", "red.jsonl", "--save-ckpt", "red", steps=12)
    assert checkpoint(work / "red") == checkpoint(work / "full")
    (work / "red" / shard).write_bytes((work / "blue" / shard).read_bytes())
    train("--resume", "red", "--data", "red.jsonl", success=False)
    train("--demo", "--save-ckpt", "one", "--telemetry", "one.log", "--lr", "5e-4", steps=2)
    train("--demo", "--trace", "train.trace.json", "--lr", "5e-4", steps=2)
    trace_doc = read_json(work / "train.trace.json")
    assert "traceEvents" in trace_doc and len(trace_doc["traceEvents"]) >= 1, trace_doc
    err = train("--data", "red.jsonl", "--trace", "red.jsonl", success=False)
    assert err["code"] == 2 and "--trace" in err["message"]
    err = cli("finetune", "base", "--device", "cpu", "--data", "red.jsonl",
              "--out", "empty", "--trace", "red.jsonl", success=False)
    assert err["code"] == 2 and "--trace" in err["message"]
    err = cli("merge-lora", "base", "--adapter", "empty", "--out", "base", success=False)
    assert err["code"] == 2 and "--out" in err["message"]
    err = cli("merge-lora", "base", "--adapter", "empty", "--out", "empty", success=False)
    assert err["code"] == 2 and "--out" in err["message"]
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
