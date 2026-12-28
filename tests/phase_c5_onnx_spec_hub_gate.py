"""End-to-end verification gate for Wave C5: ONNX importer, N-gram speculative decode, marrow_hub, and Python wrapper."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import phase_b1_llm_gate as b1  # noqa: E402


def encode_varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def encode_bytes_field(field_number: int, payload: bytes) -> bytes:
    return encode_varint((field_number << 3) | 2) + encode_varint(len(payload)) + payload


def encode_string_field(field_number: int, text: str) -> bytes:
    return encode_bytes_field(field_number, text.encode("utf-8"))


def encode_tensor_f32(name: str, dims: list[int], values: list[float]) -> bytes:
    body = bytearray()
    for dim in dims:
        body.extend(encode_varint((1 << 3) | 0))
        body.extend(encode_varint(dim))
    body.extend(encode_varint((2 << 3) | 0))
    body.extend(encode_varint(1))
    raw = struct.pack(f"<{len(values)}f", *values)
    body.extend(encode_string_field(8, name))
    body.extend(encode_bytes_field(9, raw))
    return bytes(body)


def build_gemm_relu_onnx() -> bytes:
    graph = bytearray()
    graph.extend(encode_bytes_field(11, encode_string_field(1, "input_x")))
    graph.extend(encode_bytes_field(12, encode_string_field(1, "output_y")))
    # input_x: [2, 3], weight: [3, 2], bias: [2]
    weights = [1.0, -2.0, 0.5, 3.0, -1.0, 0.25]
    bias = [0.5, -0.5]
    graph.extend(encode_bytes_field(5, encode_tensor_f32("weight", [3, 2], weights)))
    graph.extend(encode_bytes_field(5, encode_tensor_f32("bias", [2], bias)))
    node0 = (
        encode_string_field(1, "input_x")
        + encode_string_field(1, "weight")
        + encode_string_field(1, "bias")
        + encode_string_field(2, "hidden")
        + encode_string_field(4, "Gemm")
    )
    node1 = (
        encode_string_field(1, "hidden")
        + encode_string_field(2, "output_y")
        + encode_string_field(4, "Relu")
    )
    graph.extend(encode_bytes_field(1, node0))
    graph.extend(encode_bytes_field(1, node1))
    opset = encode_varint((2 << 3) | 0) + encode_varint(21)
    return encode_varint((1 << 3) | 0) + encode_varint(9) + encode_bytes_field(7, bytes(graph)) + encode_bytes_field(8, opset)


def write_npy_f32(path: Path, shape: tuple[int, ...], values: list[float]) -> None:
    header_body = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape!r}, }}".encode("ascii")
    pad_len = (16 - ((10 + len(header_body) + 1) % 16)) % 16
    header = header_body + (b" " * pad_len) + b"\n"
    with path.open("wb") as handle:
        handle.write(b"\x93NUMPY\x01\x00")
        handle.write(struct.pack("<H", len(header)))
        handle.write(header)
        handle.write(struct.pack(f"<{len(values)}f", *values))


def read_npy_f32(path: Path) -> list[float]:
    raw = path.read_bytes()
    header_len = struct.unpack("<H", raw[8:10])[0]
    payload = raw[10 + header_len :]
    count = len(payload) // 4
    return list(struct.unpack(f"<{count}f", payload))


def main() -> int:
    run_exe = ROOT / "build" / ("marrow_run.exe" if os.name == "nt" else "marrow_run")
    hub_exe = ROOT / "build" / ("marrow_hub.exe" if os.name == "nt" else "marrow_hub")
    assert run_exe.exists(), f"missing {run_exe}"
    assert hub_exe.exists(), f"missing {hub_exe}"
    env = dict(os.environ)
    env["MARROW_CUDA_CUBIN"] = str(ROOT / "build" / "marrow_cuda_train_ops.cubin")
    receipt: dict = {"status": "fail"}

    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir)
        onnx_path = work_dir / "mlp.onnx"
        in_npy = work_dir / "input.npy"
        out_npy = work_dir / "output.npy"
        onnx_path.write_bytes(build_gemm_relu_onnx())
        input_vals = [1.0, 2.0, -1.0, 0.5, -1.0, 2.0]
        write_npy_f32(in_npy, (2, 3), input_vals)

        onnx_proc = subprocess.run(
            [str(run_exe), str(onnx_path), "--in", str(in_npy), "--out", str(out_npy), "--format", "json"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert onnx_proc.returncode == 0, f"onnx failed: {onnx_proc.stdout} {onnx_proc.stderr}"
        actual = read_npy_f32(out_npy)
        expected = [3.5, 3.25, 0.0, 0.0]
        max_abs = max(abs(a - b) for a, b in zip(actual, expected))
        print("ONNX:", actual, "expected:", expected, f"max_abs={max_abs:.2e}")
        assert max_abs < 1.0e-5
        receipt["onnx"] = {"actual": actual, "expected": expected, "max_abs": max_abs}

    gguf_path = b1.find_gguf_path()
    qwen_dir = b1.find_qwen3_dir()
    tok_path = qwen_dir / "tokenizer.json"
    if gguf_path.exists() and tok_path.exists():
        prompt = "Repeat the list exactly: alpha beta gamma delta epsilon. Repeat the list exactly: alpha beta gamma"
        base_cmd = [
            str(run_exe),
            "generate",
            str(gguf_path),
            "--tokenizer",
            str(tok_path),
            "--prompt",
            prompt,
            "--max-tokens",
            "32",
            "--kv-dtype",
            "fp16",
            "--json",
        ]
        greedy_proc = subprocess.run(base_cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
        spec_proc = subprocess.run([*base_cmd, "--speculative", "ngram"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
        assert greedy_proc.returncode == 0, f"greedy failed: {greedy_proc.stdout} {greedy_proc.stderr}"
        assert spec_proc.returncode == 0, f"spec failed: {spec_proc.stdout} {spec_proc.stderr}"
        greedy_data = json.loads(greedy_proc.stdout.strip().splitlines()[-1])
        spec_data = json.loads(spec_proc.stdout.strip().splitlines()[-1])
        greedy_ids = greedy_data["token_ids"]
        spec_ids = spec_data["token_ids"]
        print(f"SPEC: greedy_len={len(greedy_ids)} spec_len={len(spec_ids)} accepted={spec_data['spec_accepted']} proposed={spec_data['spec_proposed']}")
        assert greedy_ids == spec_ids, f"speculative mismatch:\ngreedy={greedy_ids}\nspec={spec_ids}"
        assert int(spec_data["spec_accepted"]) > 0
        receipt["speculative_ngram"] = {
            "exact_match_tokens": len(spec_ids),
            "proposed": spec_data["spec_proposed"],
            "accepted": spec_data["spec_accepted"],
            "accept_rate": spec_data["spec_accept_rate"],
        }
    else:
        print("SKIP speculative: local Qwen3-0.6B GGUF not found")

    hub_proc = subprocess.run(
        [str(hub_exe), "resolve", "hf://Qwen/Qwen3-0.6B:config.json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert hub_proc.returncode == 0, f"hub resolve failed: {hub_proc.stdout} {hub_proc.stderr}"
    hub_data = json.loads(hub_proc.stdout.strip())
    assert hub_data["status"] == "ok" and "Qwen3-0.6B" in hub_data["url"]
    print("HUB:", hub_data)
    receipt["marrow_hub"] = hub_data

    py_env = dict(env)
    py_env["PYTHONPATH"] = str(ROOT / "python")
    py_proc = subprocess.run(
        [sys.executable, "-c", "import marrow; print(marrow.__version__, marrow.fit_estimate_bytes(28,1024,3072,8,128,151936,4096,2,2))"],
        cwd=str(ROOT),
        env=py_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert py_proc.returncode == 0, f"python marrow import failed: {py_proc.stderr}"
    print("PYTHON:", py_proc.stdout.strip())
    receipt["python_wrapper"] = py_proc.stdout.strip()

    receipt["status"] = "pass"
    out_path = ROOT / "results" / "c5_onnx_spec_hub_pc.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
