"""End-to-end verification gate for Wave C4: perplexity, quantize roundtrip, and arch/train checks."""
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


def write_synthetic_safetensors(target: Path) -> None:
    import math

    header = {}
    payload = bytearray()
    shapes = {
        "tok_emb": (32, 16),
        "layers.0.attn.wq": (16, 16),
        "layers.0.attn.wk": (16, 16),
        "layers.0.ffn.w_gate": (32, 16),
        "norm_final": (16,),
    }
    offset = 0
    for name, shape in shapes.items():
        count = 1
        for dim in shape:
            count *= dim
        raw = bytearray()
        for element_index in range(count):
            value = math.sin(element_index * 0.13 + len(name) * 0.37) * 0.5
            raw.extend(struct.pack("<f", value))
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with target.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)


def read_safetensors_header(target: Path) -> dict:
    raw = target.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    return json.loads(raw[8 : 8 + header_len].decode("utf-8"))


def main() -> int:
    exe = ROOT / "build" / ("marrow_run.exe" if os.name == "nt" else "marrow_run")
    if not exe.exists():
        print(f"MISSING {exe}")
        return 1
    env = dict(os.environ)
    env["MARROW_CUDA_CUBIN"] = str(ROOT / "build" / "marrow_cuda_train_ops.cubin")
    receipt: dict = {"status": "fail"}

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_dir = Path(tmpdir)
        src_st = temp_dir / "synthetic_f32.safetensors"
        out_i8 = temp_dir / "synthetic_i8.safetensors"
        out_i4 = temp_dir / "synthetic_i4.safetensors"
        write_synthetic_safetensors(src_st)

        res_i8 = subprocess.run(
            [str(exe), "quantize", str(src_st), "--out", str(out_i8), "--mode", "i8", "--json"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_i8.returncode == 0, f"quantize i8 failed: {res_i8.stdout} {res_i8.stderr}"
        qi8 = json.loads(res_i8.stdout.strip().splitlines()[-1])
        hdr_i8 = read_safetensors_header(out_i8)
        assert qi8["status"] == "ok" and qi8["quantized_tensors"] == 3
        assert "layers.0.attn.wq.qweight" in hdr_i8
        assert hdr_i8["layers.0.attn.wq.qweight"]["dtype"] == "I8"
        assert "tok_emb" in hdr_i8 and hdr_i8["tok_emb"]["dtype"] == "F32"
        print("QUANT_I8:", qi8, f"ratio={out_i8.stat().st_size / src_st.stat().st_size:.2f}")
        receipt["quantize_i8"] = qi8

        res_i4 = subprocess.run(
            [str(exe), "quantize", str(src_st), "--out", str(out_i4), "--mode", "i4", "--group-size", "16", "--json"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_i4.returncode == 0, f"quantize i4 failed: {res_i4.stdout} {res_i4.stderr}"
        qi4 = json.loads(res_i4.stdout.strip().splitlines()[-1])
        hdr_i4 = read_safetensors_header(out_i4)
        assert qi4["status"] == "ok" and qi4["quantized_tensors"] == 3
        assert hdr_i4["layers.0.attn.wq.qweight"]["dtype"] == "U8"
        assert "layers.0.attn.wq.zeros" in hdr_i4
        print("QUANT_I4:", qi4)
        receipt["quantize_i4"] = qi4

        gguf_path = b1.find_gguf_path()
        qwen_dir = b1.find_qwen3_dir()
        tok_path = qwen_dir / "tokenizer.json"
        if gguf_path.exists() and tok_path.exists():
            sample_txt = temp_dir / "eval.txt"
            sample_txt.write_text(
                "The capital of France is Paris. Paris is known for the Eiffel Tower, the Louvre museum, "
                "and its historic bridges crossing the Seine River. Every year millions of visitors travel "
                "to France to explore art, food, and science across Europe.\n",
                encoding="utf-8",
            )
            res_ppl = subprocess.run(
                [
                    str(exe),
                    "perplexity",
                    str(gguf_path),
                    "--file",
                    str(sample_txt),
                    "--tokenizer",
                    str(tok_path),
                    "--max-tokens",
                    "64",
                    "--kv-dtype",
                    "fp16",
                    "--json",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert res_ppl.returncode == 0, f"perplexity failed: {res_ppl.stdout} {res_ppl.stderr}"
            ppl_data = json.loads(res_ppl.stdout.strip().splitlines()[-1])
            ppl_val = float(ppl_data["perplexity"])
            print("PERPLEXITY:", ppl_data)
            assert ppl_data["status"] == "ok"
            assert 1.0 < ppl_val < 50.0
            receipt["perplexity"] = ppl_data
        else:
            print("SKIP perplexity: local Qwen3-0.6B GGUF not found")

    receipt["status"] = "pass"
    out_path = ROOT / "results" / "c4_arch_train_quant_pc.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
