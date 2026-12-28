"""Apple M5 Metal KV-cache FP16/INT8 shader verification gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    exe = ROOT / "build" / "marrow_run"
    model_dir = ROOT / "build" / "hf_cache" / "Qwen3-0.6B"
    if not exe.exists() or not model_dir.exists():
        print("SKIP: marrow_run or Qwen3-0.6B missing")
        return 0

    results: dict = {}
    for kv_dtype in ("f32", "fp16", "int8"):
        proc = subprocess.run(
            [
                str(exe),
                "generate",
                str(model_dir),
                "--prompt",
                "The capital of France is",
                "--max-tokens",
                "16",
                "--max-seq",
                "128",
                "--kv-dtype",
                kv_dtype,
                "--deterministic",
                "--json",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        results[kv_dtype] = {
            "kv_bytes": payload["kv_bytes"],
            "decode_tok_s": payload["decode_tok_s"],
            "token_digest": payload["token_digest"],
            "text": payload["text"],
        }
        print(kv_dtype, results[kv_dtype])

    f32_bytes = int(results["f32"]["kv_bytes"])
    fp16_bytes = int(results["fp16"]["kv_bytes"])
    int8_bytes = int(results["int8"]["kv_bytes"])
    assert fp16_bytes * 2 == f32_bytes, f"expected FP16=50% KV, got {fp16_bytes}/{f32_bytes}"
    assert int8_bytes < fp16_bytes, f"expected INT8<FP16 KV, got {int8_bytes}/{fp16_bytes}"
    assert results["fp16"]["token_digest"] == results["f32"]["token_digest"], "FP16 digest mismatch vs F32"
    assert "paris" in results["int8"]["text"].lower(), f"INT8 incoherent: {results['int8']['text']}"

    out_path = ROOT / "results" / "m5_metal_kv_macos.json"
    out_path.write_text(
        json.dumps(
            {
                "status": "pass",
                "chip": "Apple M5",
                "fp16_ratio": round(fp16_bytes / f32_bytes, 4),
                "int8_ratio": round(int8_bytes / f32_bytes, 4),
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
