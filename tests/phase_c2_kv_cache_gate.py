"""Wave C2 verification gate: FP16/INT8 GPU KV-cache, cublasLt disk cache, fit-params."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from phase_b1_llm_gate import find_gguf_path, find_qwen3_dir

REPO_ROOT = Path(__file__).resolve().parent.parent
MARROW_RUN = REPO_ROOT / "build" / "marrow_run.exe"
CUBIN = REPO_ROOT / "build" / "marrow_cuda_train_ops.cubin"
PROMPT = "The capital of France is"
REF_TOKENS = [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13]


def run_cli(arguments, extra_env):
    env = os.environ.copy()
    env["MARROW_CUDA_CUBIN"] = str(CUBIN)
    env.update(extra_env)
    proc = subprocess.run([str(MARROW_RUN), *arguments], capture_output=True, text=True, encoding="utf-8", env=env, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    gguf_path = find_gguf_path()
    hf_dir = find_qwen3_dir()
    assert MARROW_RUN.is_file(), f"missing {MARROW_RUN}"
    assert gguf_path is not None and gguf_path.is_file(), "Qwen3 GGUF not found"
    assert hf_dir is not None and hf_dir.is_dir(), "Qwen3 HF dir not found"

    with tempfile.TemporaryDirectory(prefix="marrow_c2_cache_") as tmp:
        cache_file = Path(tmp) / "cublaslt_v1.bin"
        env_c = {"MARROW_CUBLASLT_CACHE": str(cache_file)}

        r_f32 = run_cli(
            ["generate", str(gguf_path), "--tokenizer", str(hf_dir / "tokenizer.json"),
             "--prompt", PROMPT, "--max-tokens", "16", "--max-seq", "4096",
             "--temp", "0", "--kv-dtype", "f32", "--json"],
            env_c,
        )
        r_f16 = run_cli(
            ["generate", str(gguf_path), "--tokenizer", str(hf_dir / "tokenizer.json"),
             "--prompt", PROMPT, "--max-tokens", "16", "--max-seq", "4096",
             "--temp", "0", "--kv-dtype", "fp16", "--json"],
            env_c,
        )
        r_i8 = run_cli(
            ["generate", str(gguf_path), "--tokenizer", str(hf_dir / "tokenizer.json"),
             "--prompt", PROMPT, "--max-tokens", "16", "--max-seq", "4096",
             "--temp", "0", "--kv-dtype", "int8", "--json"],
            env_c,
        )
        r_hf_i8 = run_cli(
            ["generate", str(hf_dir), "--prompt", PROMPT, "--max-tokens", "16", "--max-seq", "128",
             "--temp", "0", "--kv-dtype", "int8", "--json"],
            env_c,
        )
        r_fit = run_cli(["fit", str(hf_dir), "--max-seq", "4096", "--json"], env_c)

    kv32 = r_f32["kv_bytes"]
    kv16 = r_f16["kv_bytes"]
    kv8 = r_i8["kv_bytes"]
    ratio16 = kv16 / kv32
    ratio8 = kv8 / kv32

    f32_match = sum(1 for a, b in zip(r_f32["token_ids"], REF_TOKENS) if a == b)
    f16_match = sum(1 for a, b in zip(r_f16["token_ids"], REF_TOKENS) if a == b)
    i8_match = sum(1 for a, b in zip(r_i8["token_ids"], REF_TOKENS) if a == b)
    hf_i8_match = sum(1 for a, b in zip(r_hf_i8["token_ids"], REF_TOKENS) if a == b)
    fit_err = abs(r_fit["kv_bytes"] - kv16) / max(1, kv16)

    print(f"F32:    kv={kv32/1048576:.1f} MB tps={r_f32['decode_tok_s']:.1f} match={f32_match}/16 disk_hits={r_f32['disk_cache_hits']} text={r_f32['text']!r}")
    print(f"FP16:   kv={kv16/1048576:.1f} MB ({ratio16*100:.1f}%) tps={r_f16['decode_tok_s']:.1f} match={f16_match}/16 disk_hits={r_f16['disk_cache_hits']} text={r_f16['text']!r}")
    print(f"INT8:   kv={kv8/1048576:.1f} MB ({ratio8*100:.1f}%) tps={r_i8['decode_tok_s']:.1f} match={i8_match}/16 disk_hits={r_i8['disk_cache_hits']} text={r_i8['text']!r}")
    print(f"HF_I8:  kv={r_hf_i8['kv_bytes']/1048576:.2f} MB tps={r_hf_i8['decode_tok_s']:.1f} match={hf_i8_match}/16 disk_hits={r_hf_i8['disk_cache_hits']} text={r_hf_i8['text']!r}")
    print(f"FIT:    mode={r_fit['weight_mode']} kv={r_fit['kv_dtype']} max_seq={r_fit['max_seq']} est_kv={r_fit['kv_bytes']/1048576:.1f} MB err={fit_err*100:.2f}% fits={r_fit['fits']}")

    assert 0.49 <= ratio16 <= 0.51, f"FP16 KV ratio unexpected: {ratio16}"
    assert ratio8 <= 0.30, f"INT8 KV ratio unexpected: {ratio8}"
    assert f16_match == 16, f"FP16 parity failed: {f16_match}/16"
    assert "Paris" in r_i8["text"] and i8_match >= 1, f"INT8 GGUF KV incoherent: {r_i8['text']!r}"
    assert "Paris" in r_hf_i8["text"] and hf_i8_match >= 1, f"INT8 HF KV incoherent: {r_hf_i8['text']!r}"
    assert r_f16["disk_cache_hits"] > 0 or r_i8["disk_cache_hits"] > 0, "cublasLt disk cache not hit on repeat run"
    assert fit_err <= 0.10, f"fit_plan KV estimate error > 10%: {fit_err}"

    receipt = {
        "f32": r_f32,
        "fp16": r_f16,
        "int8": r_i8,
        "fit": r_fit,
        "kv_ratio_fp16": ratio16,
        "kv_ratio_int8": ratio8,
        "f16_match": f16_match,
        "i8_match": i8_match,
        "fit_kv_err": fit_err,
    }
    out_path = REPO_ROOT / "results" / "c2_kv_cache_pc.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"WAVE C2 GATE PASS -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
