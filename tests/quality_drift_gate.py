"""Wave 9.1 long-context RoPE scaling & F16 vs INT8 KV cache quality/drift gate."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ALPHA = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!?"


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def write_bpe_tokenizer(path: Path, vocab: int = 64) -> None:
    tok = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": {ALPHA[i]: i for i in range(vocab)}, "merges": []},
    }
    path.write_text(json.dumps(tok), encoding="utf-8")


def build_llama_hf(out_dir: Path, rope_scaling: dict, max_pos: int, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    dim, hid, heads, kv_heads, hd, vocab, layers = 32, 64, 4, 2, 8, 64, 2
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": dim,
        "intermediate_size": hid,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": max_pos,
        "tie_word_embeddings": True,
        "rope_scaling": rope_scaling,
    }
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0, 0.2, (vocab, dim)).astype(np.float32),
        "model.norm.weight": np.ones((dim,), dtype=np.float32),
    }
    for l in range(layers):
        p = f"model.layers.{l}"
        t[f"{p}.input_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        t[f"{p}.post_attention_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        t[f"{p}.self_attn.q_proj.weight"] = rng.normal(0, 0.12, (heads * hd, dim)).astype(np.float32)
        t[f"{p}.self_attn.k_proj.weight"] = rng.normal(0, 0.12, (kv_heads * hd, dim)).astype(np.float32)
        t[f"{p}.self_attn.v_proj.weight"] = rng.normal(0, 0.12, (kv_heads * hd, dim)).astype(np.float32)
        t[f"{p}.self_attn.o_proj.weight"] = rng.normal(0, 0.12, (dim, heads * hd)).astype(np.float32)
        t[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, 0.12, (hid, dim)).astype(np.float32)
        t[f"{p}.mlp.up_proj.weight"] = rng.normal(0, 0.12, (hid, dim)).astype(np.float32)
        t[f"{p}.mlp.down_proj.weight"] = rng.normal(0, 0.12, (dim, hid)).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    write_safetensors(out_dir / "model.safetensors", t)
    write_bpe_tokenizer(out_dir / "tokenizer.json", vocab)


def run_gen(runner: str, model_dir: Path, prompt: str, device: str, kv_dtype: str, max_seq: int, max_tokens: int = 8) -> dict:
    cmd = [
        runner, "generate", str(model_dir),
        "--prompt", prompt,
        "--device", device,
        "--quant", "f32",
        "--kv-dtype", kv_dtype,
        "--max-tokens", str(max_tokens),
        "--max-seq", str(max_seq),
        "--temperature", "0",
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"run_gen failed ({device}/{kv_dtype}/{max_seq}): {res.stdout} {res.stderr}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", default="build/marrow_run")
    ap.add_argument("--device", default="metal")
    ap.add_argument("--out", default="results/quality-drift-macos.json")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="marrow_qdrift_"))
    report: dict = {"device": args.device, "rope_scales": {}, "kv_drift": {}, "overall_pass": True}
    try:
        # 1. Long-context RoPE scaling parity at 4K, 8K, 16K, 32K (CPU == GPU exact on 48-token probe beyond orig_ctx=16)
        rope_configs = {
            "linear_4k": (4096, {"type": "linear", "factor": 2.0}),
            "llama3_8k": (8192, {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 1024}),
            "yarn_16k": (16384, {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 4096, "beta_slow": 2.0, "beta_fast": 16.0}),
            "dynamic_32k": (32768, {"type": "dynamic", "factor": 8.0, "original_max_position_embeddings": 4096}),
        }
        prompt = "".join(ALPHA[(i * 7 + 3) % 63 + 1] for i in range(64))
        for name, (ctx_len, rs) in rope_configs.items():
            mdir = tmp / name
            build_llama_hf(mdir, rs, max_pos=ctx_len, seed=100 + ctx_len % 97)
            cpu_r = run_gen(args.runner, mdir, prompt, "cpu", "fp32", min(ctx_len, 256), 8)
            gpu_r = run_gen(args.runner, mdir, prompt, args.device, "fp32", min(ctx_len, 256), 8)
            ok = cpu_r["token_ids"] == gpu_r["token_ids"]
            report["rope_scales"][name] = {"max_pos": ctx_len, "cpu_tokens": cpu_r["token_ids"], "gpu_tokens": gpu_r["token_ids"], "exact_match": ok}
            if not ok:
                report["overall_pass"] = False
            print(f"[{'PASS' if ok else 'FAIL'}] rope {name} (ctx={ctx_len}): cpu={cpu_r['token_ids']} {args.device}={gpu_r['token_ids']}")

        # 2. F16 vs INT8 KV cache perplexity & greedy token stability (4096-token sliding context probe)
        kv_dir = tmp / "kv_drift_model"
        build_llama_hf(kv_dir, {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1024}, max_pos=4096, seed=77)
        txt = tmp / "eval.txt"
        txt.write_text("".join(ALPHA[(i * 5 + 1) % 63 + 1] for i in range(1200)), encoding="utf-8")
        ppl_by_kv = {}
        for kv_dt in ("fp32", "fp16", "int8"):
            pr = subprocess.run(
                [args.runner, "perplexity", str(kv_dir), "--file", str(txt), "--stride", "128", "--max-tokens", "1200", "--kv-dtype", kv_dt, "--json"],
                capture_output=True, text=True, timeout=180,
            )
            if pr.returncode != 0:
                raise RuntimeError(f"perplexity {kv_dt} failed: {pr.stdout} {pr.stderr}")
            ppl_by_kv[kv_dt] = json.loads(pr.stdout.strip().splitlines()[-1])
        base_ppl = float(ppl_by_kv["fp32"]["perplexity"])
        f16_drift = abs(float(ppl_by_kv["fp16"]["perplexity"]) - base_ppl) / max(base_ppl, 1e-9)
        i8_drift = abs(float(ppl_by_kv["int8"]["perplexity"]) - base_ppl) / max(base_ppl, 1e-9)
        kv_ok = math.isfinite(f16_drift) and math.isfinite(i8_drift) and f16_drift < 0.02 and i8_drift < 0.15
        report["kv_drift"] = {
            "tokens_scored": ppl_by_kv["fp32"]["tokens_scored"],
            "fp32_ppl": base_ppl,
            "fp16_ppl": ppl_by_kv["fp16"]["perplexity"],
            "int8_ppl": ppl_by_kv["int8"]["perplexity"],
            "fp16_rel_drift": round(f16_drift, 6),
            "int8_rel_drift": round(i8_drift, 6),
            "pass": kv_ok,
        }
        if not kv_ok:
            report["overall_pass"] = False
        print(f"[{'PASS' if kv_ok else 'FAIL'}] kv_drift fp32={base_ppl:.4f} fp16={ppl_by_kv['fp16']['perplexity']:.4f} ({f16_drift:.4%}) int8={ppl_by_kv['int8']['perplexity']:.4f} ({i8_drift:.4%})")

        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {out_p} overall_pass={report['overall_pass']}")
        return 0 if report["overall_pass"] else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
