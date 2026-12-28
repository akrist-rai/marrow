"""Apples-to-apples rival KV-cache decode benchmark (MLX FP16/INT4 on macOS, PyTorch eager + CUDAGraph on CUDA)."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORKLOADS = [
    ("llama_4l_d512", 4, 512, 1376, 8, 2, 4096, 64, 128),
    ("llama_8l_d768", 8, 768, 2048, 12, 4, 8192, 64, 128),
    ("llama_12l_d1024", 12, 1024, 2816, 16, 4, 8192, 32, 128),
]


def bench_torch(depth: int, dim: int, hidden: int, heads: int, kv_heads: int, vocab: int, plen: int, glen: int, device_str: str, use_cuda_graph: bool) -> dict:
    import torch
    import torch.nn.functional as F

    device = torch.device(device_str)
    dtype = torch.float16
    head_dim = dim // heads
    kv_dim = kv_heads * head_dim
    group = heads // kv_heads
    max_seq = plen + glen
    eps = 1e-5

    torch.manual_seed(0)
    scale_init = 0.02
    tok_emb = (torch.randn(vocab, dim) * scale_init).to(device=device, dtype=dtype)
    layers = []
    for _ in range(depth):
        layers.append({
            "n1": torch.ones(dim, device=device, dtype=dtype),
            "wq": (torch.randn(dim, dim) * scale_init).to(device=device, dtype=dtype),
            "wk": (torch.randn(kv_dim, dim) * scale_init).to(device=device, dtype=dtype),
            "wv": (torch.randn(kv_dim, dim) * scale_init).to(device=device, dtype=dtype),
            "wo": (torch.randn(dim, dim) * scale_init).to(device=device, dtype=dtype),
            "n2": torch.ones(dim, device=device, dtype=dtype),
            "wg": (torch.randn(hidden, dim) * scale_init).to(device=device, dtype=dtype),
            "wu": (torch.randn(hidden, dim) * scale_init).to(device=device, dtype=dtype),
            "wd": (torch.randn(dim, hidden) * scale_init).to(device=device, dtype=dtype),
        })
    n_fin = torch.ones(dim, device=device, dtype=dtype)
    lm_head = (torch.randn(vocab, dim) * scale_init).to(device=device, dtype=dtype)

    d_idx = torch.arange(0, head_dim // 2, device=device, dtype=torch.float32)
    freqs = 10000.0 ** (-2.0 * d_idx / float(head_dim))
    pos_all = torch.arange(0, max_seq, device=device, dtype=torch.float32)
    angles = torch.outer(pos_all, freqs)
    cos_tab = torch.cos(angles).to(dtype)
    sin_tab = torch.sin(angles).to(dtype)

    k_caches = [torch.zeros(1, kv_heads, max_seq, head_dim, device=device, dtype=dtype) for _ in range(depth)]
    v_caches = [torch.zeros(1, kv_heads, max_seq, head_dim, device=device, dtype=dtype) for _ in range(depth)]

    def rmsnorm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(dtype) * w

    def apply_rope(x, cos_s, sin_s):
        half = head_dim // 2
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * cos_s - x1 * sin_s, x0 * sin_s + x1 * cos_s], dim=-1)

    @torch.inference_mode()
    def step_eager(tok_tensor, pos_offset: int):
        seq_q = tok_tensor.shape[1]
        x = F.embedding(tok_tensor, tok_emb)
        cos_s = cos_tab[pos_offset : pos_offset + seq_q].unsqueeze(0).unsqueeze(0)
        sin_s = sin_tab[pos_offset : pos_offset + seq_q].unsqueeze(0).unsqueeze(0)
        kv_len = pos_offset + seq_q
        for li, lw in enumerate(layers):
            h = rmsnorm(x, lw["n1"])
            query = apply_rope(F.linear(h, lw["wq"]).view(1, seq_q, heads, head_dim).transpose(1, 2), cos_s, sin_s)
            key = apply_rope(F.linear(h, lw["wk"]).view(1, seq_q, kv_heads, head_dim).transpose(1, 2), cos_s, sin_s)
            value = F.linear(h, lw["wv"]).view(1, seq_q, kv_heads, head_dim).transpose(1, 2)
            k_caches[li][:, :, pos_offset:kv_len, :] = key
            v_caches[li][:, :, pos_offset:kv_len, :] = value
            kf = k_caches[li][:, :, :kv_len, :].repeat_interleave(group, dim=1)
            vf = v_caches[li][:, :, :kv_len, :].repeat_interleave(group, dim=1)
            attn = F.scaled_dot_product_attention(query, kf, vf, is_causal=(seq_q > 1 and pos_offset == 0))
            attn = attn.transpose(1, 2).contiguous().view(1, seq_q, dim)
            x = x + F.linear(attn, lw["wo"])
            hn = rmsnorm(x, lw["n2"])
            ffn = F.silu(F.linear(hn, lw["wg"])) * F.linear(hn, lw["wu"])
            x = x + F.linear(ffn, lw["wd"])
        last = rmsnorm(x[:, -1:, :], n_fin)
        return torch.argmax(F.linear(last, lm_head).squeeze(0).squeeze(0))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    prompt_t = torch.tensor([[(i * 7 + 3) % vocab for i in range(plen)]], dtype=torch.long, device=device)

    if use_cuda_graph:
        assert device.type == "cuda"
        # Static-mask CUDA Graph decode step (standard PyTorch static-cache CUDAGraph pattern).
        static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
        static_pos = torch.zeros((1,), dtype=torch.long, device=device)
        pos_grid = torch.arange(max_seq, device=device)
        static_out = torch.zeros((), dtype=torch.long, device=device)

        @torch.inference_mode()
        def decode_one_static():
            x = F.embedding(static_tok, tok_emb)
            cos_s = cos_tab.index_select(0, static_pos).view(1, 1, 1, head_dim // 2)
            sin_s = sin_tab.index_select(0, static_pos).view(1, 1, 1, head_dim // 2)
            attn_mask = (pos_grid <= static_pos).view(1, 1, 1, max_seq)
            for li, lw in enumerate(layers):
                h = rmsnorm(x, lw["n1"])
                query = apply_rope(F.linear(h, lw["wq"]).view(1, 1, heads, head_dim).transpose(1, 2), cos_s, sin_s)
                key = apply_rope(F.linear(h, lw["wk"]).view(1, 1, kv_heads, head_dim).transpose(1, 2), cos_s, sin_s)
                value = F.linear(h, lw["wv"]).view(1, 1, kv_heads, head_dim).transpose(1, 2)
                k_caches[li].index_copy_(2, static_pos, key)
                v_caches[li].index_copy_(2, static_pos, value)
                kf = k_caches[li].repeat_interleave(group, dim=1)
                vf = v_caches[li].repeat_interleave(group, dim=1)
                attn = F.scaled_dot_product_attention(query, kf, vf, attn_mask=attn_mask)
                attn = attn.transpose(1, 2).contiguous().view(1, 1, dim)
                x = x + F.linear(attn, lw["wo"])
                hn = rmsnorm(x, lw["n2"])
                ffn = F.silu(F.linear(hn, lw["wg"])) * F.linear(hn, lw["wu"])
                x = x + F.linear(ffn, lw["wd"])
            last = rmsnorm(x, n_fin)
            static_out.copy_(torch.argmax(F.linear(last, lm_head).view(-1)))

        # Warmup on side stream before CUDA Graph capture
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(3):
                static_pos.fill_(plen)
                decode_one_static()
        torch.cuda.current_stream().wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            decode_one_static()

        for _ in range(3):
            nxt = int(step_eager(prompt_t, 0).item())
            for s_idx in range(1, glen):
                static_tok.fill_(nxt)
                static_pos.fill_(plen + s_idx - 1)
                graph.replay()
                nxt = int(static_out.item())
        sync()
        prefill_times, decode_times = [], []
        for _ in range(10):
            sync()
            t0 = time.perf_counter()
            nxt = int(step_eager(prompt_t, 0).item())
            sync()
            t1 = time.perf_counter()
            for s_idx in range(1, glen):
                static_tok.fill_(nxt)
                static_pos.fill_(plen + s_idx - 1)
                graph.replay()
                nxt = int(static_out.item())
            sync()
            t2 = time.perf_counter()
            prefill_times.append((t1 - t0) * 1000.0)
            decode_times.append((t2 - t1) * 1000.0)
    else:
        one_t = torch.zeros((1, 1), dtype=torch.long, device=device)
        for _ in range(3):
            nxt = int(step_eager(prompt_t, 0).item())
            for s_idx in range(1, glen):
                one_t[0, 0] = nxt
                nxt = int(step_eager(one_t, plen + s_idx - 1).item())
        sync()
        prefill_times, decode_times = [], []
        for _ in range(10):
            sync()
            t0 = time.perf_counter()
            nxt = int(step_eager(prompt_t, 0).item())
            sync()
            t1 = time.perf_counter()
            for s_idx in range(1, glen):
                one_t[0, 0] = nxt
                nxt = int(step_eager(one_t, plen + s_idx - 1).item())
            sync()
            t2 = time.perf_counter()
            prefill_times.append((t1 - t0) * 1000.0)
            decode_times.append((t2 - t1) * 1000.0)

    pre_ms = statistics.median(prefill_times)
    dec_ms = statistics.median(decode_times)
    return {
        "prefill_ms": round(pre_ms, 4),
        "decode_ms": round(dec_ms, 4),
        "decode_tok_s": round((glen - 1) * 1000.0 / dec_ms, 2),
    }


def bench_mlx(depth: int, dim: int, hidden: int, heads: int, kv_heads: int, vocab: int, plen: int, glen: int, bits: int | None) -> dict:
    import mlx.core as mx
    import mlx.nn as nn

    dtype = mx.float16
    head_dim = dim // heads
    kv_dim = kv_heads * head_dim
    max_seq = plen + glen
    scale_sdpa = 1.0 / math.sqrt(head_dim)
    eps = 1e-5
    mx.random.seed(0)

    gs = 64 if (dim % 64 == 0 and hidden % 64 == 0) else 32

    def make_linear(in_dim: int, out_dim: int):
        w = (mx.random.normal((out_dim, in_dim)) * 0.02).astype(dtype)
        if bits is not None:
            qw, sc, bi = mx.quantize(w, group_size=gs, bits=bits)
            return ("q", qw, sc, bi)
        return ("d", w.T)

    def apply_linear(x, lin):
        if lin[0] == "q":
            return mx.quantized_matmul(x, lin[1], lin[2], lin[3], transpose=True, group_size=gs, bits=bits)
        return x @ lin[1]

    tok_emb = (mx.random.normal((vocab, dim)) * 0.02).astype(dtype)
    layers = []
    for _ in range(depth):
        layers.append({
            "n1": mx.ones((dim,), dtype=dtype),
            "wq": make_linear(dim, dim),
            "wk": make_linear(dim, kv_dim),
            "wv": make_linear(dim, kv_dim),
            "wo": make_linear(dim, dim),
            "n2": mx.ones((dim,), dtype=dtype),
            "wg": make_linear(dim, hidden),
            "wu": make_linear(dim, hidden),
            "wd": make_linear(hidden, dim),
        })
    n_fin = mx.ones((dim,), dtype=dtype)
    lm_head = make_linear(dim, vocab)
    mx.eval(tok_emb, n_fin, lm_head, layers)

    k_caches = [mx.zeros((1, kv_heads, max_seq, head_dim), dtype=dtype) for _ in range(depth)]
    v_caches = [mx.zeros((1, kv_heads, max_seq, head_dim), dtype=dtype) for _ in range(depth)]
    mx.eval(k_caches, v_caches)

    def step(tok_arr, pos_offset: int):
        seq_q = tok_arr.shape[1]
        x = tok_emb[tok_arr]
        kv_len = pos_offset + seq_q
        mask = "causal" if (seq_q > 1 and pos_offset == 0) else None
        for li, lw in enumerate(layers):
            h = mx.fast.rms_norm(x, lw["n1"], eps)
            query = apply_linear(h, lw["wq"]).reshape(1, seq_q, heads, head_dim).transpose(0, 2, 1, 3)
            key = apply_linear(h, lw["wk"]).reshape(1, seq_q, kv_heads, head_dim).transpose(0, 2, 1, 3)
            value = apply_linear(h, lw["wv"]).reshape(1, seq_q, kv_heads, head_dim).transpose(0, 2, 1, 3)
            query = mx.fast.rope(query, head_dim, traditional=False, base=10000.0, scale=1.0, offset=pos_offset)
            key = mx.fast.rope(key, head_dim, traditional=False, base=10000.0, scale=1.0, offset=pos_offset)
            k_caches[li][:, :, pos_offset:kv_len, :] = key
            v_caches[li][:, :, pos_offset:kv_len, :] = value
            attn = mx.fast.scaled_dot_product_attention(
                query, k_caches[li][:, :, :kv_len, :], v_caches[li][:, :, :kv_len, :], scale=scale_sdpa, mask=mask
            )
            attn = attn.transpose(0, 2, 1, 3).reshape(1, seq_q, dim)
            x = x + apply_linear(attn, lw["wo"])
            hn = mx.fast.rms_norm(x, lw["n2"], eps)
            ffn = nn.silu(apply_linear(hn, lw["wg"])) * apply_linear(hn, lw["wu"])
            x = x + apply_linear(ffn, lw["wd"])
        last = mx.fast.rms_norm(x[:, -1:, :], n_fin, eps)
        logits = apply_linear(last, lm_head)
        return mx.argmax(logits[0, 0])

    prompt_arr = mx.array([[(i * 7 + 3) % vocab for i in range(plen)]], dtype=mx.int32)
    for _ in range(3):
        nxt = step(prompt_arr, 0)
        mx.eval(nxt)
        for s_idx in range(1, glen):
            nxt = step(nxt.reshape(1, 1), plen + s_idx - 1)
            mx.eval(nxt)
    mx.synchronize()

    prefill_times, decode_times = [], []
    for _ in range(10):
        mx.synchronize()
        t0 = time.perf_counter()
        nxt = step(prompt_arr, 0)
        mx.eval(nxt)
        mx.synchronize()
        t1 = time.perf_counter()
        for s_idx in range(1, glen):
            nxt = step(nxt.reshape(1, 1), plen + s_idx - 1)
            mx.eval(nxt)
        mx.synchronize()
        t2 = time.perf_counter()
        prefill_times.append((t1 - t0) * 1000.0)
        decode_times.append((t2 - t1) * 1000.0)

    pre_ms = statistics.median(prefill_times)
    dec_ms = statistics.median(decode_times)
    return {
        "prefill_ms": round(pre_ms, 4),
        "decode_ms": round(dec_ms, 4),
        "decode_tok_s": round((glen - 1) * 1000.0 / dec_ms, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    receipt: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "workloads": {},
    }

    if sys.platform == "darwin":
        for name, depth, dim, hidden, heads, kv_heads, vocab, plen, glen in WORKLOADS:
            row = {}
            row["pytorch_mps_fp16"] = bench_torch(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, "mps", False)
            row["mlx_fp16"] = bench_mlx(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, None)
            row["mlx_int8_g64"] = bench_mlx(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, 8)
            row["mlx_int4_g64"] = bench_mlx(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, 4)
            receipt["workloads"][name] = row
            print(
                f"[{name}] mps_fp16={row['pytorch_mps_fp16']['decode_tok_s']} | "
                f"mlx_fp16={row['mlx_fp16']['decode_tok_s']} (pre={row['mlx_fp16']['prefill_ms']}ms) | "
                f"mlx_i8={row['mlx_int8_g64']['decode_tok_s']} | "
                f"mlx_i4={row['mlx_int4_g64']['decode_tok_s']} (pre={row['mlx_int4_g64']['prefill_ms']}ms)"
            )
    else:
        for name, depth, dim, hidden, heads, kv_heads, vocab, plen, glen in WORKLOADS:
            row = {}
            row["pytorch_cuda_fp16_eager"] = bench_torch(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, "cuda", False)
            row["pytorch_cuda_fp16_cudagraph"] = bench_torch(depth, dim, hidden, heads, kv_heads, vocab, plen, glen, "cuda", True)
            receipt["workloads"][name] = row
            print(
                f"[{name}] cuda_eager_fp16={row['pytorch_cuda_fp16_eager']['decode_tok_s']} | "
                f"cuda_graph_fp16={row['pytorch_cuda_fp16_cudagraph']['decode_tok_s']} "
                f"(pre={row['pytorch_cuda_fp16_cudagraph']['prefill_ms']}ms)"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
