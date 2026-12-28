"""Verification gate for the 3 hybrid backlog items:
1. Synthetic qwen35 + real MTP draft-head + DeltaNet snapshot/rollback exact greedy parity.
2. Synthetic qwen35moe hybrid CPU+GPU MoE routing determinism and shape contract.
3. Batched m=2..8 dp4a GEMM prefill parity against sequential m=1 decode feeding.
4. Real Qwen3.5-9B-Q4_K_M.gguf A/B benchmark and exact 16/16 parity on RTX 3060.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
from typing import Any

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MARROW_RUN_EXE = REPO_ROOT / "build" / "marrow_run.exe"
DEFAULT_QWEN35_GGUF = (
    pathlib.Path.home()
    / ".cache"
    / "models"
    / "qwen3.5-9b-gguf"
    / "Qwen3.5-9B-Q4_K_M.gguf"
)
DEFAULT_QWEN35_MOE_GGUF = (
    pathlib.Path.home()
    / ".cache"
    / "models"
    / "swage"
    / "unsloth--Qwen3.5-35B-A3B-GGUF"
    / "Qwen3.5-35B-A3B-Q4_K_M.gguf"
)

EXPECTED_QWEN35_TOKENS = [
    11751, 13, 198, 760, 6511, 314, 9338, 369,
    11751, 13, 198, 760, 6511, 314, 9338, 369,
]
BASELINE_1DEB78D = {
    "prefill_ms": 161.182,
    "decode_ms": 300.270,
    "decode_tps": 49.96,
    "tg128_tps": 48.28,
    "pp512_ms": 424.856,
    "pp512_tps": 1205.11,
}

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_Q4_K = 12


def pack_gguf_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def pack_kv_u32(key: str, value: int) -> bytes:
    return pack_gguf_string(key) + struct.pack("<II", GGUF_TYPE_UINT32, value)


def pack_kv_f32(key: str, value: float) -> bytes:
    return pack_gguf_string(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, value)


def pack_kv_str(key: str, value: str) -> bytes:
    return pack_gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + pack_gguf_string(value)


def pack_kv_str_array(key: str, items: list[str]) -> bytes:
    payload = [pack_gguf_string(key), struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(items))]
    for item in items:
        payload.append(pack_gguf_string(item))
    return b"".join(payload)


def float32_to_float16_bits(value: float) -> int:
    packed = struct.pack("<e", value)
    return struct.unpack("<H", packed)[0]


def make_f32_tensor(rows: int, cols: int, seed: int, scale: float = 0.05) -> bytes:
    values = []
    for row_index in range(rows):
        for col_index in range(cols):
            angle = 0.017 * (row_index * 19 + col_index * 7 + seed * 13)
            values.append(math.sin(angle) * scale)
    return struct.pack(f"<{len(values)}f", *values)


def make_f32_const_tensor(count: int, value: float) -> bytes:
    return struct.pack(f"<{count}f", *([value] * count))


def make_q4_k_tensor(rows: int, cols: int, seed: int, scale: float = 0.008) -> bytes:
    assert cols % 256 == 0, f"Q4_K requires cols % 256 == 0, got {cols}"
    blocks_per_row = cols // 256
    chunks = []
    d_bits = float32_to_float16_bits(scale)
    dmin_bits = float32_to_float16_bits(scale * 7.5)
    for row_index in range(rows):
        for block_index in range(blocks_per_row):
            header = struct.pack("<HH", d_bits, dmin_bits)
            scales_fixed = bytearray(12)
            for group_index in range(4):
                scales_fixed[group_index] = ((seed * 3 + row_index * 11 + block_index * 7 + group_index * 5) % 29) + 2
                scales_fixed[group_index + 4] = ((seed * 5 + row_index * 13 + block_index * 3 + group_index * 7) % 29) + 2
                low_scale = ((seed * 7 + row_index * 17 + group_index * 9) % 15) + 1
                low_min = ((seed * 11 + row_index * 19 + group_index * 13) % 15) + 1
                scales_fixed[group_index + 8] = low_scale | (low_min << 4)
            quants = bytes(
                ((seed * 23 + row_index * 37 + block_index * 19 + offset_index * 41 + (offset_index ^ row_index) * 13) & 0xFF)
                for offset_index in range(128)
            )
            chunks.append(header + bytes(scales_fixed) + quants)
    return b"".join(chunks)


def write_gguf(path: pathlib.Path, kv_entries: list[bytes], tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    alignment = 32
    tensor_infos = []
    data_chunks = []
    offset = 0
    for name, gguf_dims, elem_type, raw_bytes in tensors:
        pad = (alignment - (offset % alignment)) % alignment
        if pad:
            data_chunks.append(b"\x00" * pad)
            offset += pad
        info = [pack_gguf_string(name), struct.pack("<I", len(gguf_dims))]
        for dim in gguf_dims:
            info.append(struct.pack("<Q", dim))
        info.append(struct.pack("<IQ", elem_type, offset))
        tensor_infos.append(b"".join(info))
        data_chunks.append(raw_bytes)
        offset += len(raw_bytes)

    header = bytearray()
    header.extend(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kv_entries)))
    for kv in kv_entries:
        header.extend(kv)
    for info in tensor_infos:
        header.extend(info)

    pad_hdr = (alignment - (len(header) % alignment)) % alignment
    if pad_hdr:
        header.extend(b"\x00" * pad_hdr)

    with path.open("wb") as handle:
        handle.write(header)
        for chunk in data_chunks:
            handle.write(chunk)


def build_synthetic_qwen35_gguf(
    out_path: pathlib.Path,
    arch: str,
    include_mtp: bool,
    include_moe: bool,
) -> None:
    dim = 256
    hidden = 256
    depth = 2
    vocab = 64
    heads = 2
    kv_heads = 1
    head_dim = 256
    rotary_dim = 64
    lin_k_heads = 1
    lin_v_heads = 2
    lin_kd = 128
    lin_vd = 128
    conv_k = 4
    num_experts = 4
    top_k = 2
    moe_inter = 256
    shared_inter = 256

    qkv_dim = (2 * lin_k_heads * lin_kd) + (lin_v_heads * lin_vd)
    val_dim = lin_v_heads * lin_vd
    q_proj_dim = heads * head_dim * 2
    kv_proj_dim = kv_heads * head_dim

    kv_entries = [
        pack_kv_str("general.architecture", arch),
        pack_kv_u32(f"{arch}.embedding_length", dim),
        pack_kv_u32(f"{arch}.feed_forward_length", hidden),
        pack_kv_u32(f"{arch}.block_count", depth),
        pack_kv_u32(f"{arch}.context_length", 128),
        pack_kv_u32(f"{arch}.attention.head_count", heads),
        pack_kv_u32(f"{arch}.attention.head_count_kv", kv_heads),
        pack_kv_u32(f"{arch}.attention.key_length", head_dim),
        pack_kv_u32(f"{arch}.attention.value_length", head_dim),
        pack_kv_u32(f"{arch}.full_attention_interval", 2),
        pack_kv_u32(f"{arch}.rope.dimension_count", rotary_dim),
        pack_kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6),
        pack_kv_f32(f"{arch}.rope.freq_base", 10000.0),
        pack_kv_u32(f"{arch}.ssm.group_count", lin_k_heads),
        pack_kv_u32(f"{arch}.ssm.time_step_rank", lin_v_heads),
        pack_kv_u32(f"{arch}.ssm.state_size", lin_kd),
        pack_kv_u32(f"{arch}.ssm.inner_size", val_dim),
        pack_kv_u32(f"{arch}.ssm.conv_kernel", conv_k),
        pack_kv_str_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(vocab)]),
    ]
    if include_moe:
        kv_entries.extend([
            pack_kv_u32(f"{arch}.expert_count", num_experts),
            pack_kv_u32(f"{arch}.expert_used_count", top_k),
            pack_kv_u32(f"{arch}.expert_feed_forward_length", moe_inter),
            pack_kv_u32(f"{arch}.expert_shared_feed_forward_length", shared_inter),
        ])

    # Note: GGUF dims are reversed relative to row-major (cols first, rows last).
    tensors: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [dim, vocab], GGML_TYPE_F32, make_f32_tensor(vocab, dim, 1, 0.25)),
        ("output_norm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)),
        ("output.weight", [dim, vocab], GGML_TYPE_F32, make_f32_tensor(vocab, dim, 2, 0.25)),
    ]

    for layer_idx in range(depth):
        prefix = f"blk.{layer_idx}"
        tensors.append((f"{prefix}.attn_norm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)))
        tensors.append((f"{prefix}.post_attention_norm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)))
        if layer_idx == 0:
            # Linear Gated DeltaNet layer
            tensors.extend([
                (f"{prefix}.attn_qkv.weight", [dim, qkv_dim], GGML_TYPE_Q4_K, make_q4_k_tensor(qkv_dim, dim, 10 + layer_idx)),
                (f"{prefix}.attn_gate.weight", [dim, val_dim], GGML_TYPE_Q4_K, make_q4_k_tensor(val_dim, dim, 20 + layer_idx)),
                (f"{prefix}.ssm_alpha.weight", [dim, lin_v_heads], GGML_TYPE_F32, make_f32_tensor(lin_v_heads, dim, 30 + layer_idx)),
                (f"{prefix}.ssm_beta.weight", [dim, lin_v_heads], GGML_TYPE_F32, make_f32_tensor(lin_v_heads, dim, 40 + layer_idx)),
                (f"{prefix}.ssm_conv1d.weight", [conv_k, qkv_dim], GGML_TYPE_F32, make_f32_tensor(qkv_dim, conv_k, 50 + layer_idx)),
                (f"{prefix}.ssm_a", [lin_v_heads], GGML_TYPE_F32, make_f32_const_tensor(lin_v_heads, -0.5)),
                (f"{prefix}.ssm_dt.bias", [lin_v_heads], GGML_TYPE_F32, make_f32_const_tensor(lin_v_heads, 0.1)),
                (f"{prefix}.ssm_norm.weight", [lin_vd], GGML_TYPE_F32, make_f32_const_tensor(lin_vd, 1.0)),
                (f"{prefix}.ssm_out.weight", [val_dim, dim], GGML_TYPE_Q4_K, make_q4_k_tensor(dim, val_dim, 60 + layer_idx)),
            ])
        else:
            # Full gated attention layer
            tensors.extend([
                (f"{prefix}.attn_q.weight", [dim, q_proj_dim], GGML_TYPE_Q4_K, make_q4_k_tensor(q_proj_dim, dim, 70 + layer_idx)),
                (f"{prefix}.attn_k.weight", [dim, kv_proj_dim], GGML_TYPE_Q4_K, make_q4_k_tensor(kv_proj_dim, dim, 80 + layer_idx)),
                (f"{prefix}.attn_v.weight", [dim, kv_proj_dim], GGML_TYPE_Q4_K, make_q4_k_tensor(kv_proj_dim, dim, 90 + layer_idx)),
                (f"{prefix}.attn_output.weight", [heads * head_dim, dim], GGML_TYPE_Q4_K, make_q4_k_tensor(dim, heads * head_dim, 100 + layer_idx)),
                (f"{prefix}.attn_q_norm.weight", [head_dim], GGML_TYPE_F32, make_f32_const_tensor(head_dim, 1.0)),
                (f"{prefix}.attn_k_norm.weight", [head_dim], GGML_TYPE_F32, make_f32_const_tensor(head_dim, 1.0)),
            ])

        if include_moe:
            exp_gate_bytes = b"".join(make_q4_k_tensor(moe_inter, dim, 200 + layer_idx * 10 + expert_index, 0.004) for expert_index in range(num_experts))
            exp_up_bytes = b"".join(make_q4_k_tensor(moe_inter, dim, 300 + layer_idx * 10 + expert_index, 0.004) for expert_index in range(num_experts))
            exp_down_bytes = b"".join(make_q4_k_tensor(dim, moe_inter, 400 + layer_idx * 10 + expert_index, 0.004) for expert_index in range(num_experts))
            tensors.extend([
                (f"{prefix}.ffn_gate_inp.weight", [dim, num_experts], GGML_TYPE_F32, make_f32_tensor(num_experts, dim, 110 + layer_idx, 0.02)),
                (f"{prefix}.ffn_gate_exps.weight", [dim, moe_inter, num_experts], GGML_TYPE_Q4_K, exp_gate_bytes),
                (f"{prefix}.ffn_up_exps.weight", [dim, moe_inter, num_experts], GGML_TYPE_Q4_K, exp_up_bytes),
                (f"{prefix}.ffn_down_exps.weight", [moe_inter, dim, num_experts], GGML_TYPE_Q4_K, exp_down_bytes),
                (f"{prefix}.ffn_gate_inp_shexp.weight", [dim], GGML_TYPE_F32, make_f32_tensor(1, dim, 120 + layer_idx, 0.02)),
                (f"{prefix}.ffn_gate_shexp.weight", [dim, shared_inter], GGML_TYPE_Q4_K, make_q4_k_tensor(shared_inter, dim, 130 + layer_idx, 0.004)),
                (f"{prefix}.ffn_up_shexp.weight", [dim, shared_inter], GGML_TYPE_Q4_K, make_q4_k_tensor(shared_inter, dim, 140 + layer_idx, 0.004)),
                (f"{prefix}.ffn_down_shexp.weight", [shared_inter, dim], GGML_TYPE_Q4_K, make_q4_k_tensor(dim, shared_inter, 150 + layer_idx, 0.004)),
            ])
        else:
            tensors.extend([
                (f"{prefix}.ffn_gate.weight", [dim, hidden], GGML_TYPE_Q4_K, make_q4_k_tensor(hidden, dim, 130 + layer_idx, 0.005)),
                (f"{prefix}.ffn_up.weight", [dim, hidden], GGML_TYPE_Q4_K, make_q4_k_tensor(hidden, dim, 140 + layer_idx, 0.005)),
                (f"{prefix}.ffn_down.weight", [hidden, dim], GGML_TYPE_Q4_K, make_q4_k_tensor(dim, hidden, 150 + layer_idx, 0.005)),
            ])

    if include_mtp:
        tensors.extend([
            ("mtp.enorm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)),
            ("mtp.hnorm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)),
            ("mtp.eh_proj.weight", [2 * dim, dim], GGML_TYPE_Q4_K, make_q4_k_tensor(dim, 2 * dim, 501, 0.008)),
            ("mtp.norm.weight", [dim], GGML_TYPE_F32, make_f32_const_tensor(dim, 1.0)),
            ("mtp.lm_head.weight", [dim, vocab], GGML_TYPE_Q4_K, make_q4_k_tensor(vocab, dim, 777, 0.012)),
        ])

    write_gguf(out_path, kv_entries, tensors)


def run_hybrid_json(args: list[str]) -> dict[str, Any]:
    command = [str(MARROW_RUN_EXE), "hybrid", *args, "--json"]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\nstdout={completed.stdout}\nstderr={completed.stderr}")
    line = completed.stdout.strip().splitlines()[-1]
    return json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parsed = parser.parse_args()

    if not MARROW_RUN_EXE.exists():
        raise FileNotFoundError(f"Missing binary: {MARROW_RUN_EXE}")

    report: dict[str, Any] = {"gates": {}}
    with tempfile.TemporaryDirectory(prefix="marrow_hybrid_backlog_") as temp_dir_raw:
        temp_dir = pathlib.Path(temp_dir_raw)

        # Gate 1: Synthetic qwen35 + MTP + DeltaNet rollback exact parity
        mtp_gguf = temp_dir / "mini_qwen35_mtp.gguf"
        build_synthetic_qwen35_gguf(mtp_gguf, arch="qwen35", include_mtp=True, include_moe=False)
        base_mtp = run_hybrid_json([str(mtp_gguf), "--tokens", "1,2,3,4", "--max-tokens", "12", "--max-seq", "64", "--ignore-eos", "--mtp-draft-k", "0"])
        spec_mtp = run_hybrid_json([str(mtp_gguf), "--tokens", "1,2,3,4", "--max-tokens", "12", "--max-seq", "64", "--ignore-eos", "--mtp-draft-k", "3"])
        assert base_mtp["status"] == "ok" and spec_mtp["status"] == "ok"
        assert len(set(base_mtp["token_ids"])) >= 3, f"Degenerate baseline tokens: {base_mtp['token_ids']}"
        assert spec_mtp["mtp_weights_loaded"] is True, f"MTP weights not loaded: {spec_mtp}"
        assert spec_mtp["mtp_proposed"] > 0, f"MTP did not propose drafts: {spec_mtp}"
        assert spec_mtp["mtp_proposed"] > spec_mtp["mtp_accepted"], (
            f"Expected at least one MTP rejection to test DeltaNet rollback: {spec_mtp}"
        )
        assert base_mtp["token_ids"] == spec_mtp["token_ids"], (
            f"MTP parity mismatch!\nbase={base_mtp['token_ids']}\nspec={spec_mtp['token_ids']}"
        )
        report["gates"]["gate1_mtp_rollback_parity"] = {
            "status": "pass",
            "tokens": base_mtp["token_ids"],
            "mtp_weights_loaded": spec_mtp["mtp_weights_loaded"],
            "mtp_proposed": spec_mtp["mtp_proposed"],
            "mtp_accepted": spec_mtp["mtp_accepted"],
            "mtp_auto_disabled": spec_mtp["mtp_auto_disabled"],
        }
        print(f"GATE1_PASS mtp_proposed={spec_mtp['mtp_proposed']} mtp_accepted={spec_mtp['mtp_accepted']} tokens={spec_mtp['token_ids']}")

        # Gate 2: Synthetic qwen35moe hybrid CPU+GPU MoE routing determinism
        moe_gguf = temp_dir / "mini_qwen35moe.gguf"
        build_synthetic_qwen35_gguf(moe_gguf, arch="qwen35moe", include_mtp=False, include_moe=True)
        moe_run1 = run_hybrid_json([str(moe_gguf), "--tokens", "1,2,3", "--max-tokens", "8", "--max-seq", "64", "--ignore-eos"])
        moe_run2 = run_hybrid_json([str(moe_gguf), "--tokens", "1,2,3", "--max-tokens", "8", "--max-seq", "64", "--ignore-eos"])
        assert moe_run1["status"] == "ok" and moe_run2["status"] == "ok"
        assert moe_run1["arch"] == "qwen35moe", f"Expected qwen35moe, got {moe_run1['arch']}"
        assert moe_run1["num_experts"] == 4, f"Expected num_experts=4, got {moe_run1['num_experts']}"
        assert len(set(moe_run1["token_ids"])) >= 2, f"Degenerate MoE tokens: {moe_run1['token_ids']}"
        assert moe_run1["token_ids"] == moe_run2["token_ids"], (
            f"MoE non-deterministic!\nrun1={moe_run1['token_ids']}\nrun2={moe_run2['token_ids']}"
        )
        report["gates"]["gate2_hybrid_moe_routing"] = {
            "status": "pass",
            "arch": moe_run1["arch"],
            "num_experts": moe_run1["num_experts"],
            "tokens": moe_run1["token_ids"],
            "prefill_ms": moe_run1["prefill_ms"],
            "decode_tps": moe_run1["decode_tps"],
        }
        print(f"GATE2_PASS arch=qwen35moe num_experts=4 tokens={moe_run1['token_ids']}")

        # Gate 3: Batched m=2..8 dp4a prefill vs sequential m=1 decode parity on mini qwen35
        seq_ref = run_hybrid_json([str(mtp_gguf), "--tokens", "1", "--max-tokens", "8", "--max-seq", "64", "--ignore-eos"])
        assert seq_ref["status"] == "ok" and len(seq_ref["token_ids"]) == 8
        ref_tokens = seq_ref["token_ids"]
        batch_checks: dict[str, Any] = {}
        for batch_size in range(2, 9):
            prompt_seq = [1, *ref_tokens[: batch_size - 1]]
            prompt_csv = ",".join(str(token_id) for token_id in prompt_seq)
            batched_run = run_hybrid_json([str(mtp_gguf), "--tokens", prompt_csv, "--max-tokens", "1", "--max-seq", "64", "--ignore-eos"])
            expected_token = ref_tokens[batch_size - 1]
            got_token = batched_run["token_ids"][0]
            assert got_token == expected_token, (
                f"Batched m={batch_size} mismatch! prompt={prompt_csv} got={got_token} expected={expected_token} ref={ref_tokens}"
            )
            batch_checks[f"m{batch_size}"] = {
                "got": got_token,
                "expected": expected_token,
                "prefill_ms": batched_run["prefill_ms"],
            }
        report["gates"]["gate3_batched_dp4a_m2_to_m8"] = {
            "status": "pass",
            "seq_m1_tokens": ref_tokens,
            "checks": batch_checks,
        }
        print(f"GATE3_PASS m=2..8 exact parity against sequential m=1 ref={ref_tokens}")

    # Gate 4: Real Qwen3.5-9B-Q4_K_M.gguf A/B benchmark on RTX 3060 (2 back-to-back runs, compare warm 2nd run)
    if DEFAULT_QWEN35_GGUF.exists():
        cold_run = run_hybrid_json([str(DEFAULT_QWEN35_GGUF), "--bench"])
        warm_run = run_hybrid_json([str(DEFAULT_QWEN35_GGUF), "--bench"])
        for label, run_data in [("cold", cold_run), ("warm", warm_run)]:
            assert run_data["status"] == "ok", f"Qwen3.5-9B {label} status failed: {run_data}"
            assert run_data["token_ids"] == EXPECTED_QWEN35_TOKENS, (
                f"Qwen3.5-9B {label} parity FAIL!\ngot={run_data['token_ids']}\nexpected={EXPECTED_QWEN35_TOKENS}"
            )
        deltas = {
            key: round(float(warm_run[key]) - BASELINE_1DEB78D[key], 3)
            for key in BASELINE_1DEB78D
        }
        report["gates"]["gate4_qwen35_9b_ab"] = {
            "status": "pass",
            "baseline_1deb78d": BASELINE_1DEB78D,
            "run1_cold": {key: cold_run[key] for key in BASELINE_1DEB78D},
            "run2_warm": {key: warm_run[key] for key in BASELINE_1DEB78D},
            "delta_warm_vs_1deb78d": deltas,
            "token_ids": warm_run["token_ids"],
            "ggml_tensors": warm_run["ggml_tensors"],
            "f32_tensors": warm_run["f32_tensors"],
            "mtp_weights_loaded": warm_run["mtp_weights_loaded"],
        }
        print(
            f"GATE4_PASS 16/16 parity (run1+run2) "
            f"warm_prefill_ms={warm_run['prefill_ms']} (delta={deltas['prefill_ms']:+.3f}) "
            f"warm_decode_tps={warm_run['decode_tps']} (delta={deltas['decode_tps']:+.2f}) "
            f"warm_tg128_tps={warm_run['tg128_tps']} (delta={deltas['tg128_tps']:+.2f}) "
            f"warm_pp512_ms={warm_run['pp512_ms']} (delta={deltas['pp512_ms']:+.3f})"
        )
    else:
        report["gates"]["gate4_qwen35_9b_ab"] = {"status": "skipped", "reason": "Qwen3.5-9B GGUF not cached"}
        print("GATE4_SKIPPED Qwen3.5-9B GGUF not cached")

    # Gate 5: Real Qwen3.5-35B-A3B-Q4_K_M.gguf hybrid CPU+GPU MoE (optional when cached)
    if DEFAULT_QWEN35_MOE_GGUF.exists():
        moe_real = run_hybrid_json([
            str(DEFAULT_QWEN35_MOE_GGUF),
            "--prompt", "The capital of France is",
            "--max-tokens", "12",
            "--max-seq", "64",
        ])
        assert moe_real["status"] == "ok", f"Qwen3.5-35B-A3B failed: {moe_real}"
        assert moe_real["arch"] == "qwen35moe", f"Expected qwen35moe, got {moe_real['arch']}"
        assert moe_real["num_experts"] == 256, f"Expected 256 experts, got {moe_real['num_experts']}"
        assert "Paris" in moe_real["text"], f"Expected Paris in output, got: {moe_real['text']!r}"
        report["gates"]["gate5_qwen35_35b_a3b_moe"] = {
            "status": "pass",
            "arch": moe_real["arch"],
            "num_experts": moe_real["num_experts"],
            "ggml_tensors": moe_real["ggml_tensors"],
            "f32_tensors": moe_real["f32_tensors"],
            "prefill_ms": moe_real["prefill_ms"],
            "decode_ms": moe_real["decode_ms"],
            "decode_tps": moe_real["decode_tps"],
            "text": moe_real["text"],
            "token_ids": moe_real["token_ids"],
        }
        print(
            f"GATE5_PASS real Qwen3.5-35B-A3B (256 experts) "
            f"prefill_ms={moe_real['prefill_ms']} decode_tps={moe_real['decode_tps']} "
            f"text={moe_real['text']!r}"
        )
    else:
        report["gates"]["gate5_qwen35_35b_a3b_moe"] = {"status": "skipped", "reason": "Qwen3.5-35B-A3B GGUF not cached"}
        print("GATE5_SKIPPED Qwen3.5-35B-A3B GGUF not cached")

    report["overall"] = "pass"
    if parsed.out is not None:
        parsed.out.parent.mkdir(parents=True, exist_ok=True)
        parsed.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE_REPORT {parsed.out}")
    print("HYBRID_BACKLOG_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
