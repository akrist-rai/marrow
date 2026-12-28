"""Export small graphs that exercise both sides of the CUDA fusion guards."""
from pathlib import Path
from unittest.mock import patch
import os
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
import marrow_export


class Gated(nn.Module):
    def __init__(self, reuse):
        super().__init__()
        self.gate = nn.Linear(128, 256, bias=False)
        self.up = nn.Linear(128, 256, bias=False)
        self.down = nn.Linear(256, 128, bias=False)
        self.reuse = reuse

    def forward(self, x):
        gate = F.silu(self.gate(x))
        up = self.up(x)
        product = gate * up
        y = self.down(product)
        if self.reuse == 2:
            return y + self.down(up)
        return y + self.down(gate) if self.reuse else y


class Rotary(nn.Module):
    def __init__(self, reuse):
        super().__init__()
        self.register_buffer("cos", torch.randn(1, 1, 48, 16))
        self.register_buffer("sin", torch.randn(1, 1, 48, 16))
        self.reuse = reuse

    def forward(self, x):
        a = x[..., :16]
        b = x[..., 16:]
        rotated = torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], -1)
        return rotated + torch.cat([b, a], -1) if self.reuse else rotated


class Expanded(nn.Module):
    def __init__(self, reuse):
        super().__init__()
        self.register_buffer("keys", torch.randn(1, 2, 64, 32))
        self.register_buffer("values", torch.randn(1, 2, 64, 32))
        self.reuse = reuse

    @staticmethod
    def repeat(x):
        return x.unsqueeze(2).expand(1, 2, 3, 64, 32).reshape(1, 6, 64, 32)

    def forward(self, queries):
        keys = self.repeat(self.keys)
        values = self.repeat(self.values)
        result = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
        return result + keys if self.reuse else result


class Packed(nn.Module):
    def __init__(self, reuse, batch=2):
        super().__init__()
        self.q = nn.Linear(128, 128)
        self.k = nn.Linear(128, 128)
        self.v = nn.Linear(128, 128)
        self.batch = batch
        self.reuse = reuse

    def forward(self, x):
        query = self.q(x)
        queries = query.view(self.batch, 64, 4, 32).permute(0, 2, 1, 3)
        keys = self.k(x).view(self.batch, 64, 4, 32).permute(0, 2, 1, 3)
        values = self.v(x).view(self.batch, 64, 4, 32).permute(0, 2, 1, 3)
        y = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
        result = y.permute(0, 2, 1, 3).reshape(self.batch, 64, 128)
        return result + query if self.reuse else result


class GroupedRotary(nn.Module):
    def __init__(self, reuse, *, width=32, kv=2, group=3, seq=64, causal=True, separate=False):
        super().__init__()
        self.width, self.kv, self.group = width, kv, group
        dim = kv * group * width
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv * width, bias=False)
        self.v = nn.Linear(dim, kv * width, bias=False)
        self.register_buffer("cos", torch.randn(1, 1, seq, width // 2))
        self.register_buffer("sin", torch.randn(1, 1, seq, width // 2))
        self.register_buffer("other", torch.randn(1, 1, seq, width // 2))
        self.reuse, self.causal, self.separate = reuse, causal, separate

    def rotate(self, x, cosine):
        half = self.width // 2
        a, b = x[..., :half], x[..., half:]
        return torch.cat([a * cosine - b * self.sin, a * self.sin + b * cosine], -1)

    def forward(self, x):
        batch, seq, dim = x.shape
        query = self.q(x)
        queries = query.view(batch, seq, self.kv * self.group, self.width).permute(0, 2, 1, 3)
        keys = self.k(x).view(batch, seq, self.kv, self.width).permute(0, 2, 1, 3)
        values = self.v(x).view(batch, seq, self.kv, self.width).permute(0, 2, 1, 3)
        queries = self.rotate(queries, self.cos)
        keys = self.rotate(keys, self.other if self.separate else self.cos)
        keys = keys.repeat_interleave(self.group, dim=1)
        values = values.repeat_interleave(self.group, dim=1)
        y = F.scaled_dot_product_attention(queries, keys, values, is_causal=self.causal, scale=0.13)
        out = y.permute(0, 2, 1, 3).contiguous().view(batch, seq, dim)
        return out + query if self.reuse else out


class Residual(nn.Module):
    def __init__(self, reuse):
        super().__init__()
        self.proj = nn.Linear(128, 128)
        self.norm = nn.LayerNorm(128)
        self.down = nn.Linear(128, 128)
        self.reuse = reuse

    def forward(self, x):
        residual = x + self.proj(x)
        y = self.down(self.norm(residual))
        return y + residual if self.reuse else y


def check_fixture(runner, name, model, shape, flag, expected, modes, disable=None):
    sample = torch.randn(shape)
    marrow_export.export_module_to_pt2(model, (sample,), suite.COMP_DIR / f"{name}.pt2")
    with torch.no_grad():
        reference = model(sample).numpy()
    np.save(suite.COMP_DIR / f"{name}_input.npy", sample.numpy())
    np.save(suite.COMP_DIR / f"{name}_ref_out.npy", reference)
    for mode, precision in modes:
        row = suite.bench_marrow_inf(runner, name, mode, precision, 1, 2)
        if not row.get("parity_pass") or not row.get("used_static_graph"):
            raise AssertionError((name, row))
        if row[flag] != expected or row["relative_l2"] > 0.005:
            raise AssertionError((name, flag, row))
        if expected and disable:
            with patch.dict(os.environ, {disable: "0"}):
                plain = suite.bench_marrow_inf(runner, name, mode, precision, 1, 2)
            if plain[flag] or not plain["parity_pass"] or not plain["used_static_graph"]:
                raise AssertionError((name, disable, plain))
        print(name, precision, flag, expected, row["relative_l2"], flush=True)


def check_fusions(runner):
    half = ((2, "fp16"),)
    floats = ((0, "f32"), (1, "tf32"))
    options = {"packed_gate": "MARROW_CUDA_PACK_GATE", "packed_rotary": "MARROW_CUDA_PACK_QKV"}
    specs = [
        (Gated, (13, 128), "packed_gate"),
        (GroupedRotary, (2, 64, 192), "packed_rotary"),
        (Rotary, (2, 3, 48, 32), "rotary"),
        (Expanded, (1, 6, 64, 32), "grouped_sdpa"),
        (Packed, (2, 64, 128), "packed_sdpa"),
        (Residual, (13, 128), "norm_cast"),
    ]
    for constructor, shape, flag in specs:
        # Gated also checks an extra consumer of the parallel projection.
        for reuse in ((0, 1, 2) if constructor == Gated else (0, 1)):
            expected = constructor == Residual or not reuse
            check_fixture(runner, f"{constructor.__name__}_{reuse}", constructor(reuse).eval(),
                          shape, flag, expected, half, options.get(flag))
    for reuse in (False, True):
        check_fixture(runner, f"strided_causal_{int(reuse)}", Packed(reuse, batch=1).eval(),
                      (1, 64, 128), "strided_sdpa", not reuse, floats, "MARROW_CUDA_PACK_QKV")
    for batch, width, kv, group, seq, reuse, expected in (
        (1, 64, 1, 4, 96, False, True), (1, 32, 2, 3, 64, False, True),
        (1, 32, 2, 2, 32, True, False), (2, 32, 2, 3, 64, False, False),
    ):
        name = f"float_heads_{batch}_{width}_{kv}_{group}_{seq}_{int(reuse)}"
        model = GroupedRotary(reuse, width=width, kv=kv, group=group, seq=seq).eval()
        check_fixture(runner, name, model, (batch, seq, width * kv * group),
                      "rotary_heads", expected, floats, "MARROW_CUDA_PACK_QKV")
    for width, kv, group, seq, separate, expected in (
        (64, 1, 4, 96, False, True), (32, 2, 2, 48, False, False),
        (32, 2, 2, 32, True, False), (32, 2, 2, 32, False, True),
    ):
        name = f"rotary_{width}_{kv}_{group}_{seq}_{int(separate)}"
        model = GroupedRotary(False, width=width, kv=kv, group=group, seq=seq,
                              causal=False, separate=separate).eval()
        check_fixture(runner, name, model, (2, seq, width * kv * group), "packed_rotary", expected, half)


def main():
    torch.manual_seed(478)
    torch.set_num_threads(2)
    runner = suite.build_marrow_inf_dual_runner()
    with tempfile.TemporaryDirectory(prefix="cuda-fusions-") as folder:
        with patch.object(suite, "COMP_DIR", Path(folder)):
            check_fusions(runner)


if __name__ == "__main__":
    main()
