"""Check Transformer kernels in a compiled graph_ops cubin against torch."""

from __future__ import annotations

import ctypes as c
import sys
from pathlib import Path

import torch


def main(path: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.manual_seed(2026)
    torch.cuda.init()
    torch.empty(1, device="cuda")
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")

    def call(function_name, *args):
        status = getattr(driver, function_name)(*args)
        if status:
            raise RuntimeError(function_name, status)

    module = c.c_void_p()
    kernel = c.c_void_p()
    call("cuModuleLoadData", c.byref(module), path.read_bytes())
    try:
        call("cuModuleGetFunction", c.byref(kernel), module, b"k_short_sdpa")
        stream = c.c_void_p(torch.cuda.current_stream().cuda_stream)
        count = 0
        torch.backends.cuda.matmul.allow_tf32 = False
        for width in (32, 64):
            for cols in (32, 64, 96, 128):
                for rows, groups, batch in ((128, 1, 1), (32, 3, 2), (16, 12, 1), (80, 2, 2)):
                    for causal in (0, 1):
                        heads = 12
                        queries = torch.randn(batch, heads, rows, width, device="cuda")
                        shape = (batch, heads // groups, cols, width)
                        k, v = (torch.randn(*shape, device="cuda") for _ in range(2))
                        out = torch.zeros_like(queries)
                        scale = width ** -0.5 if rows != 80 else 0.25
                        keys = k.repeat_interleave(groups, 1).half().float()
                        values = v.repeat_interleave(groups, 1).half().float()
                        scores = queries.half().float() @ keys.transpose(-1, -2) * scale
                        if causal:
                            mask = torch.ones(rows, cols, device="cuda").triu(1).bool()
                            scores.masked_fill_(mask, -torch.inf)
                        ref = scores.softmax(dim=-1).half().float() @ values
                        params = [c.c_uint64(data.data_ptr()) for data in (queries, k, v, out)]
                        params.extend((c.c_uint32(rows), c.c_uint32(groups), c.c_uint32(causal),
                                       c.c_float(scale), c.c_uint32(width), c.c_uint32(cols)))
                        args = (c.c_void_p * len(params))(*(c.addressof(value) for value in params))
                        call("cuLaunchKernel", kernel, batch * heads * rows // 16, 1, 1,
                             32, 1, 1, 0, stream, args, None)
                        torch.cuda.synchronize()
                        torch.testing.assert_close(out, ref, atol=0.0015, rtol=0.0015)
                        count += 1
        call("cuModuleGetFunction", c.byref(kernel), module, b"k_packed_sdpa")
        for width in (32, 64):
            for length in (32, 64, 96, 128):
                for batch, heads in ((1, 3), (2, 4)):
                    for causal in (0, 1):
                        qkv = torch.randn(batch, length, 3, heads, width, device="cuda", dtype=torch.float16)
                        q, k, v = (t.float().transpose(1, 2) for t in qkv.unbind(2))
                        scale = 0.13 if causal else width ** -0.5
                        scores = q @ k.transpose(-1, -2) * scale
                        if causal:
                            mask = torch.ones(length, length, device="cuda").triu(1).bool()
                            scores.masked_fill_(mask, -torch.inf)
                        ref = (scores.softmax(-1).half().float() @ v).transpose(1, 2)
                        out = torch.empty_like(ref, memory_format=torch.contiguous_format)
                        cast = torch.empty_like(out, dtype=torch.float16)
                        params = [c.c_uint64(t.data_ptr()) for t in (qkv, out, cast)]
                        params.extend(c.c_uint32(n) for n in (length, heads, width, causal))
                        params.append(c.c_float(scale))
                        args = (c.c_void_p * len(params))(*(c.addressof(value) for value in params))
                        call("cuLaunchKernel", kernel, batch * heads * length // 16, 1, 1,
                             32, 1, 1, 0, stream, args, None)
                        torch.cuda.synchronize()
                        torch.testing.assert_close(out, ref, atol=0.0015, rtol=0.0015)
                        torch.testing.assert_close(cast, out.half(), atol=0, rtol=0)
                        count += 1
        call("cuModuleGetFunction", c.byref(kernel), module, b"k_rotary_f32")
        for width, length in ((16, 1), (32, 17), (64, 128), (78, 37)):
            shape = (2, 3, length, width)
            x = torch.randn(*shape, device="cuda")
            # Independent, non-unit coefficients detect hardcoded frequencies.
            cosine, sine = (torch.randn(length, width // 2, device="cuda") for _ in range(2))
            a, b = x.chunk(2, dim=-1)
            ref = torch.cat((a * cosine - b * sine, a * sine + b * cosine), dim=-1)
            out = torch.empty_like(x)
            n = x.numel() // 2
            params = [c.c_uint64(t.data_ptr()) for t in (x, cosine, sine, out)]
            params.extend(c.c_uint32(v) for v in (n, cosine.numel(), width // 2))
            args = (c.c_void_p * len(params))(*(c.addressof(v) for v in params))
            call("cuLaunchKernel", kernel, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args, None)
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            count += 1
        call("cuModuleGetFunction", c.byref(kernel), module, b"k_add_norm_cast")
        for width in range(128, 1025, 128):
            for rms in (True, False):
                rows = 13
                x = torch.randn(rows, width, device="cuda")
                y = torch.randn_like(x)
                weight = torch.randn(width, device="cuda")
                bias = None if rms else torch.randn_like(weight)
                expected = x + y
                centered = expected if rms else expected - expected.mean(-1, keepdim=True)
                reference = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-5) * weight
                if bias is not None:
                    reference += bias
                residual = torch.empty_like(x)
                output = x
                cast = torch.empty_like(output, dtype=torch.float16)
                params = [c.c_uint64(value.data_ptr() if value is not None else 0)
                          for value in (x, y, weight, bias, residual, output, cast)]
                params.extend((c.c_uint32(rows), c.c_uint32(width), c.c_float(1e-5)))
                args = (c.c_void_p * len(params))(*(c.addressof(value) for value in params))
                call("cuLaunchKernel", kernel, (rows + 3) // 4, 1, 1, 128, 1, 1, 0, stream, args, None)
                torch.cuda.synchronize()
                torch.testing.assert_close(residual, expected, atol=0, rtol=0)
                torch.testing.assert_close(output, reference, atol=4e-6, rtol=4e-6)
                torch.testing.assert_close(cast, output.half(), atol=0, rtol=0)
                count += 1
        for activation in ("gelu_erf", "silu_mul"):
            call("cuModuleGetFunction", c.byref(kernel), module, f"k_{activation}_cast".encode())
            for n in (31, 1024, 8195):
                x = torch.randn(n, device="cuda")
                cast = torch.empty_like(x, dtype=torch.float16)
                if activation == "silu_mul":
                    y = torch.randn_like(x)
                    output = torch.empty_like(x)
                    reference = torch.nn.functional.silu(x) * y
                    tensors = (x, y, output, cast)
                else:
                    reference = torch.nn.functional.gelu(x)
                    output = x
                    tensors = (x, cast)
                params = [c.c_uint64(value.data_ptr()) for value in tensors]
                params.append(c.c_uint64(n))
                args = (c.c_void_p * len(params))(*(c.addressof(value) for value in params))
                call("cuLaunchKernel", kernel, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args, None)
                torch.cuda.synchronize()
                torch.testing.assert_close(output, reference, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(cast, output.half(), atol=0, rtol=0)
                count += 1
        print(count, "CUDA Transformer kernel cases passed")
    finally:
        call("cuModuleUnload", module)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/marrow_cuda_graph_ops.cubin"))
