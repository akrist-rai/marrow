"""Compare packed CUDA decode with independently decoded GGUF blocks.

uv run --no-project --with gguf python tests/cuda_gguf.py marrow_cuda_train_ops.cubin
"""

import ctypes as c
import sys
from pathlib import Path

import gguf
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
u64 = c.c_uint64
i32 = c.c_int32


def matrix(rng, kind, rows, width):
    elements, size = gguf.GGML_QUANT_SIZES[kind]
    blocks = rng.integers(0, 256, (rows * width // elements, size), dtype=np.uint8)
    # Use finite half scales with both signs. Exercise the complete range
    # of signed Q6 group scales, high bits and Q5_K minima.
    halves = blocks.view("<f2")
    scale = -1 if kind == 14 else 0
    factor = 0.00005 if kind in (13, 14) else 0.001
    halves[:, scale] = rng.uniform(-factor, factor, len(blocks))
    if kind == 13:
        halves[:, 1] = rng.uniform(0, 0.0005, len(blocks))
    dense = gguf.quants.dequantize(blocks, kind).reshape(rows, width)
    return blocks, dense


def check(cubin):
    driver = c.WinDLL("nvcuda.dll") if sys.platform == "win32" else c.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(name, status)

    module = c.c_void_p()
    context = c.c_void_p()
    buffers = []

    def upload(data):
        pointer = u64()
        call("cuMemAlloc_v2", c.byref(pointer), u64(data.nbytes))
        buffers.append(pointer)
        call("cuMemcpyHtoD_v2", pointer, c.c_void_p(data.ctypes.data), u64(data.nbytes))
        return pointer

    def compare(pointer, expected, exact=False):
        actual = np.empty_like(expected, order="C")
        call("cuMemcpyDtoH_v2", c.c_void_p(actual.ctypes.data), pointer, u64(actual.nbytes))
        if exact:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def launch(name, grid, batch, threads, *params):
        kernel = c.c_void_p()
        call("cuModuleGetFunction", c.byref(kernel), module, name.encode())
        args = (c.c_void_p * len(params))(*(c.addressof(x) for x in params))
        call("cuLaunchKernel", kernel, grid, batch, 1, threads, 1, 1, 0, None, args, None)

    call("cuInit", 0)
    call("cuDevicePrimaryCtxRetain", c.byref(context), 0)
    call("cuCtxSetCurrent", context)
    rng = np.random.default_rng(922)
    try:
        call("cuModuleLoadData", c.byref(module), cubin.read_bytes())
        for types, width in (((6, 8, 6), 576), ((13, 14, 8), 1536), ((14, 13, 6), 4864)):
            rows, batch = 7, 3
            n, k = u64(rows), u64(width)
            x = rng.standard_normal((batch, width), dtype=np.float32)
            dx = upload(x)
            raw, results, outputs = [], [], []
            ids = np.array([rows - 1, 0, 2], dtype=np.uint32)
            for tag in types:
                blocks, weight = matrix(rng, gguf.GGMLQuantizationType(tag), rows, width)
                data = upload(blocks)
                raw.append(data)
                half = upload(np.zeros_like(weight, dtype=np.float16))
                launch("t_gguf_unpack_f16", (weight.size + 255) // 256, 1, 256,
                       data, half, u64(weight.size), i32(tag))
                compare(half, weight.astype(np.float16), exact=True)
                emb = upload(np.zeros_like(x))
                for tied in (0, 1):
                    launch("t_gguf_embed_f32", (x.size + 255) // 256, 1, 256,
                           data, upload(ids), emb, u64(batch), k, i32(tag), i32(tied))
                    expected = weight[ids]
                    if tied:
                        expected = expected.astype(np.float16).astype(np.float32)
                    compare(emb, expected, exact=bool(tied))
                projection = x @ weight.T
                results.append(projection)
                dst = upload(np.ones_like(projection))
                launch("t_gguf_gemv_f32", 2, batch, 128, dx, data, dst, n, k, i32(tag), i32(1))
                compare(dst, 1 + projection)
                outputs.append(dst)
            launch("t_gguf_qkv_f32", 6, batch, 128, dx, *raw, *outputs, n, k, n, *map(i32, types))
            for dst, projection in zip(outputs, results):
                compare(dst, projection)
            launch("t_gguf_swiglu_f32", 2, batch, 128, dx, *raw[:2], outputs[0], n, k, *map(i32, types[:2]))
            compare(outputs[0], results[0] / (1 + np.exp(-results[0])) * results[1])
            print(f"PASS width={width} types={types}")
    finally:
        for pointer in buffers:
            call("cuMemFree_v2", pointer)
        if module.value:
            call("cuModuleUnload", module)
        call("cuDevicePrimaryCtxRelease_v2", 0)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
