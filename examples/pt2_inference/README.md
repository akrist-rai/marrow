# `.pt2` Zero-CPython Inference Example

This example loads a PyTorch `.pt2` export and a `.npy` input file without Python, runs inference, and optionally writes a Perfetto trace.

## Run from the repository root

```bash
uv run --no-project --with torch --with numpy python tools/marrow_export.py --builtin convnext --out build/model.pt2 --save-input build/input.npy
blood run --release marrow_pt2_inference.main -- build/model.pt2 build/input.npy build/trace.json
```

The binary prints the output element count, the first value, and the elapsed time in milliseconds.
