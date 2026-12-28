"""Check causality and head sharing in exported prefill graphs on Apple GPU family 10."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
from bench_real_models import LlamaPrefillModel
from marrow_export import export_module_to_pt2


def main():
    torch.manual_seed(2105)
    torch.set_num_threads(2)
    runner = suite.build_marrow_inf_dual_runner()
    original = suite.COMP_DIR
    with tempfile.TemporaryDirectory(prefix="metal-prefill-") as folder:
        suite.COMP_DIR = Path(folder)
        try:
            for length, heads, shared, width, vocab, hidden, require_mpp in (
                (128, 4, 2, 64, 1024, 768, True),
                (128, 6, 2, 64, 1024, 1152, True),
                (47, 4, 2, 32, 1024, 384, True),
                # Check causal correctness even when the arena layout or the
                # exported single-KV-head expansion needs the generic path.
                (128, 4, 2, 64, 64, 336, False),
                (128, 3, 1, 64, 1024, 576, False),
            ):
                name = f"prefill_{length}_{heads}_{shared}_{width}"
                model = LlamaPrefillModel(vocab, heads * width, 2, heads, shared, hidden, length).eval()
                ids = torch.randint(0, 64, (1, length))
                export_module_to_pt2(model, (ids,), suite.COMP_DIR / f"{name}.pt2")
                split = length // 2
                changed = ids.clone()
                changed[:, split:] = (changed[:, split:] + 1) % 64
                for mode, precision in enumerate(("f32", "fp16")):
                    prefix = None
                    for sample in (ids, changed):
                        with torch.no_grad():
                            expected = model(sample).numpy()
                        np.save(suite.COMP_DIR / f"{name}_input.npy", sample.numpy())
                        output = suite.COMP_DIR / "logits.npy"
                        cmd = [runner, suite.COMP_DIR / f"{name}.pt2", suite.COMP_DIR / f"{name}_input.npy",
                               output, str(mode), "1", "2"]
                        proc = subprocess.run(cmd, check=True, capture_output=True, text=True,
                                              env={**os.environ, "MARROW_METAL_REPORT_PATH": "1"})
                        actual = np.load(output).reshape(expected.shape)
                        row = suite.inference_quality(actual, expected, precision)
                        fast = "marrow_metal_prefill=mpp" in proc.stderr
                        if not row["parity_pass"] or (require_mpp and not fast):
                            raise AssertionError((name, row, proc.stderr[-300:]))
                        if prefix is None:
                            prefix = actual[:, :split].copy()
                        else:
                            np.testing.assert_array_equal(prefix, actual[:, :split])
                    print(name, precision, "mpp" if fast else "fallback", "prefix unchanged", flush=True)
        finally:
            suite.COMP_DIR = original


if __name__ == "__main__":
    main()
