"""Exercise encoder tiles and fallbacks with changing batches, widths and sequence lengths."""
from pathlib import Path
import os
from unittest.mock import patch
import sys
import tempfile

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
from bench_real_models import BgeSmallEncoder
from marrow_export import export_module_to_pt2


def main():
    torch.manual_seed(7583)
    torch.set_num_threads(2)
    cuda = sys.platform == "win32"
    binary = suite.build_marrow_inf_dual_runner()
    original = suite.COMP_DIR
    with tempfile.TemporaryDirectory(prefix="encoder-tiles-") as folder:
        suite.COMP_DIR = Path(folder)
        try:
            for batch, length, heads, width in (
                (2, 128, 4, 32), (1, 128, 3, 32), (2, 64, 4, 64), (1, 47, 3, 48), (1, 128, 16, 32)
            ):
                dim = heads * width
                model = BgeSmallEncoder(64, dim, 2, heads, 2 * dim + 16, 256, length).eval()
                if batch != 1:
                    model.pos_ids = model.pos_ids.repeat(batch, 1)
                    model.type_ids = model.type_ids.repeat(batch, 1)
                ids = torch.randint(0, 64, (batch, length))
                name = f"encoder_{batch}_{length}_{heads}_{width}"
                export_module_to_pt2(model, (ids,), suite.COMP_DIR / f"{name}.pt2")
                np.save(suite.COMP_DIR / f"{name}_input.npy", ids.numpy())
                with torch.no_grad():
                    np.save(suite.COMP_DIR / f"{name}_ref_out.npy", model(ids).numpy())
                modes = ("f32", "tf32", "fp16") if cuda else ("f32", "fp16")
                for mode, precision in enumerate(modes):
                    row = suite.bench_marrow_inf(binary, name, mode, precision, 1, 2)
                    if not row.get("parity_pass") or not row.get("used_static_graph"):
                        raise AssertionError((name, row))
                    if cuda:
                        expected = precision == "fp16" and length % 32 == 0 and width in (32, 64)
                        strided = precision != "fp16" and batch == 1 and length % 32 == 0 and width in (32, 64)
                        warp = strided and width == 32 and precision == "f32"
                        if row["strided_sdpa"] != strided or row["warp_value"] != warp:
                            raise AssertionError((name, row))
                        if strided and not row["shared_weight_bytes"] == row["packed_weight_bytes"] > 0:
                            raise AssertionError((name, row))
                        if strided:
                            with patch.dict(os.environ, {"MARROW_CUDA_PACK_QKV": "0", "MARROW_CUDA_TUNE": "0"}):
                                plain = suite.bench_marrow_inf(binary, name, mode, precision, 1, 2)
                            if plain["warp_value"] or plain["shared_weight_bytes"]:
                                raise AssertionError((name, plain))
                            if plain["strided_sdpa"] or plain["projection_choices"] or not plain["parity_pass"]:
                                raise AssertionError((name, plain))
                        if row["packed_sdpa"] != expected or row["grouped_sdpa"]:
                            raise AssertionError((name, row))
                    elif not row["mpp_encoder"]:
                        raise AssertionError((name, row))
                    print(name, precision, row["relative_l2"], flush=True)
        finally:
            suite.COMP_DIR = original


if __name__ == "__main__":
    main()
