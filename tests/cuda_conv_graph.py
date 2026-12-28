"""Run exported convolution graphs, including consumers that prevent activation fusion."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_competitors as suite
from marrow_export import export_module_to_pt2


class ConvBlock(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.projection = nn.Conv2d(8, 8, 3, padding=1, bias=False)
        self.normalization = nn.BatchNorm2d(8)
        self.branch = branch

    def forward(self, x):
        projected = self.normalization(self.projection(x))
        if self.branch == "plain":
            return torch.relu(projected)
        residual = projected + x
        activated = torch.relu(residual)
        if self.branch == "expose_projection":
            return activated + projected
        if self.branch == "expose_sum":
            return activated + residual
        return activated


def check(runner, name, model, shape, expect_relu=False, expect_residual=False):
    model.eval()
    sample = torch.randn(shape)
    export_module_to_pt2(model, (sample,), suite.COMP_DIR / f"{name}.pt2")
    np.save(suite.COMP_DIR / f"{name}_input.npy", sample.numpy())
    with torch.no_grad():
        np.save(suite.COMP_DIR / f"{name}_ref_out.npy", model(sample).numpy())
    for mode, precision in enumerate(("f32", "tf32", "fp16")):
        row = suite.bench_marrow_inf(runner, name, mode, precision, 1, 2)
        if not row.get("parity_pass") or not row.get("used_static_graph"):
            raise AssertionError((name, row))
        paths = ("half_columns", "float_columns", "conv_relu", "conv_residual_relu")
        if tuple(row[key] for key in paths) != (mode == 2, mode != 2, expect_relu, expect_residual):
            raise AssertionError((name, row))
        print(name, precision, row["relative_l2"], flush=True)


def main():
    torch.manual_seed(1912)
    torch.set_num_threads(2)
    runner = suite.build_marrow_inf_dual_runner()
    original = suite.COMP_DIR
    with tempfile.TemporaryDirectory(prefix="cuda-conv-") as folder:
        suite.COMP_DIR = Path(folder)
        try:
            for name in ("plain", "residual", "expose_projection", "expose_sum"):
                check(runner, name, ConvBlock(name), (1, 8, 15, 17),
                      name in ("plain", "residual"), name == "residual")
            for name, kernel, stride, padding, dilation, groups in (
                ("stem", 7, 2, 3, 1, 1),
                ("rectangular", (3, 5), (2, 1), (1, 2), 1, 2),
                ("dilated", 3, 1, 2, 2, 4),
                ("strided", 1, 2, 0, 1, 1),
            ):
                layer = nn.Conv2d(8, 16, kernel, stride, padding, dilation, groups)
                check(runner, name, nn.Sequential(layer, nn.ReLU()), (2, 8, 15, 17))
        finally:
            suite.COMP_DIR = original


if __name__ == "__main__":
    main()
