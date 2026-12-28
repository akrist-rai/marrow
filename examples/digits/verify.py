# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.16.0", "safetensors==0.8.0", "numpy==2.5.5"]
# ///
"""Check learning, checkpoint reload and agreement with a CPU PyTorch forward."""

from pathlib import Path
import sys

from safetensors import SafetensorError
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(2)
data = Path(__file__).resolve().parent / "data"


def read(name):
    path = data / f"{name}.safetensors"
    try:
        return load_file(str(path), device="cpu")
    except (OSError, SafetensorError) as error:
        step = "reload" if name == "reload" else "training"
        sys.exit(f"Cannot read {path}: {error}. Run {step} before verification.")


def logits(name):
    values = read(name).get("logits")
    if values is None or values.shape != (357, 10) or not torch.isfinite(values).all():
        sys.exit(f"Expected finite logits with shape [357, 10] in data/{name}.safetensors.")
    return values


try:
    records = bytearray((data / "test.bin").read_bytes())
except OSError as error:
    sys.exit(f"Cannot read data/test.bin: {error}. Run prepare.py before training.")
if len(records) != 357 * 65:
    sys.exit("Expected 357 records in data/test.bin. Run prepare.py before training.")
rows = torch.frombuffer(records, dtype=torch.uint8).reshape(357, 65)
images = rows[:, :-1].float().reshape(-1, 1, 8, 8) / 16.0
labels = rows[:, -1].long()
weights = read("digits")
before = logits("before")
after = logits("after")
reloaded = logits("reload")

try:
    with torch.no_grad():
        conv = F.conv2d(images, weights["conv.weight"], weights["conv.bias"], padding=1)
        reference = F.linear(F.relu(conv).flatten(1), weights["head.weight"], weights["head.bias"])
except (KeyError, RuntimeError) as error:
    sys.exit(f"Invalid weights in data/digits.safetensors: {error}")

scores = {}
for name, matrix in (("before", before), ("after", after), ("reload", reloaded), ("torch", reference)):
    if matrix.shape != after.shape or not torch.isfinite(matrix).all():
        sys.exit(f"Invalid {name} predictions.")
    scores[name] = (matrix.argmax(1) == labels).sum().item()
    print(f"{name}: {scores[name]}/357 ({100 * scores[name] / 357:.3f}%)")

if scores["after"] < 322 or scores["after"] <= scores["before"]:
    sys.exit("Expected accuracy to improve and reach at least 90%.")
if not torch.equal(after, reloaded):
    sys.exit("Reloaded logits differ. Run reload after the latest training run.")

changed = (reference.argmax(1) != after.argmax(1)).sum().item()
print("PyTorch max_abs_logit_error", (reference - after).abs().max().item(), "different_classes", changed)
if changed or not torch.allclose(after, reference, atol=2e-5, rtol=1e-5):
    sys.exit("PyTorch and Marrow predictions disagree.")
print("Training, reload and PyTorch checks passed.")
