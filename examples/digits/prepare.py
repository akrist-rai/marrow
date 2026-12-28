# /// script
# requires-python = ">=3.12"
# dependencies = ["scikit-learn==1.10.0", "numpy==2.5.5"]
# ///
"""Split scikit-learn's handwritten digits into train and test records."""

from pathlib import Path
import sys

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
data = Path(__file__).resolve().parent / "data"
images, labels = load_digits(return_X_y=True)
if images.shape != (1797, 64) or not np.array_equal(images, images.astype(np.uint8)):
    sys.exit("Expected 1797 images with 64 integer pixel values each.")

records = np.column_stack([images, labels]).astype(np.uint8)
train, test = train_test_split(
    np.arange(len(labels)), train_size=1440, stratify=labels, random_state=17
)
if set(train) & set(test):
    sys.exit("Training and test records overlap.")

try:
    data.mkdir(exist_ok=True)
    for name, indices in (("train", train), ("test", test)):
        path = data / f"{name}.bin"
        path.write_bytes(records[indices].tobytes())
        print(f"Wrote {len(indices)} digits to {path}")
except OSError as error:
    sys.exit(f"Cannot prepare {data}: {error}")
