"""MNIST inpainting data (paper Section 4.2): visible pixels X in R^759, removed 5x5 patch Y in R^25."""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

from src import config

_BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def _download(name: str, cache_dir: Path) -> Path:
    path = cache_dir / name
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_BASE_URL + name, path)
    return path


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        raw = np.frombuffer(fh.read(), dtype=np.uint8, offset=16)
    return raw.reshape(-1, 28, 28)


def patch_mask() -> np.ndarray:
    """Boolean (784,) mask of the centred patch: rows/cols PATCH_START .. PATCH_START + PATCH_SIZE - 1."""
    grid = np.zeros((28, 28), dtype=bool)
    s, e = config.PATCH_START, config.PATCH_START + config.PATCH_SIZE
    grid[s:e, s:e] = True
    return grid.reshape(-1)


def load_mnist_inpainting(cache_dir: str = config.MNIST_CACHE_DIR) -> dict[str, np.ndarray]:
    """60,000/10,000 MNIST split, pixels rescaled to [0, 1], 5x5 centre patch removed.

    Returns float32 arrays X_train (60000, 759), Y_train (60000, 25), X_test (10000, 759), Y_test (10000, 25).
    """
    cache = Path(cache_dir)
    mask = patch_mask()
    out: dict[str, np.ndarray] = {}
    for split in ("train", "test"):
        imgs = _read_images(_download(_FILES[f"{split}_x"], cache)).reshape(-1, 784).astype(np.float32) / 255.0
        out[f"X_{split}"] = np.ascontiguousarray(imgs[:, ~mask])
        out[f"Y_{split}"] = np.ascontiguousarray(imgs[:, mask])
    assert out["X_train"].shape == (60000, 759) and out["Y_train"].shape == (60000, 25)
    assert out["X_test"].shape == (10000, 759)
    assert 0.0 <= out["X_train"].min() and out["X_train"].max() <= 1.0
    return out
