"""Frozen, randomly initialised MLP feature maps (forward pass only, NumPy)."""

from typing import Callable

import numpy as np

Layers = list[tuple[np.ndarray, np.ndarray]]


def init_mlp(sizes: list[int], rng: np.random.Generator, gain_sq: float = 2.0) -> Layers:
    """Random frozen MLP with layer widths `sizes` (input, hidden..., output).

    Weights are drawn N(0, gain^2 / fan_in) with zero biases (variance-preserving, He-style for
    gain^2 = 2); the paper does not specify the initialisation scheme.
    """
    assert len(sizes) >= 2 and all(s > 0 for s in sizes)
    layers: Layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        w = (rng.standard_normal((fan_in, fan_out)) * np.sqrt(gain_sq / fan_in)).astype(np.float32)
        b = np.zeros(fan_out, dtype=np.float32)
        layers.append((w, b))
    return layers


def _activation(name: str) -> Callable[[np.ndarray], np.ndarray]:
    if name == "relu":
        return lambda z: np.maximum(z, 0.0, out=z)
    if name == "tanh":
        return np.tanh
    raise ValueError(f"unknown activation {name!r}")


def mlp_forward(layers: Layers, x: np.ndarray, activation: str = "relu") -> np.ndarray:
    """Forward pass; the output layer is linear. Returns float32 of shape (n, output dim)."""
    act = _activation(activation)
    h = np.asarray(x, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        h = h @ w + b
        if i < len(layers) - 1:
            h = act(h)
    return h
