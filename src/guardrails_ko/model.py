"""A linear n-gram classifier that needs only the standard library.

Features are hashed n-grams of the jamo skeleton, binary, L2-normalised. The
weight file is one int8 per bucket, so the package stays small and inference is
a sum over table lookups.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from zlib import crc32

_DIGIT = re.compile(r"[0-9]+")

WINDOW = 420  # skeleton characters, roughly 150-170 syllables
STRIDE = 210


@dataclass(frozen=True)
class LinearModel:
    weights: bytes  # signed 8-bit
    scale: float
    bias: float
    orders: tuple[int, ...]
    threshold: float
    window: int = WINDOW
    stride: int = STRIDE

    def score(self, skeleton: str) -> float:
        buckets = features(skeleton, self.orders, len(self.weights))
        if not buckets:
            return 0.0
        w = self.weights
        total = sum(w[b] - 256 if w[b] > 127 else w[b] for b in buckets)
        z = total * self.scale / math.sqrt(len(buckets)) + self.bias
        return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))

    def windows(self, skeleton: str) -> Iterator[tuple[int, int, float]]:
        """Score overlapping windows, so a short attack in a long document shows."""
        n = len(skeleton)
        # Too few letters to judge: identifiers, numbers, a single word.
        if sum(c.isalpha() for c in skeleton) < 12:
            return
        start = 0
        while True:
            end = min(n, start + self.window)
            yield start, end, self.score(skeleton[start:end])
            if end == n:
                return
            start += self.stride


def canonical(skeleton: str) -> str:
    """What the model sees: which digit it is never matters, only that there is one."""
    return _DIGIT.sub("0", skeleton)


def features(skeleton: str, orders: tuple[int, ...], n_buckets: int) -> set[int]:
    """Hashed n-grams. ``utf-16-le`` keeps every character two bytes wide."""
    data = canonical(skeleton).encode("utf-16-le", "replace")
    size = len(data)
    return {crc32(data[i : i + 2 * n]) % n_buckets for n in orders for i in range(0, size - 2 * n + 2, 2)}


def dump(model: LinearModel) -> bytes:
    header = {
        "format": 1,
        "scale": model.scale,
        "bias": model.bias,
        "orders": model.orders,
        "threshold": model.threshold,
        "window": model.window,
        "stride": model.stride,
        "buckets": len(model.weights),
    }
    return json.dumps(header).encode() + b"\n" + model.weights


def loads(data: bytes) -> LinearModel:
    header_line, _, weights = data.partition(b"\n")
    h = json.loads(header_line)
    if h.get("format") != 1 or h["buckets"] != len(weights):
        raise ValueError("not a guardrails-ko model file, or it is truncated")
    return LinearModel(
        weights=weights,
        scale=h["scale"],
        bias=h["bias"],
        orders=tuple(h["orders"]),
        threshold=h["threshold"],
        window=h["window"],
        stride=h["stride"],
    )


@lru_cache(maxsize=1)
def load_default() -> LinearModel:
    return loads(files("guardrails_ko").joinpath("data/injection.bin").read_bytes())
