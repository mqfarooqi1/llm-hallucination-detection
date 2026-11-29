from __future__ import annotations

import hashlib

import numpy as np
import pytest

import detectors


def hash_embed(texts) -> np.ndarray:
    """Bag-of-words hashed into 256 dimensions: a deterministic, offline stand-in
    for the real model. Identical texts give identical vectors."""
    texts = list(texts)
    out = np.zeros((len(texts), 256), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


@pytest.fixture
def fake_embed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(detectors, "embed", hash_embed)
    return hash_embed
