"""Causal scaled dot-product attention and backend selection."""

from collections.abc import Callable
from functools import lru_cache
from math import sqrt

import numpy as np


Attention = Callable[[np.ndarray, np.ndarray, np.ndarray, int], np.ndarray]


def _validate_past_tokens(past_tokens: int) -> int:
    if isinstance(past_tokens, (bool, np.bool_)) or not isinstance(past_tokens, (int, np.integer)):
        raise ValueError("past_tokens must be a non-negative integer")
    value = int(past_tokens)
    if value < 0:
        raise ValueError("past_tokens must be a non-negative integer")
    return value


@lru_cache(maxsize=64)
def _causal_mask(q_tokens: int, past_tokens: int) -> np.ndarray:
    mask = np.triu(np.ones((q_tokens, past_tokens + q_tokens), dtype=bool), k=past_tokens + 1)
    mask.flags.writeable = False
    return mask


def causal_attention_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    past_tokens: int = 0,
) -> np.ndarray:
    """Compute attention for tensors laid out as (heads, tokens, head_dim)."""
    past = _validate_past_tokens(past_tokens)
    if (
        q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or not all(q.shape)
        or not all(k.shape)
        or k.shape != v.shape
        or q.shape[0] != k.shape[0]
        or q.shape[2] != k.shape[2]
        or k.shape[1] != past + q.shape[1]
    ):
        raise ValueError("q, k and v must have compatible non-empty rank-3 shapes for past_tokens")

    scores = (q @ k.swapaxes(-1, -2)) / np.float32(sqrt(q.shape[-1]))
    if q.shape[1] > 1:
        scores = np.where(_causal_mask(q.shape[1], past), -np.inf, scores)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v


def resolve_attention(backend: str) -> tuple[str, Attention]:
    if backend not in ("numpy", "c", "auto"):
        raise ValueError(f"unknown attention backend: {backend!r}")
    if backend != "numpy":
        try:
            from . import native
        except ImportError:
            native = None
        if native is not None and native.is_available():
            return "c", native.causal_attention
        if backend == "c":
            raise ValueError("C attention backend is unavailable; use numpy or auto")
    return "numpy", causal_attention_numpy
