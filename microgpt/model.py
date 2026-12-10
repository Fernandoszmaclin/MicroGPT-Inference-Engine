"""A single-sequence, pre-norm GPT decoder and autoregressive generation."""

from collections.abc import Mapping, Sequence
from math import isfinite

import numpy as np

from .backends import resolve_attention
from .checkpoint import validate_parameters
from .config import GPTConfig, as_int


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(variance + np.float32(1e-5)) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (
        np.float32(1) + np.tanh(np.float32(0.7978845608) * (x + np.float32(0.044715) * x**3))
    )


class KVCache:
    """Pre-allocated per-layer key/value buffers for incremental autoregressive decoding."""

    def __init__(self, config: GPTConfig):
        if not isinstance(config, GPTConfig):
            raise ValueError("cache config must be a GPTConfig instance")
        self.config = config
        head_dim = config.model_dim // config.num_heads
        shape = (config.num_heads, config.context_size, head_dim)
        self._keys = [np.empty(shape, dtype=np.float32) for _ in range(config.num_layers)]
        self._values = [np.empty(shape, dtype=np.float32) for _ in range(config.num_layers)]
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def reset(self) -> None:
        self._length = 0

    def _write_layer(
        self,
        layer_index: int,
        k: np.ndarray,
        v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        end = self._length + k.shape[1]
        self._keys[layer_index][:, self._length:end, :] = k
        self._values[layer_index][:, self._length:end, :] = v
        return (
            np.ascontiguousarray(self._keys[layer_index][:, :end, :]),
            np.ascontiguousarray(self._values[layer_index][:, :end, :]),
        )

    def _advance(self, count: int) -> None:
        self._length += count


class GPTModel:
    def __init__(
        self,
        config: GPTConfig,
        parameters: Mapping[str, np.ndarray],
        backend: str = "auto",
    ):
        validate_parameters(config, parameters)
        self.config = config
        self._parameters = {
            name: np.ascontiguousarray(value, dtype=np.float32)
            for name, value in parameters.items()
        }
        self.backend, self._attention = resolve_attention(backend)

    def new_cache(self) -> KVCache:
        return KVCache(self.config)

    def _token_array(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids)
        if ids.ndim != 1 or not 1 <= ids.size <= self.config.context_size:
            raise ValueError(f"expected between 1 and {self.config.context_size} token IDs")
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= self.config.vocab_size).any():
            raise ValueError("token IDs must be integers within the vocabulary")
        return ids.astype(np.intp, copy=False)

    def _hidden_states(self, ids: np.ndarray, cache: KVCache | None = None) -> np.ndarray:
        params = self._parameters
        config = self.config
        if cache is not None:
            if not isinstance(cache, KVCache) or cache.config != config:
                raise ValueError("cache must be a KVCache matching this model's config")
            if cache.length + ids.size > config.context_size:
                total = cache.length + ids.size
                raise ValueError(
                    f"sequence length {total} exceeds context_size {config.context_size}"
                )
        past = 0 if cache is None else cache.length
        x = params["token_embedding"][ids] + params["position_embedding"][past : past + ids.size]
        head_dim = config.model_dim // config.num_heads

        for index in range(config.num_layers):
            prefix = f"layers.{index}."
            normalized = _layer_norm(
                x, params[prefix + "attention_norm_weight"], params[prefix + "attention_norm_bias"]
            )
            qkv = normalized @ params[prefix + "qkv_weight"] + params[prefix + "qkv_bias"]
            q, k, v = (
                np.ascontiguousarray(
                    part.reshape(ids.size, config.num_heads, head_dim).transpose(1, 0, 2)
                )
                for part in np.split(qkv, 3, axis=-1)
            )
            if cache is not None:
                k, v = cache._write_layer(index, k, v)
            attended = (
                self._attention(q, k, v, past)
                .transpose(1, 0, 2)
                .reshape(ids.size, config.model_dim)
            )
            x = (
                x
                + attended @ params[prefix + "attention_out_weight"]
                + params[prefix + "attention_out_bias"]
            )

            normalized = _layer_norm(
                x, params[prefix + "mlp_norm_weight"], params[prefix + "mlp_norm_bias"]
            )
            inner = _gelu(normalized @ params[prefix + "mlp_in_weight"] + params[prefix + "mlp_in_bias"])
            x = x + inner @ params[prefix + "mlp_out_weight"] + params[prefix + "mlp_out_bias"]

        if cache is not None:
            cache._advance(ids.size)
        return _layer_norm(x, params["final_norm_weight"], params["final_norm_bias"])

    def logits(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        cache: KVCache | None = None,
    ) -> np.ndarray:
        """Return (tokens, vocabulary) logits, with a prediction for each input position."""
        hidden = self._hidden_states(self._token_array(token_ids), cache=cache)
        return hidden @ self._parameters["lm_head_weight"] + self._parameters["lm_head_bias"]

    def _sample_next_token(
        self,
        scores: np.ndarray,
        temperature: float,
        rng: np.random.Generator | None,
    ) -> int:
        if not np.isfinite(scores).all():
            raise ValueError("model produced non-finite logits")
        if rng is None:
            return int(scores.argmax())
        shifted = scores.astype(np.float64) - float(scores.max())
        with np.errstate(over="ignore"):
            weights = np.exp(shifted / temperature)
        return int(rng.choice(scores.size, p=weights / weights.sum()))

    def generate(
        self,
        token_ids: Sequence[int] | np.ndarray,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        seed: int | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> list[int]:
        """Generate new IDs, stopping before EOS or at the context limit."""
        context = self._token_array(token_ids).tolist()
        max_tokens = as_int(max_new_tokens, "max_new_tokens")
        if max_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if seed is not None:
            seed = as_int(seed, "seed")
        if eos_token_id is not None:
            eos_token_id = as_int(eos_token_id, "eos_token_id")
            if not 0 <= eos_token_id < self.config.vocab_size:
                raise ValueError("eos_token_id must be an integer within the vocabulary")
        if type(use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")

        rng = np.random.default_rng(seed) if temperature else None
        limit = min(max_tokens, self.config.context_size - len(context))
        if limit == 0:
            return []

        generated = []
        if use_cache:
            cache = self.new_cache()
            scores = self.logits(context, cache=cache)[-1]
            for step in range(limit):
                next_id = self._sample_next_token(scores, temperature, rng)
                if next_id == eos_token_id:
                    break
                generated.append(next_id)
                if step + 1 < limit:
                    scores = self.logits([next_id], cache=cache)[-1]
            return generated

        for _ in range(limit):
            scores = self.logits(context)[-1]
            next_id = self._sample_next_token(scores, temperature, rng)
            if next_id == eos_token_id:
                break
            generated.append(next_id)
            context.append(next_id)
        return generated
