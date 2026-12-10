import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from microgpt import GPTModel
from microgpt.backends import causal_attention_numpy, resolve_attention
from microgpt.native import _load_kernel, causal_attention, is_available

try:
    from tests.test_microgpt import sample_model
except ImportError:
    from test_microgpt import sample_model


class TestBackendSelection(unittest.TestCase):
    def test_unavailable_native_backend_falls_back_only_in_auto(self):
        with patch("microgpt.native.is_available", return_value=False):
            self.assertEqual(resolve_attention("auto"), ("numpy", causal_attention_numpy))
            self.assertEqual(resolve_attention("numpy"), ("numpy", causal_attention_numpy))
            with self.assertRaisesRegex(ValueError, "unavailable"):
                resolve_attention("c")

    def test_available_native_backend_is_selected(self):
        with patch("microgpt.native.is_available", return_value=True):
            self.assertEqual(resolve_attention("auto"), ("c", causal_attention))
            self.assertEqual(resolve_attention("c"), ("c", causal_attention))
            self.assertEqual(resolve_attention("numpy"), ("numpy", causal_attention_numpy))

    def test_stale_v1_symbol_returns_unavailable(self):
        stale_library = SimpleNamespace(microgpt_causal_attention=SimpleNamespace())
        _load_kernel.cache_clear()
        try:
            with patch("microgpt.native.ctypes.CDLL", return_value=stale_library):
                self.assertFalse(is_available())
        finally:
            _load_kernel.cache_clear()

    def test_numpy_attention_supports_past_tokens_and_single_token_decode(self):
        rng = np.random.default_rng(314)
        q, k, v = (rng.standard_normal((3, 7, 4), dtype=np.float32) for _ in range(3))
        full = causal_attention_numpy(q, k, v)

        for past, q_len in ((0, 7), (6, 1), (4, 3), (np.int64(5), 2)):
            kv_len = int(past) + q_len
            q_chunk = np.ascontiguousarray(q[:, int(past):kv_len, :])
            k_prefix = np.ascontiguousarray(k[:, :kv_len, :])
            v_prefix = np.ascontiguousarray(v[:, :kv_len, :])
            with self.subTest(past=past, q_len=q_len):
                actual = causal_attention_numpy(q_chunk, k_prefix, v_prefix, past_tokens=past)
                np.testing.assert_allclose(
                    actual, full[:, int(past):kv_len, :], rtol=1e-6, atol=1e-6
                )

        q_one = np.ascontiguousarray(q[:, :1, :])
        for bad_past in (-1, True, False, np.bool_(True), 1.5, 2):
            with self.subTest(bad_past=bad_past):
                with self.assertRaises(ValueError):
                    causal_attention_numpy(q_one, k[:, :1, :], v[:, :1, :], past_tokens=bad_past)


@unittest.skipUnless(is_available(), "optional C attention library is not built")
class TestNativeAttention(unittest.TestCase):
    def test_native_attention_matches_numpy(self):
        rng = np.random.default_rng(617)
        for shape, scale in (((1, 1, 1), 1), ((2, 4, 3), 1), ((4, 9, 8), 20)):
            with self.subTest(shape=shape, scale=scale):
                q, k = (rng.normal(0, scale, shape).astype(np.float32) for _ in range(2))
                v = rng.standard_normal(shape, dtype=np.float32)
                result = causal_attention(q, k, v)
                self.assertEqual(result.dtype, np.float32)
                np.testing.assert_array_equal(result[:, 0], v[:, 0])
                np.testing.assert_allclose(
                    result, causal_attention_numpy(q, k, v), rtol=3e-5, atol=3e-6
                )

    def test_native_attention_matches_numpy_with_past_tokens(self):
        rng = np.random.default_rng(709)
        q, k = (rng.normal(0, 5, (4, 9, 8)).astype(np.float32) for _ in range(2))
        v = rng.standard_normal((4, 9, 8), dtype=np.float32)

        for past, q_len in ((8, 1), (5, 4), (np.int64(3), 1)):
            kv_len = int(past) + q_len
            q_chunk = np.ascontiguousarray(q[:, int(past):kv_len, :])
            k_prefix = np.ascontiguousarray(k[:, :kv_len, :])
            v_prefix = np.ascontiguousarray(v[:, :kv_len, :])
            with self.subTest(past=past, q_len=q_len):
                actual = causal_attention(q_chunk, k_prefix, v_prefix, past_tokens=past)
                expected = causal_attention_numpy(q_chunk, k_prefix, v_prefix, past_tokens=past)
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)

        q_one = np.ascontiguousarray(q[:, :1, :])
        k_two = np.ascontiguousarray(k[:, :2, :])
        v_two = np.ascontiguousarray(v[:, :2, :])
        for bad_past in (-1, True, np.bool_(False), 0, 2):
            with self.subTest(bad_past=bad_past):
                with self.assertRaises(ValueError):
                    causal_attention(q_one, k_two, v_two, past_tokens=bad_past)

    def test_native_logits_match_numpy(self):
        config, tokenizer, parameters = sample_model()
        ids = [tokenizer.bos_token_id, *tokenizer.encode("abça")]
        reference = GPTModel(config, parameters, backend="numpy").logits(ids)
        self.assertEqual(resolve_attention("auto")[0], "c")
        for backend in ("c", "auto"):
            with self.subTest(backend=backend):
                model = GPTModel(config, parameters, backend=backend)
                self.assertEqual(model.backend, "c")
                logits = model.logits(ids)
                np.testing.assert_allclose(logits, reference, rtol=3e-5, atol=3e-6)

    def test_native_cli_matches_numpy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "demo.npz")
            command = [sys.executable, "-B", "-m", "microgpt"]
            subprocess.run([*command, "make-demo", path], capture_output=True, check=True)
            generate = [*command, "generate", path, "--prompt", "MiniApps"]
            expected = subprocess.check_output([*generate, "--backend", "numpy"])
            self.assertEqual(expected.strip(), b"MiniApps: viva o codigo!")
            for backend in ("c", "auto"):
                with self.subTest(backend=backend):
                    self.assertEqual(
                        subprocess.check_output([*generate, "--backend", backend]), expected
                    )

    def test_native_kv_cache_matches_numpy_multi_layer(self):
        config, tokenizer, parameters = sample_model(num_layers=2)
        ids = [tokenizer.bos_token_id, *tokenizer.encode("abça")]
        numpy_model = GPTModel(config, parameters, backend="numpy")
        native_model = GPTModel(config, parameters, backend="c")
        reference = numpy_model.logits(ids)

        cache = native_model.new_cache()
        parts = [native_model.logits(ids[:1], cache=cache)]
        for token in ids[1:]:
            parts.append(native_model.logits([token], cache=cache))
        self.assertEqual(cache.length, len(ids))
        np.testing.assert_allclose(np.concatenate(parts, axis=0), reference, rtol=3e-5, atol=3e-6)

        prompt = ids[:2]
        for kwargs in (
            {"max_new_tokens": 3},
            {"max_new_tokens": 3, "temperature": 0.9, "seed": 17},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(
                    native_model.generate(prompt, use_cache=True, **kwargs),
                    native_model.generate(prompt, use_cache=False, **kwargs),
                )
