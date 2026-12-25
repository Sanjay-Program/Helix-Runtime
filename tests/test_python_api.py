#!/usr/bin/env python3
"""Smoke tests for the BDNA Python ctypes bindings without external weights."""

import os
import sys
import unittest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
)

import bdna  # noqa: E402


class PythonAPITest(unittest.TestCase):
    def test_runtime_and_tensor(self):
        bdna.init_runtime(1)
        try:
            t = bdna.Tensor.from_list([[1.0, 2.0], [3.0, 4.0]], [2, 2])
            self.assertEqual(t.shape, (2, 2))
            self.assertEqual(t._ptr.contents.ndim, 2)
        finally:
            bdna.shutdown_runtime()

    def test_byte_level_tokenizer_roundtrip(self):
        with bdna.NativeTokenizer.byte_level() as tok:
            sample = "Hello, BDNA!"
            ids = tok.encode(sample)
            self.assertEqual(ids, list(sample.encode("utf-8")))
            self.assertEqual(tok.decode(ids), sample)
            self.assertEqual(tok.decode_bytes(ids), sample.encode("utf-8"))

        with self.assertRaises(RuntimeError):
            tok.encode("closed")

    def test_missing_model_raises(self):
        with self.assertRaises(RuntimeError):
            bdna.NativeModel.tinystories("/nonexistent/bdna_missing.safetensors")


if __name__ == "__main__":
    unittest.main()
