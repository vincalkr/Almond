"""Tests for almond_target's target choice and checks (no GPU, no model files: models are stand-ins)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import almond_target as A  # noqa: E402


def model(arch, n_embd, n_layer):
    return types.SimpleNamespace(arch=arch, meta={f"{arch}.embedding_length": n_embd, f"{arch}.block_count": n_layer})


class Target(unittest.TestCase):
    def test_qwen4(self):
        t, _ = A.target(model("qwen4exp", 2048, 41))
        self.assertEqual((t["template"], t["pack"], t["router"]), ("local/qwen4-local.json", True, "qwen"))

    def test_27b_by_size(self):
        m = model("qwen35", 5120, 65)
        self.assertEqual(A.target(m, 13.5 * 2**30)[0]["template"], "local/qwen27-local.json")
        self.assertEqual(A.target(m, 27 * 2**30)[0]["template"], "local/qwen27-q8-local.json")
        self.assertFalse(A.target(m)[0]["pack"])

    def test_other_shape_refused(self):
        t, why = A.target(model("qwen35", 4096, 40))
        self.assertIsNone(t)
        self.assertIn("no configuration for this shape", why)

    def test_no_prepare(self):
        self.assertIsNone(A.target(model("glm5-next", 6144, 78))[0])
        self.assertIsNone(A.target(model("sensenova_loop", 4096, 57))[0])   # llama-quantize cannot make it


class Impossible(unittest.TestCase):
    def test_blocks(self):
        self.assertIn("blocks of 256", A.impossible("Q4_K", {128}))
        self.assertIsNone(A.impossible("Q4_K", {512}))
        self.assertIsNone(A.impossible("IQ4_NL", {128}))
        self.assertIsNone(A.impossible("keep", {7}))


if __name__ == "__main__":
    unittest.main()
