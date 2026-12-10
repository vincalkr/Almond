"""Tests for engine_types: the source parsing (no GPU, no model files)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_types as E  # noqa: E402

SRC = """
#ifdef ALMOND_Q6K_EXPERTS
#define ALMOND_GU_FMTS(X) X(16) X(12) X(14)
#else
#define ALMOND_GU_FMTS(X) X(16) X(12)
#endif
bool is_iq(int t) {
    return t == 16 || t == 12 ||
#ifdef ALMOND_Q6K_EXPERTS
           t == 14;
#else
           t == 99;
#endif
}
"""


class Parse(unittest.TestCase):
    def test_ifdef_branches(self):
        on = E._active(SRC, {"ALMOND_Q6K_EXPERTS"})
        off = E._active(SRC, set())
        self.assertEqual(E.macro_ids(on, "ALMOND_GU_FMTS"), {16, 12, 14})
        self.assertEqual(E.macro_ids(off, "ALMOND_GU_FMTS"), {16, 12})
        self.assertEqual(E.func_ids(on, "bool is_iq(int t)"), {16, 12, 14})
        self.assertEqual(E.func_ids(off, "bool is_iq(int t)"), {16, 12, 99})

    def test_absent(self):
        self.assertEqual(E.macro_ids(SRC, "NOPE"), set())
        self.assertEqual(E.func_ids(SRC, "bool nope(int t)"), set())


class Engines(unittest.TestCase):
    """The real sources: every engine parses to non-empty lists with the types its shipped files use."""

    def setUp(self):
        self.e = E.engines()

    def test_qwen(self):
        q = self.e["qwen"]
        self.assertIn("Q6_K", q.roles["down"])          # ALMOND_Q6K_EXPERTS branch taken
        self.assertNotIn("Q4_K", q.roles["down"])       # 2026-12-09: no Q4_K down kernel
        self.assertIn("Q4_K", q.roles["gate_up"])
        self.assertEqual(q.roles["ple"], {"IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "Q4_0", "BF16"})  # I8 packs left out

    def test_ds41_fork_types(self):
        d = self.e["ds41"]
        for t in ("Q2_K", "Q3_K", "MXFP4", "IQ2_XXS"):
            self.assertIn(t, d.roles["down"])

    def test_glm_moe_gate(self):
        g = self.e["glm"]
        for t in ("Q2_K", "Q4_K", "IQ2_XXS"):           # the GSQ-RCO 3.5bit file's expert types
            self.assertIn(t, g.roles["gate_up"] & g.roles["down"])

    def test_inkling(self):
        self.assertEqual(self.e["inkling"].roles["down"], {"F32", "F16", "BF16", "Q8_0", "NVFP4"})

    def test_ggml_engines_no_limit(self):
        for k in ("qwen35", "hy4", "ggml"):
            self.assertIsNone(self.e[k].runs("down", "IQ1_S"))

    def test_roles(self):
        self.assertEqual(E.role_of("blk.3.ffn_down_exps.weight"), "down")
        self.assertEqual(E.role_of("blk.0.ffn_gate_up_exps.weight"), "gate_up")
        self.assertEqual(E.role_of("per_layer_token_embd.weight"), "ple")
        self.assertEqual(E.role_of("v.blk.2.attn_qkv.weight"), "dense")


if __name__ == "__main__":
    unittest.main()
