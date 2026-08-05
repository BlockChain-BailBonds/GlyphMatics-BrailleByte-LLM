import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch is required')
class Glyphmatics30BTests(unittest.TestCase):
    def test_exact_30b_parameter_count_on_meta_device(self):
        from braillebyte_llm.model_30b import (
            Glyphmatics30BConfig,
            GlyphmaticsBrailleByte30B,
        )

        config = Glyphmatics30BConfig()
        model = GlyphmaticsBrailleByte30B(config, device='meta')
        self.assertEqual(config.parameter_count(), 29_991_836_160)
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            29_991_836_160,
        )

    def test_small_model_forward(self):
        from braillebyte_llm.model_30b import (
            Glyphmatics30BConfig,
            GlyphmaticsBrailleByte30B,
        )

        config = Glyphmatics30BConfig(
            context_length=16,
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            n_layers=2,
            ffn_dim=64,
        )
        model = GlyphmaticsBrailleByte30B(config)
        tokens = torch.tensor([[1, 0xE0, 5, 2]])
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (1, 4, 256))
        self.assertTrue(torch.isfinite(loss))
