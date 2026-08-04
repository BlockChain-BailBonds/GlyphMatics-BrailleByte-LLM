import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class TestBrailleByteLM(unittest.TestCase):
    def test_forward_shape_and_loss(self):
        from braillebyte_llm.model import BrailleByteLM, ModelConfig
        model = BrailleByteLM(ModelConfig(d_model=32, n_heads=4, n_layers=1, context_length=8))
        tokens = torch.tensor([[1, 32, 41, 2]])
        logits, loss = model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (1, 4, 256))
        self.assertTrue(torch.isfinite(loss))
