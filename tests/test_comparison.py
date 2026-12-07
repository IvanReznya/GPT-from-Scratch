import math
import unittest
import torch
from model.ngram import NGram
from model.gpt import GPT


class ComparisonTests(unittest.TestCase):
    def test_normalization_and_unseen_backoff(self):
        model = NGram(3, 4, .1).fit([0, 1, 2, 0, 1, 3])
        for context in ([0, 1], [3, 3], []):
            self.assertAlmostEqual(sum(math.exp(-model.nll(context, t)) for t in range(4)), 1.)

    def test_trigram_uses_second_context_token(self):
        model = NGram(3, 4).fit([0, 1, 2, 3, 1, 0] * 5)
        self.assertLess(model.nll([0, 1], 2), model.nll([3, 1], 2))
        restored = NGram.from_state(model.state())
        self.assertEqual(restored.nll([0, 1], 2), model.nll([0, 1], 2))

    def test_gpt_cannot_see_future(self):
        torch.manual_seed(42)
        model = GPT(8, embedding_dim=8, block_size=4, num_heads=2, num_layers=1).eval()
        a, b = torch.tensor([[0, 1, 2, 3]]), torch.tensor([[0, 1, 6, 7]])
        with torch.no_grad():
            torch.testing.assert_close(model(a)[:, :2], model(b)[:, :2])
