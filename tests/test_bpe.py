from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tokenizer.bpe import BPETokenizer


class TestBPETokenizer(unittest.TestCase):
    def test_save_and_load(self):
        tokenizer = BPETokenizer()
        tokenizer.train("abcabc", vocab_size=258)

        self.assertEqual(tokenizer.encode("abc"), [257])

        with TemporaryDirectory() as directory:
            filename = str(Path(directory) / "tokenizer.json")
            tokenizer.save(filename)
            loaded = BPETokenizer.load(filename)

        self.assertEqual(loaded.merges, tokenizer.merges)
        self.assertEqual(loaded.vocab, tokenizer.vocab)
        self.assertEqual(loaded.encode("abc"), [257])
        self.assertEqual(loaded.decode([257]), "abc")
