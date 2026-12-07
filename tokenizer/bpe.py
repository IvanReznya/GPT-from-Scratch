from pathlib import Path
import json

def get_stat(tokens : list[int]) -> dict[tuple[int, int], int]:
    stat = {}
    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair not in stat:
            stat[pair] = 0
        stat[pair] += 1
    return stat

def merge(tokens : list[int], pair : tuple[int, int], new_token : int) -> list[int]:
    new_tokens = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
            new_tokens.append(new_token)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return new_tokens

class BPETokenizer:

    def __init__(self):
        self.vocab = {i : bytes([i]) for i in range(256)}
        self.merges = {}


    def train(self, text : str, vocab_size : int) -> tuple[dict[int, bytes], dict[tuple[int, int], int]]:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        tokens = list(text.encode('utf-8'))

        for i in range(256, vocab_size):
            stat = get_stat(tokens)
            if not stat:
                break
            pair = max(stat, key=stat.get)
            self.vocab[i] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.merges[pair] = i
            tokens = merge(tokens, pair, i)
        return self.vocab, self.merges

    def encode(self, text : str) -> list[int]:
        tokens = list(text.encode('utf-8'))
        while True:
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            merge_pairs = [pair for pair in pairs if pair in self.merges]
            if not merge_pairs:
                break
            pair = min(merge_pairs, key=self.merges.get)
            new_token = self.merges[pair]
            tokens = merge(tokens, pair, new_token)
        return tokens


    def decode(self, tokens : list[int]) -> str:
        return b''.join(self.vocab[token] for token in tokens).decode('utf-8')



    def save(self, filename : str) -> None:
        path = Path(__file__).resolve().parent / filename
        rules = [[left, right, new_id] for (left, right), new_id in self.merges.items()]
        with open(path, "w", encoding="utf-8") as file:
            json.dump(rules, file, indent=2)

    @classmethod
    def load(cls, filename : str) -> "BPETokenizer":
        path = Path(__file__).resolve().parent / filename
        tokenizer = cls()
        with open(path, "r", encoding="utf-8") as file:
            rules = json.load(file)
        for left, right, new_id in rules:
            tokenizer.vocab[new_id] = tokenizer.vocab[left] + tokenizer.vocab[right]
            tokenizer.merges[(left, right)] = new_id
        return tokenizer



if __name__ == "__main__":

    tokenizer = BPETokenizer()
    tokenizer.train("Hello world! This is a test of the BPE tokenizer. "
                    "Let's see how it works.", vocab_size=512)

    sample = "Hello world!"
    tokens = tokenizer.encode(sample)
    assert tokens == [270]

    tokenizer.save("tokenizer.json")
    loaded = BPETokenizer.load("tokenizer.json")

    assert loaded.merges == tokenizer.merges
    assert loaded.encode(sample) == tokens
    assert loaded.decode(tokens) == sample

    print("Tokens:", tokens)
    print("Decoded text:", loaded.decode(tokens))
