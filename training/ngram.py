import argparse
import hashlib
from pathlib import Path
import torch
from model.ngram import NGram
from tokenizer.bpe import BPETokenizer


def main(order):
    parser = argparse.ArgumentParser(description=f'Train order-{order} count model')
    parser.add_argument('--train', type=Path, default=Path('data/train.txt'))
    parser.add_argument('--val', type=Path, default=Path('data/val.txt'))
    parser.add_argument('--tokenizer', type=Path, default=Path('checkpoints/tokenizer.json'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    tokenizer = BPETokenizer.load(str(args.tokenizer.resolve()))
    train = tokenizer.encode(args.train.read_text(encoding='utf-8'))
    val = tokenizer.encode(args.val.read_text(encoding='utf-8'))
    model = NGram(order, len(tokenizer.vocab)).fit(train)
    scores = {}
    for alpha in (0.001, 0.01, 0.1, 1.0):
        model.alpha = alpha
        scores[alpha] = model.loss(val)
    model.alpha = min(scores, key=scores.get)
    output = args.output or Path(f'checkpoints/{"bigram" if order == 2 else "trigram"}/best_model.pt')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state(), validation_scores=scores,
                    train_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
                    tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()), output)
    print(f'{output}: alpha={model.alpha}, val NLL={scores[model.alpha]:.6f}')
