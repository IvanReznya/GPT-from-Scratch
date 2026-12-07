import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch.nn import functional as F
from model.gpt import GPT
from model.ngram import NGram
from tokenizer.bpe import BPETokenizer


def main(default_model='all'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['all', 'gpt', 'bigram', 'trigram'], default=default_model)
    parser.add_argument('--gpt-checkpoint', type=Path, default=Path('checkpoints/best_model.pt'))
    parser.add_argument('--tokenizer', type=Path, default=Path('checkpoints/tokenizer.json'))
    parser.add_argument('--test-dir', type=Path, default=Path('data/test'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/comparison'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    tokenizer = BPETokenizer.load(str(args.tokenizer.resolve()))
    fingerprint = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    names = ['gpt', 'bigram', 'trigram'] if args.model == 'all' else [args.model]
    models, metadata = {}, {}
    for name in names:
        path = args.gpt_checkpoint if name == 'gpt' else Path(f'checkpoints/{name}/best_model.pt')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state.get('tokenizer_sha256', fingerprint) != fingerprint:
            parser.error(f'{name}: tokenizer fingerprint mismatch')
        if name == 'gpt':
            config = {k: state[k] for k in ('vocab_size', 'block_size', 'embedding_dim', 'num_heads', 'num_layers') if k in state}
            model = GPT(**config)
            model.load_state_dict(state['model_state_dict'])
            model.eval()
            metadata[name] = dict(step=state.get('step'), val_loss=state.get('val_loss'), parameters=sum(p.numel() for p in model.parameters()))
        else:
            model = NGram.from_state(state['model'])
            metadata[name] = dict(alpha=model.alpha, validation_scores=state['validation_scores'])
        if (state['vocab_size'] if name == 'gpt' else model.vocab_size) != len(tokenizer.vocab):
            parser.error(f'{name}: vocabulary mismatch')
        models[name] = model
        metadata[name].update(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              train_sha256=state.get('train_sha256'))
    paths = sorted(args.test_dir.glob('*.txt'))
    if not paths:
        parser.error('No test files')
    rows, totals = [], {name: [0., 0] for name in names}
    for path in paths:
        tokens = tokenizer.encode(path.read_text(encoding='utf-8'))
        if len(tokens) < 3:
            parser.error(f'Too few tokens: {path}')
        for name, model in models.items():
            nll = 0.
            with torch.inference_mode():
                if name == 'gpt':

                    for start in range(2, len(tokens), 128):
                        positions = list(range(start, min(start+128, len(tokens))))
                        groups = {}
                        for i in positions:
                            context = tokens[max(0, i-model.block_size):i]
                            groups.setdefault(len(context), []).append((context, tokens[i]))
                        for group in groups.values():
                            x = torch.tensor([item[0] for item in group])
                            y = torch.tensor([item[1] for item in group])
                            nll += F.cross_entropy(model(x)[:, -1, :].double(), y, reduction='sum').item()
                else:
                    nll = sum(model.nll(tokens[max(0, i-model.order+1):i], tokens[i]) for i in range(2, len(tokens)))
            count = len(tokens)-2
            rows.append(dict(file=path.name, model=name, predictions=count, nll=nll, loss=nll/count, perplexity=math.exp(nll/count)))
            totals[name][0] += nll
            totals[name][1] += count
    for name, (nll, count) in totals.items():
        rows.append(dict(file='ALL', model=name, predictions=count, nll=nll, loss=nll/count, perplexity=math.exp(nll/count)))
        print(f'{name}: NLL={nll/count:.6f}, PPL={math.exp(nll/count):.4f}, targets={count}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / f'{args.model}_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata.update(created_at_utc=datetime.now(timezone.utc).isoformat(),
                    tokenizer_sha256=fingerprint, torch_version=torch.__version__,
                    protocol='each target once; positions >= 2; GPT context <= block_size',
                    test_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (args.output_dir / f'{args.model}_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
