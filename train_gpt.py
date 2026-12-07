import argparse
import hashlib
import random
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from model.gpt import GPT
from training.dataset import TokenWindowDataset
from tokenizer.bpe import BPETokenizer


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    loss = count = 0
    for x, y in loader:
        loss += F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='sum').item()
        count += y.numel()
    return loss / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path('data/train.txt'))
    parser.add_argument('--val', type=Path, default=Path('data/val.txt'))
    parser.add_argument('--output-dir', type=Path, default=Path('checkpoints/gpt'))
    parser.add_argument('--tokenizer', type=Path, default=Path('checkpoints/tokenizer.json'))
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--block-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.block_size) < 1 or args.lr <= 0:
        parser.error('epochs, batch-size, block-size and lr must be positive')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = args.train.read_text(encoding='utf-8')
    if args.tokenizer.exists():
        tokenizer = BPETokenizer.load(str(args.tokenizer.resolve()))
    else:
        tokenizer = BPETokenizer()
        tokenizer.train(train, 512)
        args.tokenizer.parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(args.tokenizer.resolve()))
    tokenizer.save(str((args.output_dir / 'tokenizer.json').resolve()))
    loader = DataLoader(TokenWindowDataset(tokenizer.encode(train), args.block_size), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TokenWindowDataset(tokenizer.encode(args.val.read_text(encoding='utf-8')), args.block_size), batch_size=args.batch_size)
    architecture = dict(vocab_size=len(tokenizer.vocab), block_size=args.block_size,
                        embedding_dim=64, num_heads=4, num_layers=2)
    model = GPT(**architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best, step = float('inf'), 0
    for epoch in range(1, args.epochs + 1):
        for x, y in loader:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 200 == 0:
                best = save(model, val_loader, args, architecture, epoch, step, best)
        best = save(model, val_loader, args, architecture, epoch, step, best)


def save(model, loader, args, architecture, epoch, step, best):
    loss = evaluate(model, loader)
    print(f'epoch={epoch} step={step} val NLL={loss:.6f}')
    if loss < best:
        torch.save(dict(model_state_dict=model.state_dict(), **architecture, epoch=epoch,
                        step=step, val_loss=loss, seed=args.seed,
                        train_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
                        tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()),
                   args.output_dir / 'best_model.pt')
    return min(best, loss)


if __name__ == '__main__':
    main()
