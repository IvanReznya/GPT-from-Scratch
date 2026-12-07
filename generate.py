from pathlib import Path

import torch

from model.gpt import GPT
from tokenizer.bpe import BPETokenizer


checkpoint_dir = Path("checkpoints").resolve()
checkpoint = torch.load(
    checkpoint_dir / "best_model.pt",
    map_location="cpu",
    weights_only=True,
)
print(
    f'Шаг: {checkpoint.get("step", "не сохранён")} | '
    f'val loss: {checkpoint["val_loss"]:.4f}'
)

tokenizer = BPETokenizer.load(str(checkpoint_dir / "tokenizer.json"))

model = GPT(
    vocab_size=checkpoint["vocab_size"],
    block_size=checkpoint["block_size"],
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print(f'Эпоха: {checkpoint["epoch"]}, val loss: {checkpoint["val_loss"]:.4f}')

prompt = "Лида открыла"
ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

temperature = 0.8
max_new_tokens = 60

with torch.no_grad():
    for _ in range(max_new_tokens):
        context = ids[:, -model.block_size:]
        logits = model(context)[:, -1, :]



        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)

text_bytes = b"".join(tokenizer.vocab[i] for i in ids[0].tolist())
print(text_bytes.decode("utf-8", errors="replace"))
