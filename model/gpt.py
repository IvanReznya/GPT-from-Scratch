import torch
from torch import nn

from .block import TransformerBlock


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        block_size: int = 128,
        num_heads: int = 4,
        num_layers: int = 2
    ):
        super().__init__()

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(embedding_dim, num_heads) for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size, bias = False)


    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = token_ids.shape

        if seq_len > self.block_size:
            raise ValueError(f"Длина входа превышает {self.block_size} токенов")

        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.final_norm(x)

        return self.lm_head(x)


