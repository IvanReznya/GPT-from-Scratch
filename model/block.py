import torch
from torch import nn
from .attention import MultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim : int, num_heads : int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads)

        self.norm2 = nn.LayerNorm(embedding_dim)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        y = x + self.attention(self.norm1(x))
        return y + self.ffn(self.norm2(y))


