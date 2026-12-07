import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, embedding_dim: int, head_dim: int):
        super().__init__()
        self.query = nn.Linear(embedding_dim, head_dim, bias=False)
        self.key = nn.Linear(embedding_dim, head_dim, bias=False)
        self.value = nn.Linear(embedding_dim, head_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)

        seq_len = x.size(1)
        allowed = torch.ones(
            seq_len, seq_len, dtype=torch.bool, device=x.device
        ).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))

        weights = scores.softmax(dim=-1)
        return weights @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim : int, num_heads : int):
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.head_dim = embedding_dim // num_heads
        self.heads = nn.ModuleList(
            [Head(embedding_dim, self.head_dim) for _ in range(num_heads)]
        )
        self.projection = nn.Linear(embedding_dim, embedding_dim, bias = False)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        head_outputs = [head(x) for head in self.heads]
        concatenated = torch.cat(head_outputs, dim=-1)
        return self.projection(concatenated)
