import torch
from torch.utils.data import Dataset


class TokenWindowDataset(Dataset):
    def __init__(self, token_ids : list[int], block_size : int):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if len(token_ids) <= block_size:
            raise ValueError("Need at least block_size + 1 tokens")

        self.tokens = torch.tensor(token_ids, dtype = torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.tokens) - self.block_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = index + self.block_size
        x = self.tokens[index:end]
        y = self.tokens[index + 1:end + 1]
        return x, y
