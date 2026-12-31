import torch
from torch import nn


class SparseAttention(nn.Module):
    """Sliding-window causal attention scores only the most recent window of keys."""

    def __init__(self, window_size=4):
        super().__init__()
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size

    def forward(self, q, k, v):
        # Inputs have shape (batch, heads, time, channels).
        if q.size(2) == 0:
            return v.clone()
        outputs = []
        for t in range(q.size(2)):
            window = slice(max(0, t + 1 - self.window_size), t + 1)
            logits = q[:, :, t:t + 1] @ k[:, :, window].transpose(-1, -2)
            weights = (logits / q.size(-1) ** 0.5).softmax(dim=-1)
            outputs.append(weights @ v[:, :, window])
        return torch.cat(outputs, dim=2)
