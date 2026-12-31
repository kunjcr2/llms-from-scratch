import torch
from torch import nn


class LinearAttention(nn.Module):
    """Accumulate key-value outer products in causal memory and read with each query."""

    def forward(self, q, k, v):
        # Inputs have shape (batch, heads, time, channels).
        if q.size(2) == 0:
            return v.clone()
        memory = v.new_zeros((*k.shape[:2], k.size(-1), v.size(-1)))
        outputs = []
        for t in range(q.size(2)):
            key = k[:, :, t].unsqueeze(-1)
            memory = memory + key * v[:, :, t].unsqueeze(-2)
            outputs.append(q[:, :, t:t + 1] @ memory)
        return torch.cat(outputs, dim=2)
