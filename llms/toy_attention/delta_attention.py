import torch
from torch import nn
from torch.nn import functional as F


class DeltaAttention(nn.Module):
    """Write the value prediction error into causal memory with a learned write rate."""

    def __init__(self, key_dim):
        super().__init__()
        self.write_gate = nn.Linear(key_dim, 1)

    def forward(self, q, k, v):
        # Inputs have shape (batch, heads, time, channels).
        if q.size(2) == 0:
            return v.clone()
        memory = v.new_zeros((*k.shape[:2], k.size(-1), v.size(-1)))
        beta = self.write_gate(k).sigmoid()
        k = F.normalize(k, dim=-1)
        outputs = []
        for t in range(q.size(2)):
            key = k[:, :, t].unsqueeze(-1)
            prediction = (key.transpose(-1, -2) @ memory).squeeze(-2)
            update = beta[:, :, t] * (v[:, :, t] - prediction)
            memory = memory + key * update.unsqueeze(-2)
            outputs.append(q[:, :, t:t + 1] @ memory)
        return torch.cat(outputs, dim=2)
