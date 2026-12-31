import torch
from torch import nn
from torch.nn import functional as F


class KimiDeltaAttention(nn.Module):
    """Decay each key channel independently before applying a delta-rule memory update."""

    def __init__(self, key_dim):
        super().__init__()
        self.write_gate = nn.Linear(key_dim, 1)
        self.decay_gate = nn.Linear(key_dim, key_dim)

    def forward(self, q, k, v):
        # Inputs have shape (batch, heads, time, channels).
        if q.size(2) == 0:
            return v.clone()
        memory = v.new_zeros((*k.shape[:2], k.size(-1), v.size(-1)))
        beta = self.write_gate(k).sigmoid()
        # Bound log decay to [-5, 0] for this toy KDA variant.
        decay = (-5.0 * self.decay_gate(k).sigmoid()).exp()
        k = F.normalize(k, dim=-1)
        outputs = []
        for t in range(q.size(2)):
            key = k[:, :, t].unsqueeze(-1)
            memory = decay[:, :, t].unsqueeze(-1) * memory
            prediction = (key.transpose(-1, -2) @ memory).squeeze(-2)
            update = beta[:, :, t] * (v[:, :, t] - prediction)
            memory = memory + key * update.unsqueeze(-2)
            outputs.append(q[:, :, t:t + 1] @ memory)
        return torch.cat(outputs, dim=2)
