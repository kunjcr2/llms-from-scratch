import torch
from torch import nn


class CompressedSparseAttention(nn.Module):
    """Attend to recent keys and the top-k matching older block summaries using causal attention."""

    def __init__(self, block_size=4, top_k=2):
        super().__init__()
        if block_size < 1 or top_k < 1:
            raise ValueError("Block size and top_k must be positive")
        self.block_size = block_size
        self.top_k = top_k

    def forward(self, q, k, v):
        # Inputs have shape (batch, heads, time, channels).
        if q.size(2) == 0:
            return v.clone()
        size = self.block_size
        blocks = k.size(2) // size
        end = blocks * size
        # Mean pooling makes one key and one value per complete block.
        keys = k[:, :, :end].unflatten(2, (blocks, size)).mean(dim=3)
        values = v[:, :, :end].unflatten(2, (blocks, size)).mean(dim=3)
        outputs = []
        for t in range(q.size(2)):
            # Summarize only blocks fully outside the most recent size tokens.
            count = max(0, (t + 1 - size) // size)
            start = count * size
            query = q[:, :, t:t + 1]
            old_keys, old_values = keys[:, :, :count], values[:, :, :count]
            if count > self.top_k:
                scores = query @ old_keys.transpose(-1, -2)
                indices = scores.topk(self.top_k, dim=-1).indices.transpose(-1, -2)
                old_keys = old_keys.gather(2, indices.expand(-1, -1, -1, k.size(-1)))
                old_values = old_values.gather(2, indices.expand(-1, -1, -1, v.size(-1)))
            visible_keys = torch.cat((old_keys, k[:, :, start:t + 1]), dim=2)
            visible_values = torch.cat((old_values, v[:, :, start:t + 1]), dim=2)
            logits = query @ visible_keys.transpose(-1, -2) / q.size(-1) ** 0.5
            outputs.append(logits.softmax(dim=-1) @ visible_values)
        return torch.cat(outputs, dim=2)
