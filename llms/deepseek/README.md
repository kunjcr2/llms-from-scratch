# DeepSeek Architecture Notes

Start with the [architecture overview](deepseek.md), then follow the component notes and [reference code](code/).

| Component | Notes |
| --- | --- |
| Attention | [Multi-Head Latent Attention](notes/multi_head_latent_attention.md), [KV cache](notes/kv_cache.md), and [Compressed Sparse Attention](notes/compressed_sparse_attention.md) |
| Position | [Rotary positional encoding](notes/rotary_positional_encoding.md) and [sinusoidal positional encoding](notes/sinusoidal_positional_encoding.md) |
| Experts and memory | [Mixture of Experts](notes/mixture_of_experts.md) and [Engram memory](notes/engram_memory.md) |
| Prediction and residual paths | [Multi-token prediction](notes/mtp_theoretical.md), [MTP implementation](notes/mtp_technical.md), and [manifold-constrained hyper-connections](notes/manifold_constraint_hyper_connection.md) |

The [DeepSeek notebook](code/deepseek_complete.ipynb) collects the implementation in one place. Supporting figures are in [assets](assets/).
