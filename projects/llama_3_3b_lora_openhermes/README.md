---
base_model: meta-llama/Llama-3.2-3B
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:meta-llama/Llama-3.2-3B
- lora
- transformers
---

# Llama 3.2 3B LoRA on OpenHermes 2.5

This project instruction-tunes Llama 3.2 3B with LoRA on OpenHermes 2.5. The [training script](llama_finetune.py) records the setup, and the [inference guide](inference/README.md) documents the vLLM container.

## Training configuration

| Setting | Value in the script |
| --- | --- |
| Base model | `meta-llama/Llama-3.2-3B` |
| Training data | First 200,000 OpenHermes 2.5 records before filtering, using the first user and assistant turns |
| Validation | 5% shuffled split of the processed data with seed 42 |
| Sequence length | 1,024 tokens |
| LoRA | Rank 16, alpha 32, dropout 0.05 on attention and MLP projections |
| Optimization | Learning rate 2e-4, cosine schedule, batch size 2 per device, 8 gradient accumulation steps, and a one-epoch budget |
| Precision | BF16 with gradient checkpointing |

The script masks the prompt portion of the labels and selects the best saved checkpoint by validation loss. The inference guide records the run's training loss and hardware. Published adapters and tokenizer files are linked on [Hugging Face](https://huggingface.co/kunjcr2/llama3-3b-lora-openhermes).
