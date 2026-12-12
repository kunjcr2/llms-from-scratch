# 10. Inference

Inference uses a fixed language model to produce responses to prompts. It powers interactive chat and code completion, batch data processing, model evaluation, test-time reasoning, and response sampling during reinforcement learning. Unlike training, these costs recur for every request. The lecture asks how to deliver useful model quality while reducing the time and memory needed to serve it.

## 1. Metrics and the two phases

- **Time to first token (TTFT)** is the delay before a user sees any generated text. It includes processing the prompt, or **prefill**.
- **Inter-token latency** measures how quickly subsequent tokens arrive for one request. It matters for interactive use.
- **Throughput** measures tokens produced per unit time across all requests. It matters especially for batch work and serving cost. High aggregate throughput does not imply low latency for an individual user.

During training, the full target sequence is known, so a causal Transformer can process its positions in parallel. During inference, each new token depends on earlier generated tokens. **Prefill** processes all prompt positions together and is usually a large, compute-heavy operation. **Decode** generates one token per request per step; this is sequential and often limited by memory bandwidth. Requests also arrive and finish at different times, so useful batch size changes dynamically.

## 2. Why decoding is memory limited

**Arithmetic intensity** is FLOPs performed per byte transferred from high-bandwidth memory (HBM). For a BF16 matrix multiplication `XW`, with `X` of shape `B × D` and `W` of shape `D × F`, the leading costs are

\[
\text{FLOPs} \approx 2BDF,\qquad
\text{bytes} \approx 2(BD+DF+BF).
\]

When `B` is much smaller than `D` and `F`, reading the shared weight matrix dominates, so intensity is approximately `B` FLOPs per byte. With one vector (`B = 1`), the GPU reads a large matrix to do comparatively little work. Batching many independent inputs reuses those weights and raises intensity. As a rough roofline check, a BF16 H100 peak of about 989 TFLOP/s divided by 3.3 TB/s of HBM bandwidth gives roughly 300 FLOPs per byte. The lecture's idealized matmul therefore needs a batch on the order of 300 to become compute limited; real kernels and achieved hardware rates change the crossover.

For the Transformer's weight-heavy projections and MLP, the relevant matrix row count is approximately `B T`, where `B` is requests in the batch and `T` is query positions processed together. Prefill can have large `T` even for one request. Decode has `T = 1`, so it needs many concurrent requests to reuse weights efficiently.

Attention has a different bottleneck. Let `S` be the number of prior positions each query attends to. Its leading attention work is proportional to `B S T D`; reading the sequence-specific keys and values also scales with `B S`. The lecture's simplified attention intensity is proportional to `S T / (S + T)`. In prefill, `T ≈ S`, so it grows with sequence length. In decode, `T = 1`, so it stays on the order of one regardless of batch size. Each request has its **own** key-value (KV) history: batching shares model weights, but does not reuse one request's cache for another. FlashAttention avoids some intermediate HBM traffic, changing constants without removing this decode-time KV read.

These are first-order bandwidth arguments, not complete performance predictions. Short prompts, small kernels, communication, and imperfect overlap can make other costs important.

## 3. The KV cache and a bandwidth model

Naively, generating a token by rerunning the model on the entire extended prefix repeats calculations for old positions. In a causal Transformer, old positions' key and value vectors do not change when a new token is appended. **KV caching** stores those vectors after prefill; each decode step computes the new token's vectors and attends to the cached history. Attention work per new token then grows roughly linearly with context length rather than recomputing the full prefix's quadratic attention.

For BF16, cache memory for `B` requests of context length `S`, `L` layers, `K` KV heads per layer, and head dimension `H` is approximately

\[
M_{\mathrm{KV}} = B S L K H \times 2\;\text{(key and value)}\times 2\;\text{(bytes)}
= 4BSLKH\;\text{bytes}.
\]

Unlike training, inference needs no gradient or optimizer state, but it must keep model weights and the growing KV cache. Under an idealized bandwidth-limited decode step, reading `M_weights + M_KV` bytes takes at least roughly `(M_weights + M_KV) / bandwidth`; that step emits `B` tokens, so aggregate throughput is roughly `B / step_time`. Increasing `B` amortizes weight reads but increases cache traffic and per-step latency. Eventually throughput gains diminish, and the cache may no longer fit in HBM. Longer contexts similarly increase both memory use and attention traffic.

For the lecture's illustrative 13B model on one H100, the simple model predicts about 8 ms per token at batch size one, or roughly 124 tokens/s aggregate. These figures are estimates under simplifying assumptions, not serving benchmarks. Batch size 256 exceeds the assumed device memory in that example. If one model copy fits per GPU, **replicating** it on `M` GPUs is a simple way to multiply aggregate throughput by roughly `M` without changing single-request latency or synchronizing weights. Larger models may instead require sharding weights and possibly the cache.

## 4. Reduce KV traffic through architecture

KV size is proportional to stored positions, layers, KV heads, and head dimension. The lecture presents ways to reduce each factor while checking any effect on model quality:

| Method | What is stored or shared | Main trade-off |
| --- | --- | --- |
| Grouped-query attention (GQA) | Several query heads share each KV head, so `K` is smaller. Multi-query attention is the extreme `K = 1`. | Reduces cache and permits larger batches; too much sharing can hurt quality. |
| Multi-head latent attention (MLA) | Projects keys and values into a compact latent representation for caching. | Shrinks stored dimension; implementation must account for positional information such as RoPE. |
| Cross-layer attention | Reuses KV representations across multiple layers. | Reduces the number of distinct cached layers; sharing may raise perplexity somewhat. |
| Local or sliding-window attention | Retains only a recent window of KV vectors for local layers. | Cache per local layer stops growing beyond the window, but distant information can be lost. |

GQA changes the number of **KV heads**, not the number of query heads. Fewer cached heads reduce direct bandwidth demand and can allow a larger serving batch, providing a second throughput gain. The lecture notes that some Llama 2 sizes used GQA and that Llama 3 adopted it more broadly.

MLA reduces cached *dimension* rather than simply reducing the number of heads. DeepSeek's implementation stores a compact latent vector plus additional positional information. The lecture describes a large cache reduction, while noting that its displayed accuracy comparison did not substantiate the claimed advantage over GQA; the notes should therefore treat relative quality as an empirical question.

Cross-layer sharing reduces repeated KV storage across layers. Sharing a cache also requires compatible KV projections for the layers using it; the rest of each layer need not become identical. Local attention discards tokens that fall outside its window, giving bounded KV size for that layer. Purely local layers can miss long-range dependencies, so hybrid models interleave local and full-attention layers. Combining windowing, cross-layer sharing, and a smaller KV representation can reduce cache further, subject to measured quality.

Long prompts still require substantial storage in any full-attention layers. Prompt compression or summary tokens are another possible direction, but the lecture does not develop them.

## 5. Alternatives to full attention and autoregression

State-space models (SSMs) use a recurrent state rather than a KV vector for every past position. This can make decode state constant in sequence length. Early S4-style models had attractive long-sequence behavior and both recurrent and convolutional interpretations, but struggled with language tasks requiring **associative recall**: retrieve a particular value paired with a key far back in a long sequence. Later approaches including Mamba improved content-dependent retrieval. The lecture points to hybrid large models that keep some full-attention layers while replacing most layers with lighter recurrent ones. Their speed and quality depend on how much information a fixed-size state can retain.

**Linear attention** rewrites or approximates the attention interaction using feature maps and an accumulated state. Under suitable forms, processing scales linearly with sequence length and decoding can update a fixed-size state. The lecture describes recent large hybrid models using linear or local attention for most layers and occasional full attention for stronger recall. These hybrids trade cache size against the ability to recover precise distant details.

**Text diffusion** changes the generation dependency itself. It proposes many token positions in parallel and iteratively refines them, rather than committing to one token after another. Parallel updates can better use accelerator compute, but several refinement rounds are needed and the quality and task generality of the cited fast coding models remain open. Their reported token-speed comparisons should not be read as proof of equal capability across tasks.

## 6. Quantization, pruning, and distillation

**Quantization** stores or computes with fewer bits. Moving from BF16 weights or cache values toward 8-bit or 4-bit forms can reduce HBM traffic and memory footprint, potentially lowering latency and allowing larger batches. Accuracy and kernel overhead determine the actual gain; dequantization or mixed-precision handling can erase a nominal bandwidth advantage. Quantization can be included during training or applied to an already trained model.

Simple post-training quantization maps floating-point values into a finite integer range using a scale, then approximately reconstructs them for computation. Outliers make one shared scale difficult: fitting an unusually large value into INT8 can waste precision on the rest. **LLM.int8()** handles salient outlier dimensions in higher precision while quantizing most computation; the lecture says its immediate advantage was fitting a model in memory, with possible speed overhead. Activation-aware weight quantization uses observed activations to identify weights whose quantization error matters most, enabling more aggressive weight compression.

**Pruning** removes model structure such as layers, heads, or hidden dimensions. The cited NVIDIA approach scores importance on a small calibration set, removes less important parts, then distills the original model into the smaller one to recover quality. Unlike speculative decoding below, quantization and pruning can change outputs; compare quality and realized latency after the full serving implementation.

## 7. Speculative decoding: faster exact sampling

The target model can score several supplied tokens in parallel more efficiently than it can generate them one by one. Speculative decoding exploits this asymmetry. A cheap **draft model** proposes `k` tokens autoregressively; the target scores those proposals in one pass. For each proposed token `x`, drawn from draft distribution `p`, accept it with probability `min(1, q(x)/p(x))`, where `q` is the target distribution at that position. At the first rejection, draw a replacement from the normalized positive residual `max(q - p, 0)` and restart drafting from the corrected prefix. If all proposals pass, the procedure can also sample an additional token from the target's next-position distribution.

The rejection correction is what makes the output distribution **exactly the target model's sampling distribution** under the same decoding settings. Merely accepting tokens that look likely under the target would not provide that guarantee. Speedup depends on draft cost, how well `p` matches `q`, the accepted prefix length, and the cost of target verification. The lecture reports roughly a twofold gain in an example, not a universal multiplier. Drafting can use a small distilled model or more integrated proposals such as Medusa-style multiple-token heads and EAGLE-style target features.

## 8. Scheduling live requests and managing cache memory

Real traffic has different arrival times, prompt lengths, output lengths, and sometimes shared prefixes. **Continuous batching** returns control to a scheduler after each decode step so new requests can join and completed requests can leave. It avoids waiting for every member of a fixed batch to finish. **Selective batching** handles each request's attention against its own KV history while combining independent MLP work across requests.

Allocating one contiguous KV region per request wastes memory when output length is unknown and requests finish at different times. **PagedAttention**, used in vLLM, divides each request's cache into fixed-size blocks and maps its logical token positions to physical blocks placed wherever memory is available. This limits fragmentation and avoids reserving a full maximum-length cache up front. Shared prefixes can reference the same blocks; reference counts and copy-on-write let requests diverge without duplicating the common prefix immediately.

The overall serving decision is therefore broader than making a fixed model's kernels faster. Model architecture, precision, cache representation, batching policy, and the desired latency and quality jointly determine the best use of inference resources.
