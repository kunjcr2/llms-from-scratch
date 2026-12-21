# 17. Multimodality

Vision-language models turn images or video frames into sequences a language model can consume. The lecture follows that design from contrastive vision encoders to LLaVA and Qwen-VL, then examines how Chameleon generates images by extending next-token prediction to a discrete image vocabulary. Each timestamp jumps to the corresponding point in the [Stanford lecture](https://www.youtube.com/watch?v=26FtD08ZpOU).

## 1. [0:00](https://www.youtube.com/watch?v=26FtD08ZpOU&t=0s) · What counts as a token?

An **omnimodel** would take mixed inputs and emit mixed outputs across text, images, audio, and video. This lecture focuses mainly on visual inputs. A transformer consumes a sequence of vectors. Text typically reaches it through discrete subword IDs and an embedding lookup, while a visual encoder can supply continuous vectors directly. Image patches are a practical unit because a lone pixel carries little semantic information and raw pixels would make the sequence very long.

Input and output require separate design decisions. A vision encoder can supply enough information to answer a question in text. Image generation also needs an output representation that can be decoded back to pixels. The detail needed depends on the task: recognizing a document is easier than reading its smallest print.

## 2. [4:25](https://www.youtube.com/watch?v=26FtD08ZpOU&t=265s) · CLIP and contrastive supervision

CLIP uses web image–text pairs to learn a shared embedding space. Given $N$ aligned pairs, a vision encoder and a text encoder produce unit vectors $v_i$ and $u_j$. The $N\times N$ similarity matrix has entries $S_{ij}=v_i^\top u_j/\tau$, where $\tau$ is the learned temperature. Row $i$ asks which caption matches image $i$. Column $j$ asks which image matches caption $j$. The diagonal gives the target for both directions.

$$
\mathcal L_{\mathrm{CLIP}}=-\frac{1}{2N}\sum_{i=1}^{N}
\left(\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}}+\log\frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right).
$$

Caption supervision can link visually different images through a shared concept. Image-only augmentation can teach that two crops of the same dog are related, while language can name the category across different dogs. Web captions are noisy and can omit important parts of an image. Off-diagonal pairs are also imperfect negatives because two unrelated records can legitimately describe the same concept. CLIP used 400 million image–text pairs. LAION-5B later used CLIP similarity to filter pairs that could train open models such as OpenCLIP. [CLIP paper](https://arxiv.org/abs/2103.00020), [LAION-5B](https://arxiv.org/abs/2210.08402)

### [12:33](https://www.youtube.com/watch?v=26FtD08ZpOU&t=753s) · Vision patches and pooled representations

A **Vision Transformer (ViT)** splits an image into patches, linearly embeds each flattened RGB patch, adds position information, and contextualizes the resulting sequence with attention. A $336\times336$ image with $14\times14$ patches yields a $24\times24$ grid of 576 patch tokens. CLIP's ViT uses a class token for the global image embedding. Its modified ResNet variant uses attention pooling with a query derived from averaged spatial features. The text tower extracts a global representation from its end-of-text activation. Later VLMs can use the sequence of patch features to retain spatial detail. [CLIP paper](https://arxiv.org/abs/2103.00020)

### [17:18](https://www.youtube.com/watch?v=26FtD08ZpOU&t=1038s) · Zero-shot classification

Put each class name into a text prompt, encode those prompts, then pick the label whose embedding scores highest against the image. The original CLIP paper reported that zero-shot CLIP matched a supervised ResNet-50's ImageNet accuracy. It also found contrastive training more compute-efficient for this classification goal than predicting the exact caption token sequence. Category recognition can benefit from a semantic summary even when the same representation would lose details needed for OCR. [CLIP paper](https://arxiv.org/abs/2103.00020)

## 3. [21:29](https://www.youtube.com/watch?v=26FtD08ZpOU&t=1289s) · SigLIP and distributed training

SigLIP assigns each pair a binary label, $z_{ij}=+1$ for observed matches and $-1$ for off-diagonal pairs. It uses a scaled dot product with a learned bias and a separate logistic loss for each pair.

$$
\mathcal L_{\mathrm{SigLIP}}=-\frac{1}{N}\sum_{i,j}\log\sigma\bigl(z_{ij}(s\,v_i^\top u_j+b)\bigr).
$$

CLIP's softmax denominators couple every candidate in a row or column. SigLIP's pairwise losses can be accumulated a block at a time. Each device encodes its local images and captions, scores the local block, and rotates caption embeddings through peer devices to score additional negatives. No global softmax or full similarity matrix is required. The choice and count of negatives still affect the training signal. The paper found the sigmoid loss especially helpful at smaller batches, with diminishing returns beyond roughly 32K pairs. It trained on WebLI, a multilingual image–text collection that also includes OCR supervision. [SigLIP paper](https://arxiv.org/abs/2303.15343)

## 4. [29:03](https://www.youtube.com/watch?v=26FtD08ZpOU&t=1743s) · LLaVA and visual instruction tuning

LLaVA connects a pretrained CLIP ViT to Vicuna with a learned linear projection. Each selected image feature is mapped to the decoder's embedding dimension and fed alongside text embeddings. The projected vectors give the decoder visual context for generating answer tokens. They can carry information that has no single corresponding word or subword.

1. **Feature alignment.** Freeze the vision encoder and the decoder. Train the projector through the decoder's captioning loss so the frozen decoder can use the image features.
2. **Visual instruction tuning.** Keep the vision encoder frozen and train the projector and decoder on image-grounded instructions. The authors prompted GPT-4 with COCO captions and object locations to generate about 158K examples of conversations, detailed descriptions, and reasoning questions.

The alignment stage teaches an existing language model to use the visual representations. Instruction tuning teaches it how to respond to those representations in tasks such as visual question answering. [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)

### [35:29](https://www.youtube.com/watch?v=26FtD08ZpOU&t=2129s) · LLaVA-OneVision and visual token budgets

OneVision keeps the encoder–projector–decoder design and uses SigLIP, a two-layer MLP, and Qwen2. **AnyRes** pairs a low-resolution overview with higher-resolution tiles that the fixed-size encoder processes individually. The overview preserves layout and the tiles preserve small features such as letters in a document. Interpolation can reduce an oversized feature grid before it goes into the LLM.

| Input | How OneVision spends visual tokens |
| --- | --- |
| Single image | Encode a global thumbnail and local tiles, using grids of up to nine tiles in the lecture's example. |
| Multiple images | Use the base resolution for each image so the total stays manageable. |
| Video | Sample up to 32 frames and pool each frame to 196 tokens, giving up to 6,272 frame tokens. |

Training proceeds from projector alignment to high-quality knowledge data and then downstream instruction data. The mixture contains tasks such as OCR, chart and table questions, image comparisons, and video QA. Some capabilities transfer across settings. A model trained on OCR for single images and relational reasoning for multiple images can discuss a sequence of screenshots. Visual prompts learned on individual images can also transfer to identifying a marked player across video frames. [LLaVA-OneVision](https://arxiv.org/abs/2408.03326)

## 5. [46:06](https://www.youtube.com/watch?v=26FtD08ZpOU&t=2766s) · Qwen-VL, Qwen2-VL, and Qwen3-VL

**Qwen-VL** uses an OpenCLIP encoder and a cross-attention adapter with 2D positions. The adapter resamples vision features to a fixed 256-token sequence. Image, reference, and box markers let the decoder ground textual descriptions in image regions and output coordinates as text. Training first updates the vision encoder and adapter with the LLM frozen on large-scale image–text data. It then trains the full model on higher-quality multitask data and freezes the vision encoder again for instruction tuning. [Qwen-VL](https://arxiv.org/abs/2308.12966)

### [49:16](https://www.youtube.com/watch?v=26FtD08ZpOU&t=2956s) · Qwen2-VL introduces dynamic resolution and M-RoPE

The encoder produces a variable number of tokens based on image resolution. An MLP merges features from each $2\times2$ block of neighboring patches so the LLM receives roughly one quarter as many spatial tokens. A small equation can fit into a short visual sequence, while a large document can keep enough detail for OCR. Videos use sampled frames within a visual token budget. [Qwen2-VL](https://arxiv.org/abs/2409.12191)

**Multimodal RoPE** assigns each token three position coordinates and applies rotary embeddings to corresponding groups of query and key channels. A video token gets a time, row, and column coordinate, an image token shares a fixed time coordinate with the rest of its image, and text uses the same scalar position on all three axes. The attention score can therefore depend on relative spatial and temporal offsets as well as the token features. [Qwen2-VL](https://arxiv.org/abs/2409.12191)

### [52:50](https://www.youtube.com/watch?v=26FtD08ZpOU&t=3170s) · Qwen3-VL refines positions, fusion, and long context

- **Interleaved M-RoPE.** Allocate rotary frequencies across the three axes in an interleaved pattern, giving each axis access to a broader range of frequencies than the previous contiguous assignment.
- **Explicit timestamps.** Put timestamp text before video frame groups to give the decoder an explicit reference for questions about when something happens.
- **DeepStack.** Project features from intermediate vision layers and add them to the residual stream at the corresponding visual positions in early LLM layers. This gives the decoder access to multiple levels of visual features without lengthening the input sequence.
- **Training.** Initialize the visual tower from SigLIP 2 and use a Qwen3 decoder. After adapter alignment, progressively train at 8K, 32K, and 256K context lengths. Post-training uses SFT, distillation, and RL. The report describes square-root loss reweighting to balance text and multimodal supervision between uniform per-token and uniform per-example weighting. [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)

### [1:00:41](https://www.youtube.com/watch?v=26FtD08ZpOU&t=3641s) · Systems implications

Video introduces storage, loading, and frame-decoding costs in addition to encoder compute and long LLM contexts. Load and preprocess asynchronously so the accelerator can keep training. Context occupancy and loss weight are separate controls. A video can occupy many input tokens even when loss is computed on the generated text. Frame sampling, feature pooling, and sequence packing address compute, while mixture weights and loss reduction determine how much the examples influence training.

## 6. [1:07:32](https://www.youtube.com/watch?v=26FtD08ZpOU&t=4052s) · Chameleon and discrete image generation

Chameleon puts text subwords and discrete image codes into a shared vocabulary. A transformer learns next-token prediction over interleaved sequences. Image codes can appear in the context for captioning or appear in generated output for image synthesis. Image and text segments can alternate in the same response.

### [1:09:20](https://www.youtube.com/watch?v=26FtD08ZpOU&t=4160s) · Vector quantization

A VQ-style image tokenizer encodes an image into a grid of continuous latent vectors. At each grid position, it selects the nearest learned codebook vector and emits that vector's ID. The image decoder looks up the selected vectors and reconstructs the image. Reconstruction trains the system to retain useful detail, while training through the discrete selection requires a gradient approximation such as the straight-through estimator. Chameleon maps a $512\times512$ image to 1,024 IDs drawn from 8,192 image codes. [VQ-VAE](https://arxiv.org/abs/1711.00937), [Chameleon](https://arxiv.org/abs/2405.09818)

### [1:12:09](https://www.youtube.com/watch?v=26FtD08ZpOU&t=4329s) · Mixed-modal training and detail loss

Text and image codes share an objective but have different statistics. Fine visual variation can make an exact next code hard to predict. Chameleon reported norm growth and instability during mixed-modal training. Query and key normalization and a z-loss on the log softmax normalizer helped stabilize training. Quantization also limits which details the decoder can reconstruct. If small text disappears in the image tokenizer's reconstruction, the downstream transformer cannot reliably recover it for OCR. [Chameleon](https://arxiv.org/abs/2405.09818)

## [1:14:43](https://www.youtube.com/watch?v=26FtD08ZpOU&t=4483s) · Understanding and generation have different requirements

Classification can work from a compact semantic embedding. OCR, spatial grounding, and image reconstruction need more local information. Continuous patch embeddings let a text decoder use detailed visual input, while discrete image codes make image generation possible through the same autoregressive objective. A separate diffusion decoder is another route to image output. For long video, choose resolution, frame rate, context length, and training weights together so near-duplicate frames do not consume the budget needed for useful evidence.
