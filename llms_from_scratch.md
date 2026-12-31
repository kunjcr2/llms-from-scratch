# LLMs from Scratch

Architecture implementations across the repository, with paths relative to the repository root.

| # | Architecture | Implementation path | Description |
| --- | --- | --- | --- |
| 1 | GPT-2–style Transformer (124M) | [llms/gpt/3_architecture/gpt_architecture.ipynb](llms/gpt/3_architecture/gpt_architecture.ipynb) | A decoder-only language model with learned position embeddings and causal self-attention. |
| 2 | GPT-style Transformer (155M) | [projects/gpt_155m/llm_155m.ipynb](projects/gpt_155m/llm_155m.ipynb) | A 155M-parameter GPT configuration for next-token prediction. |
| 3 | GPT-style Transformer (211M) | [projects/gpt_211m/llm_211m.ipynb](projects/gpt_211m/llm_211m.ipynb) | A 211M-parameter GPT configuration for next-token prediction. |
| 4 | DeepSeek-style Transformer | [llms/deepseek/code/deepseek_complete.ipynb](llms/deepseek/code/deepseek_complete.ipynb) | A decoder-only model that combines multi-head latent attention with sparse expert routing. |
| 5 | Mamba | [llms/mamba/mamba.py](llms/mamba/mamba.py), [llms/mamba/mamba.ipynb](llms/mamba/mamba.ipynb) | A language model that processes sequences with input-dependent state-space updates. |
| 6 | Qwen3-VL–style Transformer | [llms/qwen_3_vl.py](llms/qwen_3_vl.py) | A multimodal model that feeds vision features into a mixture-of-experts text decoder. |
| 7 | Qwen3.5–style hybrid Transformer | [llms/qwen_3_5.py](llms/qwen_3_5.py) | A multimodal mixture-of-experts model that combines Gated DeltaNet layers with gated full attention. |
| 8 | GatorGPT | [projects/gator_gpt/src/gator_gpt.py](projects/gator_gpt/src/gator_gpt.py) | A causal language model with grouped-query attention, rotary embeddings, and SwiGLU feed-forward layers. |
| 9 | MedAssistGPT | [projects/med_assist_gpt/med_assist_gpt.py](projects/med_assist_gpt/med_assist_gpt.py), [projects/med_assist_gpt/med_assist_gpt.ipynb](projects/med_assist_gpt/med_assist_gpt.ipynb) | A 401M-parameter causal Transformer pretrained on PubMed abstracts. |
| 10 | Tiny causal Transformer | [projects/simple_ml/tiny_transformer.py](projects/simple_ml/tiny_transformer.py) | A single Transformer block with causal multi-head attention and a residual feed-forward layer. |
| 11 | Transformer encoder | [foundations/pytorch/04_nlp_transformers_llms/03_transformer_architecture.ipynb](foundations/pytorch/04_nlp_transformers_llms/03_transformer_architecture.ipynb) | Stacked self-attention and feed-forward blocks encode a sequence into contextual representations. |
| 12 | Transformer pointer network | [projects/neural_sort/model/model.py](projects/neural_sort/model/model.py), [projects/neural_sort/neural_sort.ipynb](projects/neural_sort/neural_sort.ipynb) | A Transformer encoder and pointer decoder sort a sequence by predicting input indices in order. |
| 13 | Tiny Vision Transformer | [computer_vision/code/tiny_vit.py](computer_vision/code/tiny_vit.py), [computer_vision/code/vit_demo.ipynb](computer_vision/code/vit_demo.ipynb) | A compact image classifier that applies Transformer blocks to image patch tokens. |
| 14 | Swin Transformer | [computer_vision/code/swin_transformers.py](computer_vision/code/swin_transformers.py) | A hierarchical vision Transformer that alternates regular and shifted attention windows. |
| 15 | TimeSformer | [computer_vision/code/timesformer.py](computer_vision/code/timesformer.py) | A video Transformer that applies separate temporal and spatial attention to frame patches. |
| 16 | DETR | [computer_vision/code/detection_transformer.py](computer_vision/code/detection_transformer.py) | A ResNet-50 backbone and Transformer use learned object queries to predict classes and bounding boxes. |
| 17 | Segment Anything Model (SAM) | [computer_vision/code/segment_anything_model.py](computer_vision/code/segment_anything_model.py) | An image encoder, prompt encoder, and mask decoder work together to segment prompted objects. |
| 18 | CLIP-style dual encoder | [computer_vision/code/clip.py](computer_vision/code/clip.py) | Vision and text Transformers map paired inputs into a shared embedding space with a contrastive objective. |
| 19 | CNN–text dual encoder | [computer_vision/code/vision_language_models.py](computer_vision/code/vision_language_models.py) | Separate image and text encoders project both modalities into a shared space for similarity comparisons. |
| 20 | Contrastive encoder with projection head | [computer_vision/code/contrastive_learning.py](computer_vision/code/contrastive_learning.py) | An MLP encoder and projection head map paired examples into an embedding space for contrastive learning. |
| 21 | Flamingo-style model | [computer_vision/code/flamingo.py](computer_vision/code/flamingo.py) | A Perceiver resampler compresses vision features, and gated cross-attention feeds them into a language model. |
| 22 | DDPM with a U-Net | [computer_vision/code/ddpm.py](computer_vision/code/ddpm.py) | A timestep-conditioned U-Net predicts the noise added to an image during diffusion. |
| 23 | Deep convolutional GAN (DCGAN) | [projects/gan/gan.py](projects/gan/gan.py) | A transposed-convolution generator learns to synthesize images against a convolutional discriminator. |
| 24 | Residual CNN for CIFAR-10 | [foundations/pytorch/02_deep_learning/project_image_classifier.ipynb](foundations/pytorch/02_deep_learning/project_image_classifier.ipynb) | A small convolutional classifier uses residual blocks to classify CIFAR-10 images. |
| 25 | CNN for animal classification | [projects/simple_ml/animal_prediction.py](projects/simple_ml/animal_prediction.py) | Three convolutional layers feed a dense head that predicts the animal class. |
| 26 | GoogLeNet bean-leaf classifier | [projects/simple_ml/bean_leaf_classification.py](projects/simple_ml/bean_leaf_classification.py) | A pretrained GoogLeNet backbone uses a replacement classifier for bean-leaf categories. |
| 27 | ResNet-50 CIFAR-10 classifier | [foundations/pytorch/03_computer_vision/project_fine_tune_resnet.ipynb](foundations/pytorch/03_computer_vision/project_fine_tune_resnet.ipynb) | A ResNet-50 backbone is adapted to CIFAR-10, with a projection head for the contrastive training stage. |
| 28 | R3D-18 video classifier | [computer_vision/code/r3d18_ucf101_video_classification.ipynb](computer_vision/code/r3d18_ucf101_video_classification.ipynb) | A 3D residual network is trained from scratch with a custom head for UCF101 action labels. |
| 29 | 1D waveform CNN | [audio_encoders/train_simple_audio_classifier.ipynb](audio_encoders/train_simple_audio_classifier.ipynb) | One-dimensional convolutions classify speech commands directly from audio waveforms. |
| 30 | 2D spectrogram CNN | [projects/simple_ml/audio_classification.py](projects/simple_ml/audio_classification.py) | Two-dimensional convolutions extract time-frequency features for audio classification. |
| 31 | Fully connected autoencoder | [docs/machine_learning/autoencoders/autoencoders.py](docs/machine_learning/autoencoders/autoencoders.py#L23), [docs/machine_learning/autoencoders/autoencoder.ipynb](docs/machine_learning/autoencoders/autoencoder.ipynb) | Dense encoder and decoder layers compress an input into a fixed latent vector and reconstruct it. |
| 32 | Convolutional autoencoder | [docs/machine_learning/autoencoders/autoencoders.py](docs/machine_learning/autoencoders/autoencoders.py#L66) | A convolutional encoder compresses images, and a decoder reconstructs them from the latent representation. |
| 33 | Variational autoencoder (VAE) | [docs/machine_learning/autoencoders/autoencoders.py](docs/machine_learning/autoencoders/autoencoders.py#L112), [docs/machine_learning/autoencoders/variational_autoencoder.ipynb](docs/machine_learning/autoencoders/variational_autoencoder.ipynb) | The encoder predicts a latent distribution, and the decoder reconstructs inputs from samples drawn from it. |
| 34 | Vanilla RNN | [docs/machine_learning/sequence_models/rnn_scratch.py](docs/machine_learning/sequence_models/rnn_scratch.py), [docs/machine_learning/sequence_models/rnn.py](docs/machine_learning/sequence_models/rnn.py) | A recurrent hidden state carries information across sequence steps for classification or forecasting. |
| 35 | LSTM language model | [docs/machine_learning/sequence_models/lstm_scratch.py](docs/machine_learning/sequence_models/lstm_scratch.py#L159) | An LSTM built from gated recurrent cells predicts the next token. |
| 36 | LSTM sentiment classifier | [docs/machine_learning/sequence_models/lstm.py](docs/machine_learning/sequence_models/lstm.py#L101) | An LSTM encodes a text sequence for a dense sentiment classifier. |
| 37 | Bidirectional LSTM | [foundations/pytorch/02_deep_learning/03_rnns_lstms.ipynb](foundations/pytorch/02_deep_learning/03_rnns_lstms.ipynb) | Forward and backward recurrent passes produce representations with context from both directions. |
| 38 | BERT sarcasm classifier | [projects/simple_ml/sarcasm_classification.py](projects/simple_ml/sarcasm_classification.py#L82) | A pretrained BERT encoder feeds a custom head that predicts whether text is sarcastic. |
| 39 | DeBERTa-v3 reward model | [docs/reinforcement_learning/code/reward_model.py](docs/reinforcement_learning/code/reward_model.py#L75) | A DeBERTa-v3 encoder feeds a scalar head trained on preferred and rejected responses. |
| 40 | Multilayer perceptron (MLP) | [docs/machine_learning/backpropagation.ipynb](docs/machine_learning/backpropagation.ipynb) | Stacked fully connected layers learn nonlinear mappings with backpropagation. |
| 41 | Tabular MLP with categorical embeddings | [foundations/pytorch/05_ml_classical/02_pytorch_for_tabular.ipynb](foundations/pytorch/05_ml_classical/02_pytorch_for_tabular.ipynb) | Learned categorical embeddings and continuous features feed a shared dense prediction network. |
| 42 | Deep Q-network (DQN) | [docs/reinforcement_learning/code/deep_q_network.py](docs/reinforcement_learning/code/deep_q_network.py#L25) | An MLP maps each observed state to an estimated Q-value for every discrete action. |
| 43 | Actor–critic network | [docs/reinforcement_learning/code/ppo_from_scratch.py](docs/reinforcement_learning/code/ppo_from_scratch.py#L23) | Separate MLPs estimate the action policy and the state value for PPO. |
| 44 | Standalone policy MLP | [docs/reinforcement_learning/code/reinforce.py](docs/reinforcement_learning/code/reinforce.py#L19) | A feed-forward policy maps observations to action probabilities for REINFORCE. |
| 45 | State–action value MLP | [docs/reinforcement_learning/code/value_function_approximation.py](docs/reinforcement_learning/code/value_function_approximation.py#L47) | A feed-forward network approximates the value of a state–action pair. |
| 46 | SVD-based recommender | [projects/svd/recommendation.ipynb](projects/svd/recommendation.ipynb), [projects/svd/svd.py](projects/svd/svd.py) | A low-rank decomposition of the user–item matrix estimates scores for recommendations. |

## Toy attention modules

Each module accepts projected queries, keys, and values shaped `(batch, heads, time, channels)` and returns one output per token. Queries and keys share a channel width. Outputs use the value width.

| # | Module | Implementation path | Description |
| --- | --- | --- | --- |
| 47 | Heavily Compressed Attention (HCA) | [llms/toy_attention/hca.py](llms/toy_attention/hca.py) | Attend to recent keys and all older block summaries using causal attention. |
| 48 | Compressed Sparse Attention (CSA) | [llms/toy_attention/csa.py](llms/toy_attention/csa.py) | Attend to recent keys and the top-k matching older block summaries using causal attention. |
| 49 | Linear Attention | [llms/toy_attention/linear_attention.py](llms/toy_attention/linear_attention.py) | Accumulate key-value outer products in causal memory and read with each query. |
| 50 | Delta Attention | [llms/toy_attention/delta_attention.py](llms/toy_attention/delta_attention.py) | Write the value prediction error into causal memory with a learned write rate. |
| 51 | Gated Delta Attention | [llms/toy_attention/gated_delta_attention.py](llms/toy_attention/gated_delta_attention.py) | Decay causal memory with a scalar gate before applying the delta-rule update. |
| 52 | Kimi Delta Attention (KDA) | [llms/toy_attention/kda.py](llms/toy_attention/kda.py) | Decay each key channel independently before applying a delta-rule memory update. |
| 53 | Sparse Attention | [llms/toy_attention/sparse_attention.py](llms/toy_attention/sparse_attention.py) | Sliding-window causal attention scores only the most recent window of keys. |
