I tried several ways to improve a 0.5B model on grade-school math. The result that surprised me: supervised fine-tuning made it worse.

Starting with Qwen2.5-0.5B-Instruct, I compared SFT with direct reinforcement learning methods on the full GSM8K test set (1,319 questions, greedy decoding, exact numeric answers).

My results:

Base: 42.08%
SFT (LoRA): 32.30%
GRPO: 45.03%
Dr. GRPO: 46.02% at step 200

Dr. GRPO was the best checkpoint I observed: +3.94 percentage points over the starting model. By step 250 it had slipped to 44.66%, which made the checkpoint evaluation as interesting as the peak score.

The paper “Understanding R1-Zero-Like Training: A Critical Perspective” motivated my Dr. GRPO experiment. Its authors identify a length-related bias in GRPO and propose a revised objective. My small-model GSM8K result is a separate experiment; it does not establish that the same mechanism caused the gain here.

The lesson I’m taking away: measure held-out performance throughout training. A better training reward or a later checkpoint isn’t necessarily a better model.

Paper: https://arxiv.org/abs/2503.20783

#LLM #ReinforcementLearning #GRPO #MachineLearning
