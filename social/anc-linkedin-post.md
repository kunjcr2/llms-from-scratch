I’ve been working through adversarial neural cryptography (ANC), and the setup is too interesting not to share.

Imagine three neural networks:

Alice turns a message and a shared key into ciphertext. Bob receives the ciphertext and the same key, then tries to recover the message. Eve sees the ciphertext but not the key and tries to recover the message anyway.

Alice and Bob train to communicate while making Eve’s job harder. But there’s a catch: doing poorly against the Eve used during training doesn’t tell us how a new Eve will do.

The paper I’m recreating asks an even sharper question: what does Eve actually get to observe? In the published 16-bit experiments, an independently trained Eve made an average of 0.347 wrong bits when given the model’s continuous output, versus 7.379 wrong bits after that output was sign-quantized.

That gap is a reminder that an attack result depends on the representation and evaluation protocol. And near-chance recovery of the quantized bits is still not a proof of cryptographic security.

I’m enjoying how this project turns a neat neural-network demo into a much harder question about what we actually measured.

Paper: https://doi.org/10.3389/fcomp.2026.2001537

#MachineLearning #Cybersecurity #ResearchReproduction
