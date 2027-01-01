# Top-k RNN: a recurrent model whose state lives in a top-k-shaped latent space

Status: idea, ACKed on 2027-01-01. Open points are listed below; defaults are marked *[default]* and can be changed.

## Motivation

lpap did not pan out, but it showed how strong the top-k autoencoder approach is. The goal here is to explore the top-k architecture further: find a good latent space and use it as the working memory of an RNN-like model.

## Data

- 64×64 grayscale images, each split into 16 tiles of 16×16 pixels.
- Tiles are ordered along a 4×4 Hilbert curve, so consecutive tiles stay next to each other in the image. Each image becomes a sequence of 16 tokens `x_1 … x_16`.

## Model

- An encoder maps each tile `x_t` to two d-dimensional vectors: a proration vector `w_t ∈ [0,1]^d` and an update vector `u_t`.
- The recurrent state `s_t ∈ R^d` is **dense with a fixed dimension d**, independent of any k. It moves toward the update by the prorated amount:

  `s_t = (1 − w_t) ⊙ s_{t−1} + w_t ⊙ u_t`

- A decoder reads a state and predicts the next tile `x̂_{t+1}`.

## Training

- At each step, the decoder gets several versions of `s_t`: its top-k truncations for a few values of k (for example 128, 256, 512) plus the full state ("lossless"). Each version gets its own next-tile loss, and all the losses are summed in parallel, as in lpap_v2.
- The truncated versions are **side branches only**: they are decoded and scored, but the recurrence always carries the full dense `s_t`.
- The top-k losses exist only to shape the geometry of the latent space. They push the most useful information into the largest coordinates, so the space ends up ordered by importance. They do not define the dimension of `s_t`.
- The objective is next-tile prediction, not reconstruction of the current tile.

## Inference

- No truncation: the RNN reads tiles 1–15 with the full state and decodes `s_15` to inpaint tile 16 as well as possible.

## Goal

Show that a top-k-shaped latent space is a good working memory for a recurrent model, not just a good compression code. As a side result, measure how quality degrades when only k coordinates of the state are kept.

## Open points

1. **Frozen vs joint training.** *[default: joint]* The state is the AE latent, so the encoder, the recurrence and the decoder train together.
2. **Loss type.** *[default: pixel L2 as a first baseline]* Then try something less blurry, such as a per-pixel likelihood or a perceptual loss, because L2 inpainting tends toward a smooth average.
3. **Loss on every step vs only the last.** *[default: every step]* Predict tile t+1 for t = 1…15, giving 15 signals per image. Tile 16 is the evaluation.
4. **Do `w_t` and `u_t` depend only on `x_t`?** *[default: yes]* That allows a fast parallel scan (minGRU or Mamba style). Letting them depend on `s_{t−1}` adds expressiveness but makes the computation strictly sequential.
5. **Dataset and baselines.** *[default: grayscale CelebA or downscaled ImageNet at 64×64]* Use random flips or rotations so tile 16 is not always the same corner. Baselines: copy the neighboring tile, a GRU, and a small transformer over the 15 tiles.
