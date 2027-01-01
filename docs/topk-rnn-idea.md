# Top-k RNN: a recurrent model whose state lives in a top-k-shaped latent space

Status: idea, ACKed on 2027-01-01. Open points are listed below; defaults are marked *[default]* and can be changed.

## Motivation

lpap did not pan out, but it showed how strong the top-k autoencoder approach is. The goal here is to explore the top-k architecture further: find a good latent space and use it as the working memory of an RNN-like model.

## Data

- 64×64 grayscale images, each split into 16 tiles of 16×16 pixels.
- Tiles are ordered along a 4×4 Hilbert curve, so consecutive tiles stay next to each other in the image. Each image becomes a sequence of 16 tokens `x_1 … x_16`.
- Inside each tile, the 256 pixels are flattened along a 16×16 Hilbert curve into a 1D vector.
- The architecture is signal agnostic: MLPs only, no convolutions, no image or 2D prior. Every tile is just a 256-dim vector. (For an MLP the within-tile Hilbert order is only a storage convention; the between-tile Hilbert order matters because it sets which neighbors the RNN has seen.)

## Model

- An update function maps the current tile `x_t`, its Hilbert position `t` and the previous state `s_{t−1}` to two d-dimensional vectors: an **eraser** `e_t ∈ [0,1]^d` (sigmoid) and a **writing vector** `v_t`.
- The recurrent state `s_t ∈ R^d` is **dense with a fixed dimension d**, independent of any k. The eraser decays the old state and the writing vector is added without weighting:

  `s_t = (1 − e_t) ⊙ s_{t−1} + v_t`

  (This replaces the earlier convex blend `(1 − w_t) ⊙ s_{t−1} + w_t ⊙ u_t`, so erasing and writing are decoupled, as in LSTM forget/input gates or Mamba/RetNet decay.)
- Eraser bias initialized so `e_t` starts around 0.1–0.2. No tanh on `v_t`: with at most 15 steps, RMS normalization before the decoder and LayerNorm in the update MLP, growth is harmless; add a bound only if training is unstable.
- Normalization: the state is divided by its RMS (one scalar per sample) before the top-k branches and the decoder; the recurrence carries the raw state. This replaces the scale control that lpap_v3 got from its volume-preserving reversible transform. A per-sample scalar does not change which coordinates top-k selects.
- The initial state `s_0` is zeros.
- Because `e_t` and `v_t` depend on `s_{t−1}`, this is a true gated RNN (LSTM-like), trained with backpropagation through time. No parallel scan. With at most 15 steps, full BPTT is cheap, so no truncation.
- A decoder reads a state and predicts the next tile `x̂_{t+1}`.
- No reversible / invertible design: the lpap trick of an exactly invertible lossless branch (error 0) no longer applies, because the target (the next tile) is not determined by the past and the tile (256) and state (1024) sizes differ.
- The top-k acts as a bottleneck only. This is not an autoencoder in the reconstruction sense, and there is no loss on reconstructing the current tile.

## Training

- At each step, the decoder gets several versions of `s_t`: its top-k truncations for k = 128, 256, 512 plus the full state ("lossless"). Each version gets its own next-tile loss, and all the losses are summed in parallel, as in lpap_v2.
- The truncated versions are **side branches only**: they are decoded and scored, but the recurrence always carries the full dense `s_t`.
- The top-k losses exist only to shape the geometry of the latent space. They push the most useful information into the largest coordinates, so the space ends up ordered by importance. They do not define the dimension of `s_t`.
- The objective is next-tile prediction, not reconstruction of the current tile.
- Training is joint: encoder, recurrence and decoder are trained together end to end.
- Loss: pixel L2 to start.
- The lossless branch stays the top of the ordering, but its loss is no longer 0: it measures how much of the next tile is predictable. The gap between each k and lossless measures what each truncation costs.
- Every prefix counts: a prefix of length t predicts tile t+1, for t = 1…15. Tile 16 is simply the longest prefix and serves as the evaluation (PSNR).
- Prefix lengths are sampled per example. Start with a uniform distribution. A curriculum that shifts the length distribution from short to long prefixes during training is an option if uniform struggles.

## Inference

- No truncation: the RNN reads tiles 1–15 with the full state and decodes `s_15` to inpaint tile 16 as well as possible.

## Goal

Show that a top-k-shaped latent space is a good working memory for a recurrent model, not just a good compression code. As a side result, measure how quality degrades when only k coordinates of the state are kept.

## Data plan

- Downsampled ImageNet 64×64, full dataset from the start: [benjamin-paine/imagenet-1k-64x64](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-64x64) (about 1.28M training images, about 1.9 GB of compressed parquet). Decoded to grayscale uint8, the training set is about 1.28M × 4096 B ≈ 5.2 GB.
- Convert to grayscale and preprocess once into a compact array format (details to be decided).
- No augmentation for now: the dataset is diverse and every prefix is trained, not only tile 16.
- Baselines: copy the neighboring tile, a GRU, a small transformer over the prefix.

## Monitoring

- Dead latents: log the share of coordinates that never enter the top-128 / top-512 over a batch. Some coordinates being selected much more often than others is expected and acceptable (a side effect of the top-k losses on the state); act only if many coordinates are never used. The lossless branch already gives gradient to all coordinates.

## Decisions (2027-01-01)

1. Joint training, no reconstruction loss.
2. L2 loss first.
3. Loss on every prefix (next-tile prediction).
4. `e_t`, `v_t` are functions of the state and the tile, trained with full BPTT; zero initial state; uniform prefix lengths first, curriculum later if needed.
5. Full downsampled ImageNet 64×64, grayscale, no augmentation for now.
6. Tiles are 1D Hilbert-ordered vectors of 256 pixels; the architecture is signal agnostic (MLPs only, no 2D prior).
7. d = 1024, with the same top-k pairs as before: k = 128, 256, 512 and lossless.
8. Update rule: eraser + unweighted writing vector, `s_t = (1 − e_t) ⊙ s_{t−1} + v_t`, no tanh on `v_t`, and RMS normalization of the state before top-k and decoder.
9. Drop the reversible design; the lossless branch loss is not expected to reach 0.
10. No fix for uneven coordinate usage for now; only monitor dead latents.

## Still open

- Data preparation format and pipeline.
- Whether to feed the Hilbert position t explicitly (suggested: yes).
