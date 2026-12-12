# Glossary (`lpap_v3` terminology contract)

Goal: one name per concept, unambiguous without context, used in code and
docs. Foundational contracts live in [`FOUNDATION.md`](FOUNDATION.md).

## Signals and spaces

| Term | Meaning |
| --- | --- |
| **signal** `x` | raw input vector `ℝ^{B×N}` (`N = 1024`; images, embeddings, etc.) |
| **energy** `e` | `N`-dim unconstrained latent produced by `energizer` and fed into LPAP (`ℝ^{B×N}`) |
| **decoded energy** `ê` | energy rebuilt from one pair's code via soft scatter (`ℝ^{B×N}`) |
| **reconstructed signal** `x̂_C` | signal reconstructed by `restorer_C → renderer` (or `renderer` alone for lossless) |
| **tokens** | `e[..., G] ∈ ℝ^{B×C×P}`, energy folded by the lane table `G` |
| **code** | per bucket: signed amplitude `a_b` and displacement `d_b` (DIB) |
| **pair** (`C`) | `(C, k_max, seed)`; one compression level (`c128_k16`, `c256_k24`, `c512_k32`, `lossless`) |
| **effective rate** `C_eff` | equivalent 16-bit scalar count for pair `C`: `C · (16 + H(dib)) / 16` |

## Modules

| Term | Meaning |
| --- | --- |
| **energizer** | Pre-Norm ResMLP (6 blks, projected orthogonal init): raw signal `x` → energy `e` (`1024 → 1024`, layout-agnostic) |
| **renderer** | shared Pre-Norm ResMLP (4 blks, matched orthogonal inverse init): restored energy → signal `x̂` (`1024 → 1024`, layout-agnostic) |
| **LPAP** | exact Robin Hood compression operator per pair, no params (`lpap_triton`) |
| **surrogate** (`SoftLPAPSurrogate`) | per lossy pair parameter-free differentiable relaxation of exact LPAP (`k_max` soft displacement rolls in fp32 with per-pair `tau` + shared `grad_scale`): tokens `e[..., G]` → local-class log-probs for LPAP backward STE |
| **frontend** | per lossy pair, no params: exact LPAP forward + SoftLPAPSurrogate backward STE → `(a, w)` |
| **resolver** | per lossy pair Reverse-Cascade Bayesian probe inference (eviction-ceiling prior + 4L/128d bucket Transformer + `PerLaneProbeHead` + Slack-0 Sinkhorn): code `(a, w)` → probe log-probs |
| **restorer** | per lossy pair tapered Pre-Norm ResMLP (`3/2/1` blks, identity skip): scattered decoded energy `ê` → restored energy before shared `renderer` |

With these, bare "encoder", "decoder" and "autoencoder" are avoided.

## Deprecated / archived terms (historical reference only)

| Term | Why archived | Where |
| --- | --- | --- |
| **Phase 1 / 2 / 3a / 3b**, **PCA ladder**, **LifterStack** | Superseded by single-stage scratch training (`lpap.train`) with `SoftLPAPSurrogate` + matched orthogonal init | branch `archive/phased-pipeline` |
| **flow** `v_θ` | 4-step 1D-Hilbert ODE velocity field replaced by 1-pass layout-agnostic ResMLPs | `lpap_v2` |
