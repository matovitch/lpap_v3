# Glossary (`lpap_v3` terminology contract)

Goal: one name per concept, unambiguous without context, used in code and
docs. Foundational contracts live in [`FOUNDATION.md`](FOUNDATION.md) and the
v3 architecture spec in [`DESIGN.md`](DESIGN.md); where `v3` changes symbol
letters from `lpap_v2` (`x` for raw signal, `e` for energy), the mapping is
noted explicitly.

## Signals and spaces

| Term | Meaning | Status |
| --- | --- | --- |
| **signal** `x` | raw input vector `ℝ^{B×N}` (`N = 1024`; images, embeddings, etc.). Called `I` (image) in `lpap_v2` | v3 (`I` in v2) |
| **energy** `e`, `e_C` | `N`-dim latent fed into LPAP (`ℝ^{B×N}`), left free (unanchored). Called `x` in `FOUNDATION.md`. Prefix energies in Phase 2 are `e_128, e_256, e_512, e_ll` | v3 (`x` in v2) |
| **decoded energy** `ê` | energy rebuilt from one pair's code via scatter (`ℝ^{B×N}`) | v2 / v3 |
| **reconstructed signal** `x̂`, `x̂_{C,C'}` | signal reconstructed by `restorer_C → renderer` (or `renderer` alone for lossless) | v3 (`Î` in v2) |
| **tokens** | `e[..., G] ∈ ℝ^{B×C×P}`, energy folded by the lane table `G` | v2 / v3 |
| **code** | per bucket: signed amplitude `a_b` and dib `d_b` | v2 / v3 |
| **pair** `r` (`C`) | `(C, k_max, seed)`; one compression level (`c128_k16` … `lossless`). Subscripts use pair name `C ∈ {128, 256, 512, ll}` | v2 / v3 |
| **tier** | informal synonym for a pair's compression level `C`; prefer **pair** in code | v3 |
| **bit-matched width** `C_eff` | PCA prefix width matching pair `C`'s 16-bit LPAP bit budget: `C_eff ≈ C · (16 + H(dib))/16` → `148 / 296 / 584` (and `1024` for `ll`) | v3 |
| **rung slice** `z_C` | disjoint PCA coordinate slice normalized by its train-split scalar RMS (`rms_C`): `z_128 = z[:148]/rms_128`, `z_256 = z[148:296]/rms_256`, `z_512 = z[296:584]/rms_512`, `z_ll = z[584:1024]/rms_ll` | v3 |
| **per-slice RMS** `rms_C` | scalar `sqrt(mean(slice^2))` fit once on the training split per slice so all 4 lifters see unit-RMS inputs while preserving intra-slice variance ordering | v3 |
| **teacher target** `x_C*` | frozen PCA signal reconstruction built from raw unnormalized `z`: `μ + U[:, :C_eff] z[:C_eff]` (and raw `x` for `ll`) | v3 |

## Modules

| Term | Meaning | Status |
| --- | --- | --- |
| **energizer** | Phase 3 direct Pre-Norm ResMLP (6 blks): raw signal `x` → energy `e` (`1024 → 1024`, identity skip, layout-agnostic). Replaces v2 `flow` / encoder | v3 |
| **renderer** | shared direct Pre-Norm ResMLP (4 blks): restored energy → signal `x̂` (`1024 → 1024`, identity skip, layout-agnostic) | v3 |
| **LPAP** | exact compression operator per pair, no params (`lpap_triton`) | v2 / v3 |
| **surrogate** (`SoftLPAPSurrogate`) | per lossy pair parameter-free differentiable relaxation of exact LPAP (`k_max` soft displacement rolls in fp32 with `(tau, grad_scale)`): tokens `e[..., G]` → local-class log-probs for LPAP backward STE | v3 (replaced v2 Transformer) |
| **frontend** | per lossy pair, no params: LPAP outputs → `(a, d)` | v2 / v3 |
| **resolver** | per lossy pair LPAP-ring Transformer (8L/256d, raw amplitudes, no bucket pos emb): code → probe logits. Renamed from `decoder` in v2 | v3 (renamed) |
| **restorer** | per lossy pair tapered direct Pre-Norm ResMLP (`3/2/1` blks, identity skip): scattered decoded energy `ê` → restored energy before shared `renderer` | v3 |
| **ladder** | Phase 1 frozen teacher: exact PCA with bit-matched widths `C_eff` (`148 / 296 / 584`) | v3 |
| **lifter** (`lift_128`, `delta_C`) | per-rung module in the tapered additive stack (`4/3/2/1` blks) building `e_ll = lift_128(z_128) + Σ delta_C(z_C)`. `delta_C` ends with `LN → Linear₀` (exact `0` at step 0) | v3 |

With these, bare "encoder", "decoder" and "autoencoder" are avoided.

## Training constructs

| Term | Meaning | Status |
| --- | --- | --- |
| **pair bundle** | per-pair modules `{G, surrogate, resolver, restorer}` owned by one lossy pair (`lpap_v2` had `{G, surrogate, decoder}`) | v2 / v3 |
| **lifter stack** | Phase 2 additive energy construction `e_ll = e_128 + Δ_256 + Δ_512 + Δ_ll`, evaluated across all 10 upper-triangular `(C, C')` passes (`C' ≥ C`) | v3 |

## Deprecated / dropped terms (historical reference only)

| Term | Why dropped | Origin |
| --- | --- | --- |
| **flow** `v_θ` | 4-step 1D-Hilbert ODE velocity field replaced by 1-pass layout-agnostic ResMLPs | `lpap_v2` |
| **judge** | frozen-encoder latent loss replaced by direct signal-space `MSE(x̂_C, x_C*)` (closes null-space blind spot) | early v3 draft |
| **spread** | auxiliary energy-spread regularizer replaced by disjoint slices + upper-triangular prefix supervision | early v3 draft |
| **whitening** | per-coordinate PCA whitening discarded in favor of per-slice scalar RMS (preserves intra-slice variance ordering) | early v3 draft |
