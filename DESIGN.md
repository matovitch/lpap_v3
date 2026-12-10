# lpap_v3: progressive compression before the abrupt one

Clean design spec for the `lpap_v3` reboot (also visualized in
[`docs/lpap_v3_architecture.html`](docs/lpap_v3_architecture.html)).
Foundational invariants, gradient routing, and runtime contract:
[`FOUNDATION.md`](FOUNDATION.md). Terminology contract:
[`GLOSSARY.md`](GLOSSARY.md).

## Notation & `FOUNDATION.md` mapping

| v3 symbol | Meaning | `lpap_v2` / `FOUNDATION.md` |
| --- | --- | --- |
| `x ∈ ℝ^{B×N}` | raw input signal (`N = 1024`; images, embeddings, etc.) | `I` (image) |
| `e, e_C ∈ ℝ^{B×N}` | free (unanchored) energy fed into LPAP; tokens are `e[..., G]` | `x` (`x[..., G]`) |
| `ê ∈ ℝ^{B×N}` | scattered decoded energy from one LPAP pair | `x̂` / decoded energy |
| `x̂, x̂_{C,C'} ∈ ℝ^{B×N}` | reconstructed signal after `restorer_C → renderer` | `Î` |
| `C ∈ {128, 256, 512, ll}` | LPAP pair / tier subscript used on modules, prefixes, targets | pair `r` |
| `C_eff ∈ {148, 296, 584, 1024}` | bit-matched PCA prefix width corresponding to pair `C` | — |
| `r_128, r_256, r_512, r_ll` | teacher signal-space base + RMS-normalized image residuals (`N = 1024` dims each) | — |

## Motivation

In `lpap_v2` the signal goes to the energy in one abrupt compression step,
through a 1D-Hilbert `FlowField` (4 Euler steps). The resulting energy geometry
is mostly dictated by the loss and flow dynamics rather than progressive
compression, and S8 (`8.51 / 4.64 / 1.64` MSE ×1e-3 at `c128 / c256 / c512`)
still trails bit-matched PCA (`6.84 / 3.95 / 1.51`).

Empirical check: a 15.4M layout-agnostic ResMLP ladder AE at `148 / 296 / 584`
ties exact PCA (`6.85 / 3.96 / 1.54`), so exact PCA already gives the same
progressive representation in 2 seconds with zero dead dimensions.

`lpap_v3` is a standalone, layout-agnostic, non-flow reboot that uses frozen
exact PCA as a progressive teacher to shape the energy space (Phase 2), then
distills into a single direct `energizer` and fine-tunes end-to-end on raw
signal L2 (Phase 3).

## Pipeline

### Phase 1: exact PCA (frozen teacher)

Fit exact PCA on the training split (layout-agnostic, ~2 seconds, zero dead
dimensions) and freeze it. Let `z = U^T (x - μ) ∈ ℝ^N` be the principal
coordinates ordered by descending variance.

Compute bit-matched rung widths `C_eff` accounting for LPAP's empirical dib
entropy `H(dib) ≈ 2.39 / 2.47 / 2.28` bits/slot (measured on `N(0,1)` inputs)
assuming 16-bit serialized float amplitudes (`fp16` / `bf16` wire format):

    C_eff ≈ C · (16 + H(dib)) / 16   →   147.1 / 295.5 / 585.0

Rounded to multiples of 4/8 for clean tensor-core alignment: **`148 / 296 / 584`**.

> **Bit-budget operating regime (DIBs vs. exact support bitmask):**
> Specifying an arbitrary exact subset of `C` slots out of `N = 1024` (exact
> global Top-`C` with amplitudes in canonical slot order, zero resolver error,
> zero Robin-Hood collisions) costs `log₂ C(N, C)` bits (`≈ 5.44 / 4.31 / 3.23 /
> 1.99` bits/bucket at `C = 64 / 128 / 256 / 512`). Because LPAP's `H(dib)` is
> roughly constant (`~2.1–2.3` bits/bucket across `C`), LPAP beats an exact
> support mask below **`C / N ≈ 38%`** (saving `+3.2 / +2.1 / +1.0` bits/bucket
> at `C = 64 / 128 / 256`), whereas at **`C = 512` (`50%` density)** a plain
> 1024-bit mask (`C_eff = 576.0`, exact Top-512) is strictly cheaper than `1× dib`
> (`~1091 bits → C_eff ≈ 580.2`). Likewise, sending a second DIB vector (`2× dib ≈
> 4.4` bits/bucket) exceeds the exact-mask bound for all `C ≥ 128`.

Each rung `C` of a frozen **progressive teacher** — either Phase 1 exact PCA
(`PCATeacher`, with `x_C* = μ + U[:, :C_eff] z[:C_eff]`, `x_ll* = x`) or a
looped-back frozen Phase 3b codec (`LPAPTeacher`, using its lossy tier
reconstructions `x_C*` and `x_ll* = x`) — defines a uniform signal-space
`(residuals, targets)` contract (`R` tensors of shape `(B, N)`):

- **Teacher targets:** `x_0*, x_1*, …, x_{R-1}* = x` in raw signal space.
- **Signal-space residuals:**
  - Base rung `r_0 = x_0*` (unscaled in signal space so matched-orthogonal
    `lift_0` and `renderer` start at an exact round-trip identity
    `renderer(lift_0(r_0)) = r_0` with matching scale).
  - Refinement rungs `r_k = (x_k* - x_{k-1}*) / delta_rms[k - 1]` for `k ≥ 1`,
    where `delta_rms[k - 1] = sqrt(mean((x_k* - x_{k-1}*)^2))` is a single
    train-split scalar RMS (computed analytically from eigenvalues for PCA, or
    over train batches for a looped-back Phase 3b teacher), putting every delta
    lifter on unit-RMS inputs while preserving exact telescoping
    `r_0 + Σ_{k≥1} r_k · delta_rms[k - 1] = x`.

### Phase 2: additive lifter stack + layout-agnostic LPAP (clean slate)

Build a single `N`-dim energy `e_ll` (`N = 1024`) as a **causally conditioned
additive stack** of tapered, layout-agnostic **lifters** over the teacher's
signal-space base and normalized image residuals (`lift_128` largest →
`delta_ll` simplest):

    e_128 = lift_128(r_128)
    e_256 = e_128 + delta_256([e_128, r_256])
    e_512 = e_256 + delta_512([e_256, r_512])
    e_ll  = e_512 + delta_ll([e_512, r_ll])

Conditioning each `delta_k` on `[e_{k-1}, r_k] ∈ ℝ^{2N}` (with live gradients
through `e_{k-1}` and `zero_output_head=True`) preserves strict causality
(`e_k` depends only on `r_0..r_k`) while letting `delta_k` see which energy
slots are already occupied for each image, and the upper-triangular prefix +
full-stack supervision below prevents higher deltas from clobbering coarser
tiers in *energy space*.

All LPAP backend modules are trained from a **clean slate** (no v2 warm-start),
starting **purely joint from step 0** (keep a short surrogate/resolver warm-up
fallback in mind if early diagnostics show noisy straight-through gradients).
We drop the ODE/flow formulation: `restorer_C`, shared `renderer`, and Phase 3's
`energizer` are **direct Pre-Norm ResMLPs** (1 pass instead of 4 Euler steps).
With no 2D/1D convolutions or positional bias, the entire pipeline is
**layout-agnostic / signal-agnostic** (applicable to images, audio frames, or
LLM token embeddings — note that `Linear` projections and the fixed lane table
`G` remain coordinate-indexed, not strictly permutation-equivariant).

**Deterministic upper-triangular sublosses (10 passes, per-tier equal weight):**
For every tier `C` and every prefix `e_{C'}` with `C' ≥ C`, run `e_{C'}`
through tier `C`'s chain (`surrogate_C → LPAP_C → resolver_C → restorer_C →
shared renderer`; lossless skips LPAP/restorer and goes `e_ll → renderer`) and
grade against `x_C*`:

- `LPAP_128` on `{e_128, e_256, e_512, e_ll}` → mean of 4 losses vs `x_128*` (effective weight `1/16` each)
- `LPAP_256` on `{e_256, e_512, e_ll}` → mean of 3 losses vs `x_256*` (effective weight `1/12` each)
- `LPAP_512` on `{e_512, e_ll}` → mean of 2 losses vs `x_512*` (effective weight `1/8` each)
- `lossless` on `{e_ll}` → 1 loss vs raw `x` (effective weight `1/4`)

**Explicit loss & gradient contract:**

    L_p2 = (1/4) · Σ_{C ∈ {128,256,512,ll}} mean_{C' ≥ C} MSE(x̂_{C,C'}, x_C*)
         + Σ_{C ∈ {128,256,512}} mean_{C' ≥ C} [ λ_s · CE_a2(surrogate_C, e_{C'})
                                               + λ_d · CE_a2(resolver_C, e_{C'}) ]

- Exact `FOUNDATION §2` straight-through gradient routing (carried over from
  `lpap_v2`): exact LPAP forward (`a, d, b_idx` from `lpap_triton`),
  `surrogate_through` and `resolver_through` evaluated with detached parameters
  for the L2 backward path, while `surrogate_ce` and `probe_ce` train
  `surrogate_C` and `resolver_C` on detached inputs/codes.
- CE losses & clipping: `surrogate_ce` and `probe_ce` are unscaled (`1.0×`),
  averaged per tier across prefixes (`÷4`, `÷3`, `÷2`) and **summed** across
  lossy tiers. Because each tier's `surrogate_C` and `resolver_C` have disjoint
  parameters and train on detached inputs — and gradient clipping is applied
  independently per objective group (`rec`, `surr`, `res`) — no `ce_loss_weight`
  equalizer is needed and every tier's CE gradient scale stays invariant to the
  number of lossy tiers. In Phase 3b, optional `enc_res_ce_weight` (default
  `0.0`) adds `enc_res_ce_weight · mean_C probe_ce(res_logits_through_C, code)`
  directly into the Energizer without updating Resolver weights.
- **Explicit departures from `lpap_v2` `FOUNDATION.md`:**
  1. Direct Pre-Norm ResMLPs replace the 4-step 1D-Hilbert `FlowField`.
  2. Energy `e_C` is left **free** (no per-sample mean anchoring).
  3. Fixed `a²`-weighted CE and position-free `resolver` with per-sample
     RMS-normalized amplitudes (matching `surrogate`, insulating `resolver`
     from unconstrained energy scale drift).

**Balanced sizing (RTX 6000 96 GB, `B = 64`, `bf16`):**
All Pre-Norm ResMLPs operate uniformly on `d_model = 1024` with hidden width
`d_ff = 2048` (~4.2M params/block, zero-init residual outputs):
- `restorer_C` (same-space `energy → energy`) uses a direct identity skip
  `x + blocks(x)`, starting at exact identity at step 0.
- `lift_0` (`lift_128`), `energizer`, and `renderer` (cross-space
  `signal ↔ energy`) use learned linear entry/exit projections
  `out_proj(blocks(in_proj(x)))` with orthogonal weights and zero biases —
  removing the fixed `+I` coordinate skip between pixel index `i` and energy
  slot `i`. In Phase 2 (`(lift_0, renderer)`) and Phase 3b `from_scratch`
  (`(energizer, renderer)`), the encoder/decoder pair is initialized via
  `tie_orthogonal_init` (`in_proj=Q₁, out_proj=Q₂` and `in_proj=Q₂ᵀ, out_proj=Q₁ᵀ`)
  so the round-trip starts at exact identity `decoder(encoder(x)) = x` with
  fully delocalized basis slots (~2.1M extra params per projected module).
- `delta_1, …, delta_{R-1}` (`delta_256`, `delta_512`, `delta_ll`) use the same
  `1024 → 1024` residual blocks with `input_proj(2048 → 1024)` and a zero-init
  output head (`LayerNorm → Linear₀(1024 → 1024)`) with no raw skip into `e_C`,
  so every `delta_C` starts at exact `0` at step 0 (`Linear₀` receives nonzero
  gradients immediately on step 0, and from step 1 onward gradients flow through
  the full block stack).
- Tapered lifter stack (~45M total): `lift_128` 4 blks (~16.8M), `delta_256` 3
  blks + `Linear₀` (~13.6M), `delta_512` 2 blks + `Linear₀` (~9.4M), `delta_ll`
  1 blk + `Linear₀` (~5.2M).
- Tapered per-pair `restorer_C` (`3 / 2 / 1` blks = `12.6M / 8.4M / 4.2M`,
  ~25.2M total — heavier for `c128` with 87.5% dropped coords, lighter for
  `c512`), alongside the LPAP-ring Transformers (`surrogate`: 12L/256d ~9.5M
  × 3 = 28.5M, `resolver`: 8L/256d ~6.3M × 3 = 19M).
- Shared `renderer`: 4 blks (~17M).
- Phase 3 `energizer`: 6 blks (~25.2M).
Phase 2 totals ~137M params (~15–25 GB VRAM at `B = 64` including the 9
stacked Transformer passes, leaving ample headroom and fast step times).

Why this replaces the earlier `judge` + `spread` design:
- **No `judge` / Hessian:** supervising `x̂_C` directly against `x_C*`
  eliminates the frozen encoder's null-space blind spot and avoids estimating a
  global Gauss-Newton metric `G_C`.
- **No `spread` loss, no `delta_ll` shortcut:** incremental signal-space
  residuals + deterministic prefix/full-stack supervision force every rung to
  carry its tier's information without higher deltas clobbering coarser LPAP
  codes.

Phase 2 still cannot beat its teacher at reconstruction (it's an autoencoder of
the teacher's progressive ladder), and that's fine: **the goal is a good energy
space, not reconstruction quality.** Once Phase 3b beats its teacher, that
frozen Phase 3b codec can itself be looped back as the Phase 2 teacher
(`LPAPTeacher`) for a subsequent cycle.

### Phase 3: single energizer + raw end-to-end post-training

1. **3a — Distill `energizer`:** freeze the teacher and the Phase 2 lifter stack, and
   train a single 6-block layout-agnostic `energizer(x) → e` on
   `MSE(energizer(x), e_ll)`.
2. **3b — Raw end-to-end fine-tune (~115M params, 4 passes/step):** discard the
   teacher and lifters; initialize `surrogate_C`, `resolver_C`, `restorer_C`, and
   `renderer` from their Phase 2 weights; fine-tune the full system on raw
   signal L2 with equal `1/4` tier weights (`C ∈ {128, 256, 512, ll}`) plus
   `λ_ce · (CE_a2(surrogate_C) + CE_a2(resolver_C))` under the same
   `FOUNDATION §2` routing (exact LPAP forward, `surrogate_C` for backward STE):

       L_p3b = (1/4) · Σ_{C ∈ {128,256,512,ll}} MSE(x̂_C, x)
             + Σ_{C ∈ {128,256,512}} [ λ_s · CE_a2(surrogate_C, e)
                                     + λ_d · CE_a2(resolver_C, e) ]

## First checks (empirical baselines on `valA`)

1024-dim, `×1e-3` MSE (lower is better); `N(0,1)` empirical dib entropy
`H(dib) ≈ 2.39 / 2.47 / 2.28` bits/slot:

| Model | `c128` | `c256` | `c512` | `ll` | Caveat |
| --- | --- | --- | --- | --- | --- |
| S8 LPAP v2 (123.5k record) | `8.51` | `4.64` | `1.64` | `0.15` | LPAP-constrained (1D FlowField; mean `3.733`) |
| Exact PCA at plain `C` (`128/256/512`) | `7.50` | `4.53` | `1.95` | `0` | Unconstrained linear; ignores dib-bit budget |
| **Phase 1 Teacher: Exact PCA at `C_eff` (`148/296/584`)** | `6.84` | `3.95` | `1.51` | `0` | Unconstrained bit-matched ceiling (Phase 2 target) |
| Indep-Dec ResMLP Ladder AE (`148/296/584`, 15.4M) | `6.85` | `3.96` | `1.54` | — | Unconstrained nonlinear; ties exact PCA |
| Layout-agnostic Linear Top-`C` AE (`128/256/512/ll`) | `4.73` | `2.30` | `0.54` | `0.01` | **Oracle reference:** gets exact binary support mask free (not deployable without transmitting mask) |

## Implementation & bring-up notes

- **No single-energizer ablation:** v3 goes straight to the full 10-pass lifter
  stack ("big bang"), **staged for bug-free bring-up** before long GPU runs
  (unit tests on PCA/RMS/shapes/zero-init/gradient routing → 1-batch overfit &
  grad-norm audit → short smoke run inspecting `energy_mean`/`energy_std`,
  `surrogate_weighted_acc`, `probe_weighted_acc`, and per-tier MSEs).
- **Precision contract (fp32 energy producers & LPAP codes; bf16 backend):**
  The energy producers (`LifterStack` in Phase 2/3a and `energizer` in
  Phase 3a/3b) run in **fp32 outside autocast**, and `exact_code`, `frontend`,
  and `decoded_energy` always operate in **fp32**. This guarantees exact parity
  between CUDA training/validation and fp32 inference with zero bf16 rounding
  flips in discrete LPAP bucket selection (at negligible cost relative to the
  LPAP-ring Transformers). Backend modules (`surrogate`, `resolver`, `restorer`,
  `renderer`) run under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with
  fp32 residual accumulation in `ResMLP`. (The 16-bit figure in
  `C_eff ≈ C · (16 + H(dib)) / 16` refers only to serialized wire-format
  amplitudes.)
- **Checkpoint selection (`best.pt`):** Phase 2 selects on `rec/mean` (10-pass
  MSE against PCA targets `x_C*`, matching its goal of separating all progressive
  rungs); Phase 3a selects on downstream `rec_vs_x/mean` (exact-LPAP signal MSE
  through the frozen Phase 2 backend, with `loss/energy_mse` as training loss and
  diagnostic); Phase 3b selects on `rec/mean` (raw signal MSE across all 4 tiers).
- **Diagnostics:** log the usual metrics plus `energy_mean` and `energy_std`
  per prefix `e_C` (since energy is unanchored), and empirical `dib_bits`
  (`H(dib)`) + implied `c_eff` per tier at validation to verify bit-matching on
  the learned energy. Keep a short surrogate/resolver warm-up fallback in mind if
  early Phase 2 runs show noisy STE gradients.
- **Schedules:** finalize Phase 2 / 3a / 3b step counts, LR, and warmup
  schedules once bring-up throughput on RTX 6000 is measured.
