# LPAP v3 — Foundational Contracts & Terminology

This document is the single authority for `lpap_v3` terminology (§0), exact LPAP
math & precision (§1), gradient routing (§2), and runtime/storage contracts (§3).

---

## §0. Terminology

Goal: one name per concept, unambiguous without context, used consistently in
code and docs (bare "encoder", "decoder", and "autoencoder" are avoided).

### Signals and spaces

| Term | Meaning |
| --- | --- |
| **signal** `x` | raw input vector `ℝ^{B×N}` (`N = 1024`; images, embeddings, etc.) |
| **energy** `e` | `N`-dim unconstrained latent produced by `transform(x)` and fed into LPAP (`ℝ^{B×N}`) |
| **decoded energy** `ê` | energy rebuilt from one pair's code via soft scatter (`ℝ^{B×N}`) |
| **reconstructed signal** `x̂_C` | signal reconstructed by `transform.inverse(restorer_C(ê))` (lossless `T⁻¹(T(x)) == x` is exact) |
| **tokens** | `e[..., G] ∈ ℝ^{B×C×P}`, energy folded by the lane table `G` |
| **code** | per bucket: signed amplitude `a_b` and displacement `d_b` (DIB) |
| **pair** (`C`) | `(C, k_max, seed)`; one compression level (`c128_k16`, `c256_k24`, `c512_k32`, `lossless`) |
| **effective rate** `C_eff` | equivalent 16-bit scalar count for pair `C`: `C · (16 + H(dib)) / 16` |

### Modules

| Term | Meaning |
| --- | --- |
| **transform** (`ReversibleTransform`) | `input_offset` (`0.5`) centering + additive coupling blocks + Cayley orthogonal mix (`1024 ↔ 1024`, layout-agnostic, exact inverse `T⁻¹(T(x)) == x`) |
| **LPAP** | exact Robin Hood compression operator per pair, no params (`lpap_triton` / `lpap_tokens_torch`) |
| **surrogate** (`SoftLPAPSurrogate`) | per lossy pair SoftLPAP with learnable positive `tau` (`k_max` soft displacement rolls in fp32 + shared `grad_scale`): tokens → local-class log-probs; `forward_split` isolates STE (`tokens` only) from hard-LPAP CE (`log_tau` only) |
| **frontend** | per lossy pair, no params: exact LPAP forward + SoftLPAPSurrogate backward STE → `(a, w)` |
| **CoordGraph** | learned `N`-coordinate signed/unsigned correlation graph (`adj_u`, `adj_s`, `coord_emb`), optionally shared across all lossy tiers (`share_graph = true`) |
| **resolver** (`Resolver`) | per lossy pair Sudoku-Hybrid probe inference (`mp_before` CoordMP → `layer_count` Self-Masked Transformer blocks → `mp_after` CoordMP + Slack-0 Sinkhorn) using strictly detached rank+sign+DIB features (`∂ℓ/∂a = 0`) and exact Robin Hood eviction-window quiet evidence |
| **restorer** | per lossy pair tapered Pre-Norm ResMLP (blocks per `model.toml`, default `3/2/1`, identity skip): scattered decoded energy `ê` → restored energy before `transform.inverse` |

### Deprecated / archived terms (historical reference only)

| Term | Why archived | Where |
| --- | --- | --- |
| **energizer / renderer** (`resmlp_v1`), **bottleneck** (`topk`, `matryoshka`), **`reversible_v1` Gaussian-prior Resolver** | Replaced by `reversible_v2`: `ReversibleTransform` + uniform LPAP + amplitude-invariant Sudoku-Hybrid `Resolver` | branch `main` |
| **Phase 1 / 2 / 3a / 3b**, **PCA ladder**, **LifterStack** | Superseded by single-stage scratch training (`lpap.train`) with `SoftLPAPSurrogate` | branch `archive/phased-pipeline` |
| **flow** `v_θ` | 4-step 1D-Hilbert ODE velocity field replaced by 1-pass layout-agnostic ResMLPs | `lpap_v2` |

---

## §1. Problem, Notation, and Exact LPAP Invariants

A signal `x ∈ ℝ^N` (`N = 1024`) is mapped to an unconstrained energy vector
`e ∈ ℝ^N` by the layout-agnostic `ReversibleTransform` (`transform`). Each lossy
compression **pair**
`(C, k_max, seed)` divides the `N` coordinates into `C` buckets of `P = N / C`
probes via a fixed permutation `π`:

- **Lane table `G ∈ {0,…,N-1}^{C×P}`:** `G[b, p] = π(b · P + p)`.
- **Tokens `T = e[..., G] ∈ ℝ^{B×C×P}`:** energy folded into buckets × probes.
- **Exact LPAP (`exact_code`):** a parameter-free Robin Hood hashing pass over
  `k_max` displacement rolls (`d ∈ {0, …, k_max - 1}`). At roll `d`, bucket `b`
  inspects the remaining values in lane `(b - d) mod C` and competes by
  `|value|` (lowest probe index breaks ties). Each bucket emits:
  - signed amplitude `a_b = e[i*_b]`,
  - displacement (`dib`) `d*_b ∈ {0, …, k_max - 1}`,
  - probe index `p*_b ∈ {0, …, P - 1}` (not transmitted; predicted by `resolver`),
  - source index `i*_b = G[(b - d*_b) mod C, p*_b]`,
  - local class `c*_b = d*_b · P + p*_b ∈ {0, …, k_max · P - 1}`.
- **Invariants verified by unit tests:**
  1. `a_b == e[i*_b]` for every bucket `b`.
  2. All non-zero emitted sources `i*_b` are distinct (no energy coordinate is emitted twice).
  3. Emitted non-zero amplitudes plus remaining values form an exact multiset partition of `e`.
  4. `0 <= d*_b < k_max` and `c*_b == d*_b · P + p*_b`.
  5. For the lossless pair `(C = N, k_max = 1)`, LPAP is the identity (`a = e`).
- **Precision invariant:** `transform` (forward and inverse) always runs in
  **fp32 outside autocast**, and `exact_code`, `SoftLPAPSurrogate`, `frontend`,
  and `decoded_energy` always operate in **fp32**. This guarantees bit-consistent
  energies, exact lossless round-trips `T⁻¹(T(x)) == x`, and discrete LPAP
  bucket selections between CUDA training, validation, and fp32 inference (no
  bf16 rounding flips in LPAP argmax). The learned backend modules (`resolver`,
  `restorer`) run under CUDA `bf16` autocast (with fp32 residual accumulation
  inside `ResMLP`).

---

## §2. Gradient Routing & Module Contracts

Exact LPAP selection is piecewise constant with respect to `e`, so training
routes reconstruction gradients cleanly through a differentiable **surrogate**
while keeping the **forward** pass strictly exact:

### §2.1 Exact forward, differentiable backward (`SoftLPAPSurrogate`, `resolver_through`)

- **Surrogate (`SoftLPAPSurrogate`):** differentiable SoftLPAP with a learnable
  positive temperature `tau` per lossy pair (init from config, default
  `[0.05, 0.03, 0.02]` for `c128`/`c256`/`c512`). Maps folded tokens
  `T ∈ ℝ^{B×C×P}` to local-class log-probabilities `ℓ_s ∈ ℝ^{B×C×(k_max·P)}` by
  unrolling `k_max` soft displacement rolls in fp32. LPAP STE into the energizer
  freezes `tau`; hard-LPAP class CE on detached tokens updates only `tau`.
  `grad_scale` (default `0.2`) scales STE grads into tokens only.
- **Resolver (`Resolver`):** Sudoku-Hybrid probe inference mapping transmitted
  code `(a, w)` to fp32 probe log-probabilities `ℓ_p ∈ ℝ^{B×C×P}` with strict
  amplitude invariance (`∂ℓ_p/∂a = 0`, all amplitude features detached and reduced
  to within-sample quantile rank + sign). Combines:
  1. a per-coordinate prior + rank-gated bias and per-probe `u/s` features from
     `CoordGraph` (`adj_u`, `adj_s`, `coord_emb`, shared across tiers when
     `share_graph = true`),
  2. `mp_before` Coordinate Message-Passing rounds over `CoordGraph` (carrying
     both kept-coordinate evidence and exact Robin Hood eviction-window quiet
     evidence `q_i = min_{b ∈ W(l)} u_b`, with EMA-centered unsigned activity),
  3. `layer_count` Self-Masked Transformer blocks (`SelfMaskedTransformerBlock`,
     diagonal self-mask so bucket `b` reads context strictly from `b' ≠ b`),
     bridged by mid-stage Slack-0 Sinkhorn when `sinkhorn_mid_iters > 0`,
  4. `mp_after` Coordinate Message-Passing refinement rounds, and
  5. final differentiable Slack-0 Partial-Matching Sinkhorn enforcing per-lane
     mutual exclusion while accounting for evicted probes.
- When computing a training step, `SoftLPAPSurrogate.forward_split(T)` runs a
  **single** unrolled fp32 forward pass returning `(ℓ_s_ste, ℓ_s_tau)` with
  exact gradient isolation (`ℓ_s_ste` routes gradients exclusively into `T`
  scaled by `grad_scale`; `ℓ_s_tau` routes gradients exclusively into `log_tau`
  unscaled), and `resolver` is evaluated via `torch.func.functional_call` with
  **detached parameters** (`resolver_through`): gradients flow *through*
  `resolver` into `e` (via `w` only, since `∂ℓ_p/∂a = 0`), never *into* its
  weights.

### §2.2 Frontend straight-through (`frontend`)

Given folded tokens `T`, exact code `(a*, d*, c*)`, and optional surrogate
logits `ℓ_s`:

```
choice_hard = one_hot(c*, k_max · P)
choice      = choice_hard + (softmax(ℓ_s) - softmax(ℓ_s).detach())   # when ℓ_s is provided
a           = sum_k choice[..., k] · visible_candidates(T)[..., k]
w           = sum_p choice.unflatten(-1, (k_max, P))[..., p]         # shape (B, C, k_max)
```

- Forward values are exact: `a == a*` and `w == one_hot(d*, k_max)`.
- Backward carries two clean paths into `e`:
  1. direct gradient through the winning coordinate `e[i*_b]`, and
  2. categorical straight-through gradient through `softmax(ℓ_s)` into `T`
     (which learns to move mass across bucket/probe boundaries).

### §2.3 Soft-scatter decoded energy (`decoded_energy`)

Given `ResolverInputs(a, w)` and resolver probe logits `ℓ_p`:

```
p_prob = softmax(ℓ_p, dim=-1)
ê[s(b, d, p)] += w[b, d] · p_prob[b, p] · a[b]
```

Forward is the exact expectation under the resolver's probe posterior; backward
is plain autograd through `a`, `w`, and `ℓ_p`.

### §2.4 Decoupled auxiliary CE losses & loss aggregation

`resolver` weights train **exclusively** on unweighted (L0) cross-entropy
evaluated on **detached** inputs:

- `probe_ce(resolver(a.detach(), w.detach()), code)` updates `resolver` (and shared `CoordGraph`) only.

`SoftLPAPSurrogate` has one learnable positive scalar `tau` per lossy pair
(`log_tau` parameter). Training uses `surrogate.forward_split(tokens)` to run a
single SoftLPAP forward pass while keeping gradients strictly isolated:

- `soft_lpap_ce(s_logits_tau, code)` updates `log_tau` only (unscaled; tokens receive zero CE gradient).
- `frontend(..., s_logits_ste)` updates `tokens` only (scaled by `grad_scale`; `log_tau` receives zero reconstruction gradient).

AdamW applies `weight_decay` only to multi-dimensional weight matrices and
embeddings (excluding scalars, 1-D norms/biases, and `log_tau`), with per-group
learning rates configured in `train.toml` `[lr]` (`transform`, `restorer`,
`surr`, `res`).

The joint training objective `total = rec_mean + res_ce_total + surr_ce` sums
these graph-isolated terms without extra loss weights or regularizers:

- `rec_mean`: mean MSE over all lossy tiers (lossless is exact by construction and logged on validation as `rec/lossless`).
- `res_ce_total`: sum of `probe_ce` over lossy tiers.
- `surr_ce`: mean of `soft_lpap_ce` over lossy tiers.

---

## §3. Runtime, Storage, and molab Execution Contract

- **Foreground-only execution:** Training runs synchronously inside the calling
  Python process / notebook cell (`lpap.runtime.run.run`). No background daemons,
  worker processes, or detached scripts.
- **Interrupt = save:** Catching `KeyboardInterrupt` saves `last.pt` (and
  pushes if configured) before returning cleanly so re-running resumes seamlessly.
  Unexpected exceptions (such as `FloatingPointError` on non-finite metrics)
  intentionally do not overwrite `last.pt` so a corrupted state cannot clobber
  the last known-good periodic checkpoint; transient periodic upload errors warn
  and continue so infra blips do not abort a long run.
- **Atomic checkpoints, resume semantics & config verification:**
  - Every checkpoint write goes through a temporary file + `os.replace`.
  - `last.pt` (`state_dict()`) stores raw weights + EMA (when `ema_decay > 0`) +
    AdamW optimizer state + `step_count` + RNG state for exact resumption.
  - `best.pt` (`weights()`) stores evaluation weights (EMA when active) +
    embedded `model` config for evaluation and continuation handoffs.
  - Same-name resume restores `step_count` and continues the active schedule;
    continuation from `source=` starts a fresh `step_count = 0` so a new LR
    schedule / WSD cooldown runs against the new `run.steps` (while
    `load_optimizer=True` preserves AdamW moments and EMA).
  - Loading any upstream (`source=`) or resume checkpoint verifies that its
    embedded `model` config (and lane-table hashes when present) matches the
    active `ModelConfig`. Inspection (`inspector.load_run`) builds `ModelConfig`
    directly from the checkpoint's embedded `model` dict.
- **Storage layout & residency:** Large files (datasets, checkpoints, logs) live
  under an ephemeral scratch root (e.g. `/tmp/lpap` on molab), never inside the
  persistent notebook workspace. Remote persistence uses private Hugging Face
  model repos (`ArtifactStore`). During training, `ImageSet` holds the uint8
  image archive resident on the training device (~1.4 GiB for the 1.4M dataset).
- **Notifications:** Long runs send milestone/completion alerts via `tocsin`
  when credentials are configured (`secrets.toml` / env vars).
