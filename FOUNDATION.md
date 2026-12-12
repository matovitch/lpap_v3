# LPAP v3 — Foundational Contracts

This document specifies the mathematical, gradient-routing, precision, and runtime
invariants that `lpap_v3` modules obey. Terminology lives in [`GLOSSARY.md`](GLOSSARY.md).

---

## §1. Problem, Notation, and Exact LPAP Invariants

A signal `x ∈ ℝ^N` (`N = 1024`) is mapped to an unconstrained energy vector
`e ∈ ℝ^N` by the layout-agnostic `energizer`. Each lossy compression **pair**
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
- **Precision invariant:** `energizer` always runs in **fp32 outside autocast**, and
  `exact_code`, `SoftLPAPSurrogate`, `frontend`, and `decoded_energy` always
  operate in **fp32**. This guarantees bit-consistent energies and discrete LPAP
  bucket selections between CUDA training, validation, and fp32 inference (no
  bf16 rounding flips in LPAP argmax). The learned backend modules (`resolver`,
  `restorer`, `renderer`) run under CUDA `bf16` autocast (with fp32 residual
  accumulation inside `ResMLP`).

---

## §2. Gradient Routing & Module Contracts

Exact LPAP selection is piecewise constant with respect to `e`, so training
routes reconstruction gradients cleanly through a differentiable **surrogate**
while keeping the **forward** pass strictly exact:

### §2.1 Exact forward, differentiable backward (`SoftLPAPSurrogate`, `resolver_through`)

- **Surrogate (`SoftLPAPSurrogate`):** parameter-free differentiable relaxation
  of exact LPAP. Maps folded tokens `T ∈ ℝ^{B×C×P}` to local-class
  log-probabilities `ℓ_s ∈ ℝ^{B×C×(k_max·P)}` by unrolling `k_max` soft
  displacement rolls in fp32 with per-lossy-pair temperature `tau` (default
  `[0.05, 0.03, 0.02]` for `c128`/`c256`/`c512`, sharper on finer rungs) and
  decoupled backward gradient scaling `grad_scale` (default `0.2`, applied as an
  identity-forward STE scale so sharp decisions do not saturate the `rec`
  gradient clip). Has zero learned parameters and requires no auxiliary CE loss.
- **Resolver (`Resolver`):** Reverse-Cascade Bayesian probe inference mapping
  transmitted code `(a, w)` to fp32 probe log-probabilities `ℓ_p ∈ ℝ^{B×C×P}`
  derived strictly from `(a, w)`. Combines:
  1. a learnable per-coordinate Gaussian marginal + exact LPAP eviction-ceiling
     prior `s_keep - λ·log P(|e| <= M_l)` (where `M_l = min_{j ∈ W(l)} |a_j|`),
  2. a compact bucket Transformer (`4L/128d`) over raw & RMS-normalized
     amplitudes, source-lane / DIB / bucket embeddings, and detached window/lane
     & Bayes features (so `resolver_through` keeps clean input gradients into
     `e` while `res_ce` trains the feature projections normally),
  3. a per-lane batched-GEMM `PerLaneProbeHead` adding contextual residuals, and
  4. differentiable Slack-0 Partial-Matching Sinkhorn enforcing per-lane mutual
     exclusion while accounting for evicted probes.
- When computing the reconstruction path `L_rec`, `SoftLPAPSurrogate` is called
  directly (parameter-free) and `resolver` is evaluated via
  `torch.func.functional_call` with **detached parameters** (`resolver_through`):
  gradients flow *through* `resolver` into `e` (via `T`), never *into* its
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

### §2.4 Decoupled auxiliary CE loss

`resolver` weights train **exclusively** on unweighted (L0) cross-entropy
evaluated on **detached** inputs:

- `probe_ce(resolver(a.detach(), w.detach()), code)` updates `resolver` only.

When `enc_res_ce_weight > 0`, an additional `enc_res_ce_weight · probe_ce(resolver_through(resolver, inputs), code)`
term routes gentle resolver-readability feedback into `energizer` without touching `resolver` parameters.

`SoftLPAPSurrogate` has zero learnable parameters and requires no surrogate CE
loss (its `surr_acc` / `surr_wacc` agreement with exact LPAP is still tracked as
a diagnostic).

---

## §3. Runtime, Storage, and molab Execution Contract

- **Foreground-only execution:** Training runs synchronously inside the calling
  Python process / notebook cell (`lpap.runtime.run.run`). No background daemons,
  worker processes, or detached scripts.
- **Interrupt = save:** Catching `KeyboardInterrupt` saves `last.pt` (and
  pushes if configured) before returning cleanly so re-running resumes seamlessly.
- **Atomic checkpoints & config verification:**
  - Every checkpoint write goes through a temporary file + `os.replace`.
  - `last.pt` (`state_dict()`) stores weights + AdamW optimizer state +
    step count + RNG state for exact resumption.
  - `best.pt` (`weights()`) stores weights + embedded `model` config for
    evaluation and downstream stage handoffs.
  - Loading any upstream or resume checkpoint verifies that its embedded `model`
    config matches the active `ModelConfig`.
- **Storage layout:** Large files (datasets, checkpoints, logs) live under a
  ephemeral scratch root (e.g. `/tmp/lpap_root` on molab), never inside the
  persistent notebook workspace. Remote persistence uses Hugging Face dataset
  repos (`ArtifactStore`).
- **Notifications:** Long runs send milestone/completion alerts via `tocsin`
  when credentials are configured (`secrets.toml` / env vars).
