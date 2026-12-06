# LPAP v3 — Foundational Contracts

This document specifies the mathematical, gradient-routing, precision, and runtime
invariants that `lpap_v3` modules obey. Architecture and phase details live in
[`DESIGN.md`](DESIGN.md); terminology lives in [`GLOSSARY.md`](GLOSSARY.md).

---

## §1. Problem, Notation, and Exact LPAP Invariants

A signal `x ∈ ℝ^N` (`N = 1024`) is mapped to an unconstrained energy vector
`e ∈ ℝ^N` (via the Phase 2 additive lifter stack or the Phase 3 direct
`energizer`). Each lossy compression **pair** `(C, k_max, seed)` divides the
`N` coordinates into `C` buckets of `P = N / C` probes via a fixed permutation
`π`:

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
- **Precision invariant:** `ResMLP` / `LifterStack` keep their residual streams
  and output energies in **fp32** even under `bf16` autocast, and `exact_code`,
  `frontend`, and `decoded_energy` always operate in **fp32**. Dense linear and
  Transformer GEMMs use `bf16` tensor cores under CUDA autocast without ever
  introducing bf16 rounding flips into discrete LPAP bucket selection.

---

## §3. Gradient Routing & Module Contracts

Exact LPAP selection is piecewise constant with respect to `e`, so training
routes reconstruction gradients cleanly through a differentiable **surrogate**
while keeping the **forward** pass strictly exact:

### §3.1 Exact forward, detached-parameter backward (`surrogate_through`, `resolver_through`)

- **Surrogate (`Surrogate`):** maps folded tokens `T ∈ ℝ^{B×C×P}` to local-class
  logits `ℓ_s ∈ ℝ^{B×C×(k_max·P)}` using an LPAP-ring Transformer (relative
  displacement attention bias, per-sample RMS-normalized token input).
- **Resolver (`Resolver`):** maps transmitted code `(a, w)` to probe logits
  `ℓ_p ∈ ℝ^{B×C×P}` using an LPAP-ring Transformer (`rms_eps = None`,
  `position = False`).
- When computing the reconstruction path `L_rec`, both `surrogate` and
  `resolver` are evaluated via `torch.func.functional_call` with **detached
  parameters** (`surrogate_through`, `resolver_through`): gradients flow *through*
  them into `e` (via `T`), never *into* their weights.

### §3.2 Frontend straight-through (`frontend`)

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

### §3.3 Soft-scatter decoded energy (`decoded_energy`)

Given `ResolverInputs(a, w)` and resolver probe logits `ℓ_p`:

```
p_prob = softmax(ℓ_p, dim=-1)
ê[s(b, d, p)] += w[b, d] · p_prob[b, p] · a[b]
```

Forward is the exact expectation under the resolver's probe posterior; backward
is plain autograd through `a`, `w`, and `ℓ_p`.

### §3.4 Decoupled auxiliary CE losses

`surrogate` and `resolver` weights train **exclusively** on amplitude-weighted
cross-entropy (`power = 2.0`, i.e., `a²`-weighted) evaluated on **detached**
inputs:

- `surrogate_ce(surrogate(T.detach()), code, power)` updates `surrogate` only.
- `probe_ce(resolver(a.detach(), w.detach()), code, power)` updates `resolver` only.
- In Phase 4 (optional backend polish), `energizer` is frozen, `surrogate` is
  removed, `p_logits` is detached into `decoded_energy`, and `resolver` still
  trains strictly on `probe_ce` while `restorer + renderer` train on `L_rec`.

---

## §7. Runtime, Storage, and molab Execution Contract

- **Foreground-only execution:** Training runs synchronously inside the calling
  Python process / notebook cell (`lpap.runtime.run.run`). No background daemons,
  worker processes, or detached scripts.
- **Interrupt = save:** Catching `KeyboardInterrupt` saves `last.pt` (and
  pushes if configured) before returning cleanly so re-running resumes seamlessly.
- **Atomic checkpoints & optimizer modes:**
  - Every checkpoint write goes through a temporary file + `os.replace`.
  - `last.pt` (`state_dict()`) stores **train-mode** weights + optimizer state +
    step count + RNG state so resuming with either `adamw` or `schedulefree` is
    bit-exact.
  - `best.pt` (`weights()`) stores **eval-mode** (Polyak-averaged for
    schedule-free) weights + embedded `model` config for evaluation and
    downstream stage handoffs.
  - Loading any upstream or resume checkpoint verifies that its embedded `model`
    config matches the active `ModelConfig`.
- **Storage layout:** Large files (datasets, checkpoints, logs) live under a
  ephemeral scratch root (e.g. `/tmp/lpap_root` on molab), never inside the
  persistent notebook workspace. Remote persistence uses Hugging Face dataset
  repos (`ArtifactStore`).
- **Notifications:** Long runs send milestone/completion alerts via `tocsin`
  when credentials are configured (`secrets.toml` / env vars).
