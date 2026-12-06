# Agent Instructions (`lpap_v3`)

## Architecture & authority

- Design spec: [`DESIGN.md`](DESIGN.md) (visual: [`docs/lpap_v3_architecture.html`](docs/lpap_v3_architecture.html)).
- Foundational invariants (LPAP math, §3 gradient routing, §7 runtime): [`FOUNDATION.md`](FOUNDATION.md).
- Terminology contract: [`GLOSSARY.md`](GLOSSARY.md).
- Default configs live in `src/lpap/configs/{model,storage,phase2,phase3a,phase3b,phase4}.toml`.
  **Never guess config keys — inspect `src/lpap/configs/*.toml` or the dataclass in `src/lpap/stages/*.py`.**

## Pipeline overview

1. **Phase 1 (`lpap.stages.phase1.fit`)**: exact float64 PCA on train split (`valA` validation), saves `pca.pt` with rung widths `148 / 296 / 584 / 1024` and per-slice scalar RMS.
2. **Phase 2 (`lpap.stages.phase2.train`)**: tapered additive lifter stack (`lift_128 + delta_256 + delta_512 + delta_ll`) + layout-agnostic LPAP backend (`surrogates`, `resolvers`, `restorers`, `renderer`) trained via 10 deterministic upper-triangular sublosses.
3. **Phase 3a (`lpap.stages.phase3a.train`)**: freeze PCA + lifters; distill direct 6-block `energizer(x) → e_ll` on MSE with downstream exact-LPAP validation checks.
4. **Phase 3b (`lpap.stages.phase3b.train`)**: discard PCA + lifters; fine-tune `energizer + surrogates + resolvers + restorers + renderer` end-to-end on raw signal L2 (equal `1/4` tier weights). Requires both `phase2_source` and `phase3a_source` unless `from_scratch=True` is explicitly set.
5. **Phase 4 (`lpap.stages.phase4.train`, optional)**: freeze `energizer`, drop `surrogates`, polish `resolvers + restorers + renderer` on exact LPAP codes.

## Precision & checkpoint invariants

- `ResMLP` / `LifterStack` residual streams and outputs stay **fp32** under CUDA `bf16` autocast; `exact_code`, `frontend`, and `decoded_energy` always run in **fp32**.
- `last.pt` (`state_dict()`) saves weights + AdamW optimizer + step + RNG state for exact resume; `best.pt` (`weights()`) saves weights + embedded `model` config for evaluation and handoffs.
- All upstream and resume checkpoint loads check `verify_model_match(...)` against the active `ModelConfig`.

## molab operational rules (strict — account ban risk)

- **Foreground notebook cells only:** NEVER launch background scripts, daemons, or detached processes on molab. All training runs in the foreground notebook cell (`notebooks/molab.py`) via `lpap.runtime.run.run`.
- **Keep `/marimo` clean:** Put datasets, checkpoints, logs, and caches in `/tmp/lpap_root` (or HF `ArtifactStore`), never in the persistent `/marimo` workspace.
- **Session limits:** Keep batches well under the 12h session limit (`<= 6h` per batch), take a break between long batches, start a fresh session per long batch, and never auto-chain long batches.
- **Secrets:** Never print or log secret values (`HF_TOKEN`, `TOCSIN_*`, pair tokens). Push secrets via `scripts/molab/inject-secrets.sh`.

## Pairing & helper scripts

All remote molab operations use the thin wrappers in `scripts/molab/` (requires `MOLAB_URL` and `MOLAB_TOKEN_FILE` exported):

- `scripts/molab/sync.sh` — push `notebooks/molab.py` (or `--hot` to hot-install `matovitch/lpap_v3@main`).
- `scripts/molab/inject-secrets.sh` — inject `secrets.toml` into the molab session without printing values.
- `scripts/molab/press.sh <button>` — press a notebook run button (`phase1_button`, `phase2_button`, etc.).
- `scripts/molab/status.sh [run]` — inspect live run status & recent validation metrics.
- `scripts/molab/watch.sh <run>` — poll status until done.
- `scripts/molab/exec.sh <code_or_file>` — execute a small inspection snippet in the live kernel.
- `pixi run python scripts/review.py <run_prefix> [metrics...]` — pull logs/galleries from HF locally (never touches molab).

## Local verification before pushing

Always run locally before pushing to molab:
```sh
pixi run format
pixi run lint
pixi run test
pixi run marimo check notebooks/molab.py
```
