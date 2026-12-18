# Agent Instructions (`lpap_v3`)

## Architecture & authority

- Foundational invariants & terminology (§0 glossary, §1 LPAP math, §2 gradient routing, §3 runtime): [`docs/FOUNDATION.md`](docs/FOUNDATION.md).
- Default configs live in `src/lpap/configs/{model,storage,train}.toml`.
  **Never guess config keys — inspect `src/lpap/configs/*.toml` or `TrainConfig` / `ModelConfig` directly.**

## Training overview

Single-stage end-to-end training (`lpap.train.train`):
- Trains `ReversibleTransform + SoftLPAP τ + Sudoku-Hybrid resolvers (with optional shared CoordGraph) + restorers` with a single unweighted `total = rec + res_ce + surr_ce` (zero regularizers, strict \(\partial\ell/\partial a = 0\)). Lossless round-trip (`T⁻¹(T(x)) == x`) is exact by construction, so `rec` averages the lossy tiers only (while validation logs `rec/lossless` as a conditioning canary). Graph cuts isolate updates: SoftLPAP STE freezes τ; hard-LPAP `surr_ce` on detached tokens updates only τ; detached-input `res_ce` updates only resolvers; `resolver_through` freezes resolver params on the rec path.
- Per-group AdamW learning rates live in `train.toml` `[lr]` (`transform`, `restorer`, `surr`, `res`) with matched `[grad_clip]` norms.
- Run identity lives in `train.toml` `[run].name` (molab reads it; `train(run=...)` overrides when passed).
- Continuation / WSD cooldown runs pass `source=<run_name>` (and `load_optimizer=True` to preserve AdamW moments and EMA from `last.pt`).

## Precision & checkpoint invariants

- `ReversibleTransform` (both forward and inverse, with `input_offset = 0.5`), `exact_code`, `SoftLPAPSurrogate`, `frontend`, and `decoded_energy` always run in **fp32**; `resolver` and `restorer` run under CUDA `bf16` autocast.
- `last.pt` (`state_dict()`) saves raw weights + EMA (when `ema_decay > 0`) + AdamW optimizer + step + RNG state for exact resume; `best.pt` (`weights()`) saves eval weights (EMA when active) + embedded `model` config + `"format": "reversible_v2"`.
- Core `lpap` (`train.py`, `model.py`, `config.py`) checks `verify_model_match(...)` strictly against the current `ModelConfig`, and `src/lpap/inspector/loaders/` loads `reversible_v2` checkpoints.

## molab operational rules (strict — account ban risk)

- **Foreground notebook cells only:** NEVER launch background scripts, daemons, or detached processes on molab. All training runs in the foreground notebook cell (`notebooks/molab.py`) via `lpap.runtime.run.run`.
- **Keep `/marimo` clean:** Put datasets, checkpoints, logs, and caches in `/tmp/lpap` (or HF `ArtifactStore`), never in the persistent `/marimo` workspace.
- **Session limits:** Keep batches well under the 12h session limit (`<= 6h` per batch), take a break between long batches, start a fresh session per long batch, and never auto-chain long batches.
- **Secrets:** Never print or log secret values (`HF_TOKEN`, `TOCSIN_*`, pair tokens). Push secrets via `scripts/molab/inject-secrets.sh`.

## Pairing & helper scripts

All remote molab operations use the thin wrappers in `scripts/molab/`. On a new pairing session, save `MOLAB_URL` and `MOLAB_TOKEN` (or `MOLAB_TOKEN_FILE`) into gitignored `.molab.env` (`chmod 600`) once — `scripts/molab/lib.sh` auto-loads it while letting explicit env vars override.

**Safe while a training cell is running (read-only server REST API — never touches the kernel):**
- `scripts/molab/status.sh [--json]` — inspect live run status, GPU stats, and latest metrics.
- `scripts/molab/fetch.sh <remote_path> [local_path|-]` — download text or binary files (e.g., `runs/lpap-core-s1/log.sqlite`, `runs/lpap-core-s1/gallery.png`; relative paths resolve under `/tmp/lpap`).
- `scripts/molab/interrupt.sh [--wait [timeout_s]]` — cleanly interrupt a running cell via `/api/kernel/interrupt` (triggers `KeyboardInterrupt` so `runtime.run` saves & uploads).
- `scripts/molab/watch.sh <run>` — poll `status.sh` locally until done and send a tocsin alert.
- `pixi run python scripts/review.py <run_prefix> [metrics...]` — pull logs/galleries from HF locally.

**Kernel commands (ONLY when idle — never call while training; `exec.sh` enforces this):**
- `scripts/molab/sync.sh [--reinstall | --hot [cell ...]]` — push `notebooks/molab.py` cell edits (with `--hot`, reinstall the current branch from `matovitch/lpap_v3` and purge `lpap.*` in-place).
- `scripts/molab/inject-secrets.sh` — inject `secrets.toml` into the molab session without printing values.
- `scripts/molab/press.sh <button> [json_value] [cell_name]` — press a notebook run button (`train_button`, etc.).
- `scripts/molab/toast.sh [title] <description> [kind]` — show a toast in the notebook UI.
- `scripts/molab/exec.sh -c '<code>' | <file>` — execute a small inspection snippet via `marimo pair execute` (note: this marimo CLI has `marimo pair execute`, not `marimo pair list`; session IDs come from `/api/home/running_notebooks` via `lib.sh`).

## Local verification before pushing

**Host RAM / OOM guardrail:** This dev machine has ~15 GiB host RAM (often only 3–9 GiB free alongside VS Code / inspector). Default `torch.compile` spawns one TorchInductor worker subprocess per CPU core (each loading PyTorch + Triton + LLVM) and will OOM-kill the host.
- **Never** run bare `pixi run pytest` without `TORCHINDUCTOR_COMPILE_THREADS=1` when `tests/test_cuda_smoke.py` is included.
- Use `pixi run test-cpu` for fast iteration; use `pixi run test` (which sets `TORCHINDUCTOR_COMPILE_THREADS=1` via `pixi.toml`) or `TORCHINDUCTOR_COMPILE_THREADS=1 pixi run pytest -q tests/test_cuda_smoke.py` for CUDA compile checks.

Always run locally before pushing to molab:
```sh
pixi run format
pixi run lint
pixi run test
pixi run marimo check notebooks/molab.py
```
