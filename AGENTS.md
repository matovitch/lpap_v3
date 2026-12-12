# Agent Instructions (`lpap_v3`)

## Architecture & authority

- Foundational invariants (LPAP math §1, gradient routing §2, runtime §3): [`FOUNDATION.md`](FOUNDATION.md).
- Terminology contract: [`GLOSSARY.md`](GLOSSARY.md).
- Visual explainers: [`docs/soft_lpap_surrogate.html`](docs/soft_lpap_surrogate.html) and [`docs/reverse_cascade_resolver.html`](docs/reverse_cascade_resolver.html).
- Default configs live in `src/lpap/configs/{model,storage,train}.toml`.
  **Never guess config keys — inspect `src/lpap/configs/*.toml` or `TrainConfig` / `ModelConfig` directly.**

## Training overview

Single-stage end-to-end training (`lpap.train.train`):
- Trains `energizer + resolvers + restorers + renderer` jointly on raw signal L2 across all compression pairs (`c128_k16`, `c256_k24`, `c512_k32`, `lossless`) with adaptive lossy-pair L2 weights: EMA of train-batch `dib_bits`, then multiplicative update `w ← normalize(w ⊙ P·softmax(-H_ema / temp))`, using parameter-free `SoftLPAPSurrogate` for LPAP STE and Reverse-Cascade Bayesian `Resolver` (trained via unweighted L0 `probe_ce` on detached inputs, plus optional `enc_res_ce_weight` feedback into `energizer`).
- Run identity lives in `train.toml` `[run].name` (molab reads it; `train(run=...)` overrides when passed).
- Scratch runs initialize `energizer` and `renderer` via matched orthogonal projections (`tie_orthogonal_init`).
- Continuation / WSD cooldown runs pass `source=<run_name>` (and `load_optimizer=True` to preserve AdamW moments and EMA from `last.pt`).

## Precision & checkpoint invariants

- `energizer` runs in **fp32 outside autocast**, and `exact_code`, `SoftLPAPSurrogate`, `frontend`, and `decoded_energy` always run in **fp32**; learned backend modules (`resolver`, `restorer`, `renderer`) run under CUDA `bf16` autocast.
- `last.pt` (`state_dict()`) saves raw weights + EMA (when `ema_decay > 0`) + AdamW optimizer + step + RNG state for exact resume; `best.pt` (`weights()`) saves eval weights (EMA when active) + embedded `model` config.
- All source and resume checkpoint loads check `verify_model_match(...)` against the active `ModelConfig`.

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
- `scripts/molab/sync.sh [--reinstall | --hot [cell ...]]` — push `notebooks/molab.py` cell edits (with `--hot`, reinstall `matovitch/lpap_v3@main` and purge `lpap.*` in-place).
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
