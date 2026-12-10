# Agent Instructions (`lpap_v3`)

## Architecture & authority

- Design spec: [`DESIGN.md`](DESIGN.md) (visual: [`docs/lpap_v3_architecture.html`](docs/lpap_v3_architecture.html)).
- Foundational invariants (LPAP math §1, gradient routing §2, runtime §3): [`FOUNDATION.md`](FOUNDATION.md).
- Terminology contract: [`GLOSSARY.md`](GLOSSARY.md).
- Default configs live in `src/lpap/configs/{model,storage,phase2,phase3a,phase3b}.toml`.
  **Never guess config keys — inspect `src/lpap/configs/*.toml` or the dataclass in `src/lpap/stages/*.py`.**

## Pipeline overview

1. **Phase 1 (`lpap.stages.phase1.fit`)**: exact float64 PCA on train split (`valA` validation), saves `pca.pt` with rung widths `148 / 296 / 584 / 1024` and per-slice scalar RMS.
2. **Phase 2 (`lpap.stages.phase2.train`)**: tapered additive lifter stack (`lift_128 + delta_256 + delta_512 + delta_ll`) + layout-agnostic LPAP backend (parameter-free `SoftLPAPSurrogate` + trainable `resolvers`, `restorers`, `renderer`) trained via 10 deterministic upper-triangular sublosses.
3. **Phase 3a (`lpap.stages.phase3a.train`)**: freeze PCA + lifters; distill direct 6-block `energizer(x) → e_ll` on MSE with downstream exact-LPAP validation checks.
4. **Phase 3b (`lpap.stages.phase3b.train`)**: discard PCA + lifters; fine-tune `energizer + resolvers + restorers + renderer` end-to-end on raw signal L2 (equal `1/4` tier weights) using parameter-free `SoftLPAPSurrogate` for LPAP STE. Requires both `phase2_source` and `phase3a_source` unless `from_scratch=True` is explicitly set.

## Precision & checkpoint invariants

- Energy producers (`LifterStack`, `energizer`) run in **fp32 outside autocast**, and `exact_code`, `SoftLPAPSurrogate`, `frontend`, and `decoded_energy` always run in **fp32**; learned backend modules (`resolver`, `restorer`, `renderer`) run under CUDA `bf16` autocast.
- `last.pt` (`state_dict()`) saves weights + AdamW optimizer + step + RNG state for exact resume; `best.pt` (`weights()`) saves weights + embedded `model` config for evaluation and handoffs.
- All upstream and resume checkpoint loads check `verify_model_match(...)` against the active `ModelConfig`.

## molab operational rules (strict — account ban risk)

- **Foreground notebook cells only:** NEVER launch background scripts, daemons, or detached processes on molab. All training runs in the foreground notebook cell (`notebooks/molab.py`) via `lpap.runtime.run.run`.
- **Keep `/marimo` clean:** Put datasets, checkpoints, logs, and caches in `/tmp/lpap` (or HF `ArtifactStore`), never in the persistent `/marimo` workspace.
- **Session limits:** Keep batches well under the 12h session limit (`<= 6h` per batch), take a break between long batches, start a fresh session per long batch, and never auto-chain long batches.
- **Secrets:** Never print or log secret values (`HF_TOKEN`, `TOCSIN_*`, pair tokens). Push secrets via `scripts/molab/inject-secrets.sh`.

## Pairing & helper scripts

All remote molab operations use the thin wrappers in `scripts/molab/`. On a new pairing session, save `MOLAB_URL` and `MOLAB_TOKEN` (or `MOLAB_TOKEN_FILE`) into gitignored `.molab.env` (`chmod 600`) once — `scripts/molab/lib.sh` auto-loads it while letting explicit env vars override.

**Safe while a training cell is running (read-only server REST API — never touches the kernel):**
- `scripts/molab/status.sh [--json]` — inspect live run status, GPU stats, and latest metrics.
- `scripts/molab/fetch.sh <remote_path> [local_path|-]` — download text or binary files (e.g., `runs/phase2-s1/log.sqlite`, `runs/phase2-s1/gallery.png`; relative paths resolve under `/tmp/lpap`).
- `scripts/molab/interrupt.sh [--wait [timeout_s]]` — cleanly interrupt a running cell via `/api/kernel/interrupt` (triggers `KeyboardInterrupt` so `runtime.run` saves & uploads).
- `scripts/molab/watch.sh <run>` — poll `status.sh` locally until done and send a tocsin alert.
- `pixi run python scripts/review.py <run_prefix> [metrics...]` — pull logs/galleries from HF locally.

**Kernel commands (ONLY when idle — never call while training; `exec.sh` enforces this):**
- `scripts/molab/sync.sh [--reinstall | --hot [cell ...]]` — push `notebooks/molab.py` cell edits (with `--hot`, reinstall `matovitch/lpap_v3@main` and purge `lpap.*` in-place).
- `scripts/molab/inject-secrets.sh` — inject `secrets.toml` into the molab session without printing values.
- `scripts/molab/press.sh <button> [json_value] [cell_name]` — press a notebook run button (`phase1_button`, `phase2_button`, etc.).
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
