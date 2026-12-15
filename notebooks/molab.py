import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # LPAP v3

    Layout-agnostic, end-to-end LPAP training (`ReversibleTransform + SoftLPAP τ + resolvers + restorers`)
    using `SoftLPAPSurrogate` (learnable per-tier `τ`) and Reverse-Cascade Bayesian `Resolver`.

    Interrupting the training cell saves and uploads; re-running the cell resumes.

    ## Setup
    """)
    return


@app.cell
def install():
    # On molab: install lpap_v3 from git when missing (or LPAP_FORCE_REINSTALL=1).
    # Locally pixi already provides it as an editable install.
    import importlib.util
    import os
    import subprocess
    import sys

    LPAP_GIT_REF = "main"
    _source = f"git+https://github.com/matovitch/lpap_v3@{LPAP_GIT_REF}"
    if importlib.util.find_spec("lpap") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _source], check=True)
    elif os.environ.get("LPAP_FORCE_REINSTALL") == "1":
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", _source], check=True
        )
        for _module in [name for name in sys.modules if name == "lpap" or name.startswith("lpap.")]:
            del sys.modules[_module]
    return (os,)


@app.cell
def session(os):
    from pathlib import Path

    import torch

    from lpap.geometry import PairGeometry
    from lpap.runtime.config import load_model, load_storage
    from lpap.runtime.hub import ArtifactStore, load_hf_token
    from lpap.runtime.notify import enabled as notify_enabled

    # molab persists only small source files in /marimo: data and runs live in /tmp, HF keeps the runs.
    root = Path(os.environ.get("LPAP_ROOT", "/tmp/lpap" if Path("/marimo").is_dir() else "lpap_root"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = load_model()
    storage = load_storage()
    _hf_token = load_hf_token()
    store = ArtifactStore(root, storage.artifacts_repo if _hf_token else None, token=_hf_token)
    geometries = (
        {spec.name: PairGeometry(spec, model_config.value_count).to(device) for spec in model_config.pairs}
        if model_config.bottleneck == "lpap"
        else {}
    )
    environment = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "root": str(root),
        "artifacts": storage.artifacts_repo if store.remote else "local only (no HF_TOKEN)",
        "tocsin": notify_enabled(),
        "bottleneck": model_config.bottleneck,
        "tiers": [*model_config.lossy_tier_names, model_config.lossless_pair.name],
    }
    environment
    return device, geometries, load_hf_token, model_config, root, storage, store, torch


@app.cell
def smoke(device, geometries, model_config, torch):
    # Verify exact bottleneck forward on random energies, for every configured tier.
    from lpap.bottleneck import matryoshka_cutoff, topk_cutoff
    from lpap.codec import decoded_energy, frontend
    from lpap.lpap import exact_code

    smoke_results = {}
    _energy = torch.randn(4, model_config.value_count, device=device)
    if model_config.is_matryoshka:
        for _name, _cutoff in model_config.matryoshka_specs:
            _cut = matryoshka_cutoff(_energy, _cutoff)
            smoke_results[_name] = bool(
                torch.equal(_cut[:, :_cutoff], _energy[:, :_cutoff]) and torch.all(_cut[:, _cutoff:] == 0)
            )
        smoke_results[model_config.lossless_pair.name] = True
    elif model_config.is_topk:
        for _name, _k in model_config.topk_specs:
            _cut, _idx = topk_cutoff(_energy, _k)
            smoke_results[_name] = bool(
                torch.equal(_cut.gather(-1, _idx), _energy.gather(-1, _idx)) and (_cut != 0).sum(dim=-1).eq(_k).all()
            )
        smoke_results[model_config.lossless_pair.name] = True
    else:
        for _name, _geometry in geometries.items():
            _code = exact_code(_energy, _geometry)
            if _geometry.is_lossless:
                smoke_results[_name] = bool(torch.equal(_code.amplitudes, _energy))
                continue
            _inputs = frontend(_geometry.fold(_energy), _code, _geometry)
            _oracle = torch.nn.functional.one_hot(_code.probes, _geometry.probe_count).float() * 1e3
            _decoded = decoded_energy(_inputs, _oracle, _geometry)
            smoke_results[_name] = bool(torch.allclose(_decoded.gather(1, _code.sources), _code.amplitudes, atol=1e-5))
    smoke_results
    return


@app.cell
def _(mo):
    images_button = mo.ui.run_button(label="Ensure images")
    images_button
    return (images_button,)


@app.cell
def images(images_button, mo, root, storage):
    from lpap.data import IMAGES_LOCAL, ensure_images, load_images, split_indices

    cached = (root / IMAGES_LOCAL).is_file()
    mo.stop(not cached and not images_button.value, mo.md("_Press **Ensure images** (downloads 1.2 GB on first use)._"))
    images_path = ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)
    _raw = load_images(images_path)
    _train_idx, _val_idx = split_indices(_raw.shape[0])
    {"images": _raw.shape[0], "train": _train_idx.numel(), "validation": _val_idx.numel()}
    return (images_path,)


@app.cell
def _(mo):
    import math as _math
    import struct as _struct
    import time as _time

    def progress_view(title):
        """Progress callback for ``runtime.run``: loss curve + cached best gallery."""
        from lpap.runtime.log import read_series
        from lpap.runtime.plot import loss_curve_svg

        last = {
            "time": 0.0,
            "train": {},
            "validation": {},
            "gallery": None,
            "gallery_mtime": 0.0,
            "gallery_view": None,
        }

        def update(event):
            last.update({key: value for key, value in event.items() if key in ("train", "validation", "gallery")})
            now = _time.monotonic()
            force = "validation" in event or event["step"] == event["target"]
            if not force and now - last["time"] < 20.0:
                return
            last["time"] = now
            metric = event.get("best_metric", "rec/mean")
            best = event["best"]
            best_step = event.get("best_step")
            if not _math.isfinite(best):
                best_note = "—"
            elif best_step is not None:
                best_note = f"{best:.5g} @ {best_step:,}"
            else:
                best_note = f"{best:.5g}"
            views = [
                mo.md(f"**{title}**: step {event['step']:,} / {event['target']:,} — best `{metric}` = {best_note}")
            ]
            log_path = event.get("log")
            if log_path is not None and log_path.is_file():
                train_series = read_series(log_path, "train", metric)
                val_series = read_series(log_path, "validation", metric)
                views.append(
                    mo.Html(
                        loss_curve_svg(
                            train_series,
                            val_series,
                            metric=metric,
                            best_step=best_step,
                            best_value=best,
                        )
                    )
                )
            gallery = last["gallery"]
            if gallery is not None and gallery.is_file():
                mtime = gallery.stat().st_mtime
                if mtime != last["gallery_mtime"]:
                    data = gallery.read_bytes()
                    style = {"max-width": "100%", "height": "auto"}
                    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
                        w, h = _struct.unpack(">II", data[16:24])
                        style["width"] = f"{w}px"
                        style["aspect-ratio"] = f"{w} / {h}"
                    last["gallery_view"] = mo.image(data, style=style)
                    last["gallery_mtime"] = mtime
                if last["gallery_view"] is not None:
                    caption = (
                        f"_Best gallery (step {best_step:,}, `{metric}` = {best:.5g})_"
                        if best_step is not None
                        else "_Best gallery_"
                    )
                    views.append(mo.md(caption))
                    views.append(last["gallery_view"])
            rows = [
                f"| {split} | {name} | {value:.5g} |"
                for split in ("train", "validation")
                for name, value in last[split].items()
            ]
            if rows:
                views.append(
                    mo.accordion(
                        {"Latest metrics": mo.md("| split | metric | value |\n| --- | --- | --- |\n" + "\n".join(rows))}
                    )
                )
            mo.output.replace(mo.vstack(views))

        return update

    return (progress_view,)


@app.cell
def _(mo):
    mo.md("""
    ## Train
    """)
    train_button = mo.ui.run_button(label="Run Training")
    train_button
    return (train_button,)


@app.cell
def run_train(device, images_path, load_hf_token, mo, progress_view, root, store, train_button):
    mo.stop(not train_button.value, mo.md("_Press **Run Training**._"))
    from lpap.runtime.config import load
    from lpap.train import TrainConfig, train

    # Re-check HF_TOKEN at launch time so secrets injected after the session cell still upload.
    _will_upload = store.remote or bool(load_hf_token())
    if not _will_upload:
        mo.output.append(
            mo.callout(
                mo.md("**Local-only training:** no `HF_TOKEN` detected — checkpoints will NOT be uploaded to HF."),
                kind="warn",
            )
        )
    run_name = load(TrainConfig, "train").run.name
    train_result = train(
        root,
        run=run_name,
        init_transform_from="lpap-rev-topk-s1",
        overrides={
            "freeze_transform": True,
            "learning_rate": 3e-4,
            "grad_clip.restorer": 0.5,
            "grad_clip.res": 0.5,
        },
        upload=_will_upload,
        images_path=images_path,
        progress=progress_view(run_name),
        device=device,
    )
    train_result
    return (train_result,)


if __name__ == "__main__":
    app.run()
