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

    Progressive PCA-bootstrapped, layout-agnostic LPAP. One foreground cell per
    phase: **Phase 1** (exact PCA teacher) → **Phase 2** (additive lifter stack
    + LPAP joint training) → **Phase 3a** (energizer distillation) → **Phase 3b**
    (raw end-to-end fine-tune) → **Phase 4** (optional exact-LPAP backend polish).

    Interrupting a training cell saves and uploads; re-running the cell resumes.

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
        if importlib.util.find_spec("schedulefree") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "schedulefree"], check=True)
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
    from lpap.runtime.hub import ArtifactStore
    from lpap.runtime.notify import enabled as notify_enabled

    # molab persists only small source files in /marimo: data and runs live in /tmp, HF keeps the runs.
    root = Path(os.environ.get("LPAP_ROOT", "/tmp/lpap" if Path("/marimo").is_dir() else "lpap_root"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = load_model()
    storage = load_storage()
    store = ArtifactStore(root, storage.artifacts_repo if os.environ.get("HF_TOKEN") else None)
    geometries = {spec.name: PairGeometry(spec, model_config.value_count).to(device) for spec in model_config.pairs}
    environment = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "root": str(root),
        "artifacts": storage.artifacts_repo if store.remote else "local only (no HF_TOKEN)",
        "tocsin": notify_enabled(),
        "pairs": list(geometries),
        "rung_widths": model_config.rung_widths,
    }
    environment
    return device, geometries, model_config, root, storage, store, torch


@app.cell
def smoke(device, geometries, torch):
    # Exact code and §3 forward on random energies, for every pair.
    from lpap.codec import decoded_energy, frontend
    from lpap.lpap import exact_code

    smoke_results = {}
    _energy = torch.randn(4, 1024, device=device)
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
def images(device, images_button, mo, model_config, root, storage):
    mo.stop(not images_button.value, mo.md("_Press **Ensure images** (downloads 1.2 GB on first use)._"))
    from lpap.data import ImageSet, ensure_images, load_images

    images_path = ensure_images(root, bucket=storage.images_bucket, remote=storage.images_remote)
    image_set = ImageSet(load_images(images_path), device, normalize=model_config.normalize)
    {"images": image_set.images.shape[0], "train": image_set.train.numel(), "validation": image_set.validation.numel()}
    return (images_path,)


@app.cell
def _(mo):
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
            best_note = f"{best:.5g} @ {best_step:,}" if best_step is not None else f"{best:.5g}"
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
    ## Phase 1 — Exact PCA Teacher
    """)
    phase1_button = mo.ui.run_button(label="Fit Phase 1 PCA")
    phase1_button
    return (phase1_button,)


@app.cell
def run_phase1(device, images_path, mo, phase1_button, root, store):
    mo.stop(not phase1_button.value, mo.md("_Press **Fit Phase 1 PCA**._"))
    from lpap.stages import phase1

    p1_result = phase1.fit(root, run="phase1-pca", upload=store.remote, images_path=images_path, device=device)
    p1_result
    return (p1_result,)


@app.cell
def _(mo):
    mo.md("""
    ## Phase 2 — Additive Lifters + LPAP Joint Training
    """)
    phase2_button = mo.ui.run_button(label="Run Phase 2")
    phase2_button
    return (phase2_button,)


@app.cell
def run_phase2(device, images_path, mo, phase2_button, progress_view, root, store):
    mo.stop(not phase2_button.value, mo.md("_Press **Run Phase 2**._"))
    from lpap.stages import phase2

    p2_result = phase2.train(
        root,
        run="phase2-s0",
        pca_source="phase1-pca",
        upload=store.remote,
        images_path=images_path,
        progress=progress_view("phase2-s0"),
        device=device,
    )
    p2_result
    return (p2_result,)


@app.cell
def _(mo):
    mo.md("""
    ## Phase 3a — Energizer Distillation
    """)
    phase3a_button = mo.ui.run_button(label="Run Phase 3a")
    phase3a_button
    return (phase3a_button,)


@app.cell
def run_phase3a(device, images_path, mo, phase3a_button, progress_view, root, store):
    mo.stop(not phase3a_button.value, mo.md("_Press **Run Phase 3a**._"))
    from lpap.stages import phase3a

    p3a_result = phase3a.train(
        root,
        run="phase3a-s0",
        phase2_source="phase2-s0",
        upload=store.remote,
        images_path=images_path,
        progress=progress_view("phase3a-s0"),
        device=device,
    )
    p3a_result
    return (p3a_result,)


@app.cell
def _(mo):
    mo.md("""
    ## Phase 3b — Raw End-to-End Fine-Tune
    """)
    phase3b_button = mo.ui.run_button(label="Run Phase 3b")
    phase3b_button
    return (phase3b_button,)


@app.cell
def run_phase3b(device, images_path, mo, phase3b_button, progress_view, root, store):
    mo.stop(not phase3b_button.value, mo.md("_Press **Run Phase 3b**._"))
    from lpap.stages import phase3b

    p3b_result = phase3b.train(
        root,
        run="phase3b-s0",
        phase2_source="phase2-s0",
        phase3a_source="phase3a-s0",
        upload=store.remote,
        images_path=images_path,
        progress=progress_view("phase3b-s0"),
        device=device,
    )
    p3b_result
    return (p3b_result,)


@app.cell
def _(mo):
    mo.md("""
    ## Phase 4 (Optional) — Exact-LPAP Backend Polish
    """)
    phase4_button = mo.ui.run_button(label="Run Phase 4")
    phase4_button
    return (phase4_button,)


@app.cell
def run_phase4(device, images_path, mo, phase4_button, progress_view, root, store):
    mo.stop(not phase4_button.value, mo.md("_Press **Run Phase 4**._"))
    from lpap.stages import phase4

    p4_result = phase4.train(
        root,
        run="phase4-s0",
        phase3b_source="phase3b-s0",
        upload=store.remote,
        images_path=images_path,
        progress=progress_view("phase4-s0"),
        device=device,
    )
    p4_result
    return (p4_result,)


if __name__ == "__main__":
    app.run()
