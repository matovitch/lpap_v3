import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="LPAP v3 Run Inspector")

with app.setup:
    import os
    from pathlib import Path

    import torch

    from lpap.inspector import DEFAULT_LOCAL_ROOT, find_local_images, load_local_dataset, open_local_store

    root = Path(os.environ.get("LPAP_ROOT", str(DEFAULT_LOCAL_ROOT)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = open_local_store(root)
    images_path = find_local_images(root)
    dataset = load_local_dataset(device, root=root, images_path=images_path)


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def render_helpers(mo):
    def render_fig(fig, *, dpi: int = 130):
        """Render a stateless matplotlib Figure to a marimo virtual-file PNG image."""
        import io

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        return mo.image(buf.getvalue(), style={"max-width": "100%", "height": "auto"})

    return (render_fig,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # LPAP v3 — Local Run Inspector

    Pick a run from Hugging Face (or local `/tmp/lpap_local` cache) and press **Inspect run** to compute
    exact LPAP benchmarks vs PCA, stitched training & CE curves, reconstruction galleries, learned energy
    spectra, renderer basis atoms, and single-image deep dives on your local GPU.
    """)
    return


@app.cell(hide_code=True)
def run_discovery(mo):
    refresh_list_button = mo.ui.run_button(label="Refresh run list")
    _gpu = device.type if device.type != "cuda" else f"cuda ({__import__('torch').cuda.get_device_name()})"
    _remote = store.repo_id if store.remote else "offline (no HF token in env or secrets.toml)"
    mo.hstack(
        [
            mo.md(
                f"**Device:** `{_gpu}` · **Store:** `{_remote}` · **Cache:** `{root}` · **Images:** `{images_path.name}`"
            ),
            refresh_list_button,
        ],
        justify="space-between",
        align="center",
    )
    return (refresh_list_button,)


@app.cell(hide_code=True)
def controls(mo, refresh_list_button):
    _ = refresh_list_button.value
    available_runs = store.list_runs(include_remote=True)
    _run_names = sorted(available_runs.keys())
    _phase3b = [name for name in _run_names if name.startswith("phase3b")]
    _default_run = _phase3b[-1] if _phase3b else (_run_names[-1] if _run_names else "")
    _default_cmp = _phase3b[-2] if len(_phase3b) >= 2 and _phase3b[-2] != _default_run else "(none)"

    run_picker = mo.ui.dropdown(
        options=_run_names or ["(no runs found)"],
        value=_default_run or "(no runs found)",
        label="Run",
    )
    checkpoint_picker = mo.ui.dropdown(
        options=["best.pt", "last.pt"],
        value="best.pt",
        label="Checkpoint",
    )
    compare_picker = mo.ui.dropdown(
        options=["(none)", *_run_names],
        value=_default_cmp,
        label="Compare / Stitch parent",
    )
    n_eval_picker = mo.ui.dropdown(
        options={"512 (fast)": 512, "2,048 (default)": 2048, "4,096": 4096, "8,192 (full)": 8192},
        value="2,048 (default)",
        label="Val samples",
    )
    stitch_toggle = mo.ui.checkbox(value=True, label="Stitch curves (parent -> run)")
    force_refresh = mo.ui.checkbox(value=True, label="Check HF for updates")
    inspect_button = mo.ui.run_button(label="Inspect run", kind="success")

    mo.vstack(
        [
            mo.hstack(
                [run_picker, checkpoint_picker, compare_picker, n_eval_picker],
                gap=1.0,
                wrap=True,
                align="end",
            ),
            mo.hstack(
                [stitch_toggle, force_refresh, inspect_button],
                gap=1.2,
                align="center",
            ),
        ],
        gap=0.6,
    )
    return (
        available_runs,
        checkpoint_picker,
        compare_picker,
        force_refresh,
        inspect_button,
        n_eval_picker,
        run_picker,
        stitch_toggle,
    )


@app.cell(hide_code=True)
def load_and_analyze(
    available_runs,
    checkpoint_picker,
    compare_picker,
    force_refresh,
    inspect_button,
    mo,
    n_eval_picker,
    run_picker,
    stitch_toggle,
):
    from lpap.inspector import (
        analyze_energies,
        evaluate_run,
        find_extreme_images,
        load_pca_for_inspection,
        load_run_checkpoint,
        load_run_log,
        stitch_logs,
    )

    mo.stop(
        not inspect_button.value,
        mo.callout(
            mo.md("Select a run above and click **Inspect run** to load artifacts and run local GPU diagnostics."),
            kind="info",
        ),
    )

    _run = run_picker.value
    _ckpt_file = checkpoint_picker.value
    _cmp_run = None if compare_picker.value == "(none)" or compare_picker.value == _run else compare_picker.value
    _n_eval = int(n_eval_picker.value)
    _refresh = bool(force_refresh.value)

    with mo.status.spinner(title=f"Loading {_run} ({_ckpt_file}) & running GPU diagnostics on val[:{_n_eval:,}]..."):
        _files = available_runs.get(_run, [])
        if _ckpt_file not in _files and "pca.pt" in _files:
            _ckpt_file = "pca.pt"

        pca_teacher = load_pca_for_inspection(store, device, refresh=_refresh)

        # Load metric log(s)
        _log_path = store.fetch(_run, "log.sqlite", refresh=_refresh)
        primary_log = load_run_log(_log_path, run=_run) if _log_path is not None else None

        compare_log = None
        if _cmp_run is not None:
            _cmp_log_path = store.fetch(_cmp_run, "log.sqlite", refresh=_refresh)
            if _cmp_log_path is not None:
                compare_log = load_run_log(_cmp_log_path, run=_cmp_run)

        if primary_log is not None and compare_log is not None and stitch_toggle.value:
            stitched_log = stitch_logs([compare_log, primary_log])
            overlay_log = None
        elif primary_log is not None:
            stitched_log = stitch_logs([primary_log])
            overlay_log = stitch_logs([compare_log]) if compare_log is not None else None
        else:
            stitched_log = None
            overlay_log = None

        # Load checkpoint & evaluate
        loaded_run = None
        eval_report = None
        energy_stats = None
        extreme_picks = None
        load_error = None
        try:
            loaded_run = load_run_checkpoint(store, _run, filename=_ckpt_file, device=device, refresh=_refresh)
            if loaded_run.has_codec:
                eval_report = evaluate_run(loaded_run, dataset, n_eval=_n_eval, pca=pca_teacher)
                energy_stats = analyze_energies(loaded_run, dataset, n_eval=_n_eval)
                _tier0_ceff = int(round(eval_report.tiers[0].c_eff))
                extreme_picks = find_extreme_images(
                    loaded_run,
                    dataset,
                    tier=loaded_run.lossy_specs[0].name,
                    pca=pca_teacher,
                    ceff_k=_tier0_ceff,
                    n_eval=_n_eval,
                )
            elif loaded_run.can_energize:
                energy_stats = analyze_energies(loaded_run, dataset, n_eval=_n_eval)
        except FileNotFoundError as exc:
            load_error = str(exc)

        # Optional comparison checkpoint
        compare_loaded = None
        compare_eval = None
        compare_energy = None
        if _cmp_run is not None:
            try:
                compare_loaded = load_run_checkpoint(
                    store, _cmp_run, filename="best.pt", device=device, refresh=_refresh
                )
                if compare_loaded.has_codec:
                    compare_eval = evaluate_run(compare_loaded, dataset, n_eval=_n_eval, pca=pca_teacher)
                    compare_energy = analyze_energies(compare_loaded, dataset, n_eval=_n_eval)
                elif compare_loaded.can_energize:
                    compare_energy = analyze_energies(compare_loaded, dataset, n_eval=_n_eval)
            except FileNotFoundError:
                pass

    analysis = {
        "run": _run,
        "checkpoint": _ckpt_file,
        "compare_run": _cmp_run,
        "n_eval": _n_eval,
        "loaded": loaded_run,
        "compare_loaded": compare_loaded,
        "pca": pca_teacher,
        "primary_log": primary_log,
        "compare_log": compare_log,
        "stitched_log": stitched_log,
        "overlay_log": overlay_log,
        "eval_report": eval_report,
        "compare_eval": compare_eval,
        "energy_stats": energy_stats,
        "compare_energy": compare_energy,
        "extreme_picks": extreme_picks,
        "load_error": load_error,
    }
    return (analysis,)


@app.cell(hide_code=True)
def summary_banner(analysis, mo):
    from lpap.inspector import slot_overlap

    _loaded = analysis["loaded"]
    _eval = analysis["eval_report"]
    _cmp_eval = analysis["compare_eval"]
    _stats = analysis["energy_stats"]
    _cmp_stats = analysis["compare_energy"]

    if analysis["load_error"]:
        mo.callout(mo.md(f"**Note:** {analysis['load_error']} (showing log-only views if available)."), kind="warn")

    _cards = []
    if _eval is not None:
        _delta_str = ""
        if _cmp_eval is not None:
            _pct = 100.0 * (_eval.mean_rec - _cmp_eval.mean_rec) / max(_cmp_eval.mean_rec, 1e-12)
            _delta_str = f" ({_pct:+.1f}% vs {_cmp_eval.run})"
        _cards.append(
            mo.stat(
                value=f"{_eval.mean_rec * 1e3:.3f}",
                label="Mean MSE (×1e-3)",
                caption=f"val[:{_eval.n_eval:,}]{_delta_str}",
                bordered=True,
            )
        )
        _t0 = _eval.tiers[0]
        _pca_cap = ""
        if _t0.pca_at_ceff is not None:
            _p0 = 100.0 * (_t0.rec - _t0.pca_at_ceff) / max(_t0.pca_at_ceff, 1e-12)
            _pca_cap = f"{_p0:+.1f}% vs PCA@{int(round(_t0.c_eff))}"
        _cards.append(
            mo.stat(
                value=f"{_t0.rec * 1e3:.3f}",
                label=f"{_t0.name.split('_')[0]} MSE (×1e-3)",
                caption=f"{_t0.psnr:.2f} dB · {_pca_cap}",
                bordered=True,
            )
        )
        _wacc_vals = [t.surr_wacc for t in _eval.tiers if t.surr_wacc is not None]
        _rwacc_vals = [t.res_wacc for t in _eval.tiers if t.res_wacc is not None]
        if _wacc_vals and _rwacc_vals:
            _cards.append(
                mo.stat(
                    value=f"{min(_wacc_vals) * 100:.2f}% / {min(_rwacc_vals) * 100:.2f}%",
                    label="Min Surr / Res wAcc",
                    caption=f"across {len(_wacc_vals)} lossy tiers",
                    bordered=True,
                )
            )
    if _stats is not None:
        _ov_cap = f"std={_stats.std:.3f} · kurt={_stats.kurtosis:.1f}"
        if _cmp_stats is not None:
            _ov = slot_overlap(_stats, _cmp_stats, 210)
            _ov_cap += f" · top210 overlap={_ov}/210"
        _cards.append(
            mo.stat(
                value=f"{_stats.eff_dim:.1f}",
                label="Energy Eff. Dim",
                caption=_ov_cap,
                bordered=True,
            )
        )

    _header = f"### `{analysis['run']}`"
    if _loaded is not None:
        _step_txt = f" · step `{_loaded.step:,}`" if _loaded.step is not None else ""
        _header += f" (`{_loaded.stage}`, `{_loaded.filename}`{_step_txt})"
    mo.vstack([mo.md(_header), mo.hstack(_cards, widths="equal", gap=0.8)] if _cards else [mo.md(_header)])
    return


@app.cell(hide_code=True)
def interactive_controls(analysis, mo):
    """Lightweight UI controls for the interactive tabs (changing these never re-runs eval)."""
    _loaded = analysis["loaded"]
    _n_eval = analysis["n_eval"]
    _tiers = [s.name for s in _loaded.lossy_specs] if _loaded is not None else ["c128_k16"]

    gallery_preset = mo.ui.dropdown(
        options={
            "First 8 validation images (val[:8])": "first8",
            "Biggest LPAP wins over PCA": "wins",
            "Biggest PCA wins over LPAP": "losses",
            "Hardest images (highest MSE)": "hardest",
            "Easiest images (lowest MSE)": "easiest",
            "Custom offset": "custom",
        },
        value="First 8 validation images (val[:8])",
        label="Gallery selection",
    )
    gallery_offset = mo.ui.slider(0, max(0, _n_eval - 8), step=8, value=0, label="Custom val offset")
    atom_rank_slider = mo.ui.slider(0, 1023, step=1, value=128, label="Atom rank (0 = highest RMS)")
    atom_sigma_slider = mo.ui.slider(0.5, 5.0, step=0.5, value=2.5, label="Perturbation (±σ)")
    resolver_tier_picker = mo.ui.dropdown(options=_tiers, value=_tiers[0], label="Inspect top error lanes for tier")
    deep_dive_tier = mo.ui.dropdown(options=_tiers, value=_tiers[0], label="Deep-dive tier")
    deep_dive_index = mo.ui.slider(0, max(0, _n_eval - 1), step=1, value=0, label="val[i] index")
    return (
        atom_rank_slider,
        atom_sigma_slider,
        deep_dive_index,
        deep_dive_tier,
        gallery_offset,
        gallery_preset,
        resolver_tier_picker,
    )


@app.cell(hide_code=True)
def tab_bar(analysis, mo):
    _ = analysis
    TAB_OVERVIEW = "Overview & R-D"
    TAB_CURVES = "Curves & CEs"
    TAB_RECON = "Reconstructions"
    TAB_ENERGIES = "Energies & Atoms"
    TAB_RESOLVER = "Resolver & Lanes"
    TAB_DEEP_DIVE = "Deep Dive"

    active_tab = mo.ui.tabs(
        {
            TAB_OVERVIEW: mo.md(""),
            TAB_CURVES: mo.md(""),
            TAB_RECON: mo.md(""),
            TAB_ENERGIES: mo.md(""),
            TAB_RESOLVER: mo.md(""),
            TAB_DEEP_DIVE: mo.md(""),
        },
        value=TAB_OVERVIEW,
    )
    active_tab
    return (
        TAB_CURVES,
        TAB_DEEP_DIVE,
        TAB_ENERGIES,
        TAB_OVERVIEW,
        TAB_RECON,
        TAB_RESOLVER,
        active_tab,
    )


@app.cell(hide_code=True)
def dashboard(
    TAB_CURVES,
    TAB_DEEP_DIVE,
    TAB_ENERGIES,
    TAB_OVERVIEW,
    TAB_RECON,
    TAB_RESOLVER,
    active_tab,
    curves_view,
    deep_dive_view,
    energy_view,
    overview_view,
    recon_view,
    resolver_view,
):
    {
        TAB_OVERVIEW: overview_view,
        TAB_CURVES: curves_view,
        TAB_RECON: recon_view,
        TAB_ENERGIES: energy_view,
        TAB_RESOLVER: resolver_view,
        TAB_DEEP_DIVE: deep_dive_view,
    }[active_tab.value]
    return


@app.cell(hide_code=True)
def tab_overview(TAB_OVERVIEW, active_tab, analysis, mo, render_fig):
    from lpap.inspector import plot_rate_distortion

    if active_tab.value != TAB_OVERVIEW:
        overview_view = None
    else:
        _eval = analysis["eval_report"]
        _cmp = analysis["compare_eval"]
        if _eval is None:
            overview_view = mo.md("_No full-codec checkpoint loaded for evaluation._")
        else:
            _rows = [
                "| Tier | C | C_eff | dib_bits | MSE (×1e-3) | PSNR (dB) | PCA@C | PCA@C_eff | Δ vs PCA@C_eff | Surr Acc / wAcc | Res Acc / wAcc |"
                + (f" {_cmp.run} |" if _cmp is not None else ""),
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if _cmp is not None else ""),
            ]
            for _t in _eval.tiers:
                _dib = f"{_t.dib_bits:.2f}" if _t.dib_bits is not None else "—"
                _pc = f"{_t.pca_at_c * 1e3:.3f}" if _t.pca_at_c is not None else "—"
                _pce = f"{_t.pca_at_ceff * 1e3:.3f}" if _t.pca_at_ceff is not None else "—"
                if _t.pca_at_ceff is not None and _t.pca_at_ceff > 0:
                    _dp = 100.0 * (_t.rec - _t.pca_at_ceff) / _t.pca_at_ceff
                    _delta = f"**{_dp:+.1f}%**"
                else:
                    _delta = "—"
                _sa = (
                    f"{_t.surr_acc * 100:.1f}% / {_t.surr_wacc * 100:.2f}%"
                    if _t.surr_acc is not None and _t.surr_wacc is not None
                    else "—"
                )
                _ra = (
                    f"{_t.res_acc * 100:.1f}% / {_t.res_wacc * 100:.2f}%"
                    if _t.res_acc is not None and _t.res_wacc is not None
                    else "—"
                )
                _cmp_col = ""
                if _cmp is not None:
                    try:
                        _ct = _cmp.tier(_t.name)
                        _cmp_col = f" {_ct.rec * 1e3:.3f} |"
                    except KeyError:
                        _cmp_col = " — |"
                _rows.append(
                    f"| `{_t.name}` | {_t.bucket_count} | {_t.c_eff:.1f} | {_dib} | **{_t.rec * 1e3:.3f}** | "
                    f"{_t.psnr:.2f} | {_pc} | {_pce} | {_delta} | {_sa} | {_ra} |{_cmp_col}"
                )
            _mean_pc = f"{_eval.pca_mean_at_c * 1e3:.3f}" if _eval.pca_mean_at_c is not None else "—"
            _mean_pce = f"{_eval.pca_mean_at_ceff * 1e3:.3f}" if _eval.pca_mean_at_ceff is not None else "—"
            _mean_cmp = f" {_cmp.mean_rec * 1e3:.3f} |" if _cmp is not None else ""
            _rows.append(
                f"| **mean** | — | — | — | **{_eval.mean_rec * 1e3:.3f}** | — | {_mean_pc} | {_mean_pce} | — | — | — |{_mean_cmp}"
            )

            _rd_img = render_fig(plot_rate_distortion(_eval, compare=_cmp))
            overview_view = mo.vstack(
                [
                    mo.md(f"#### Exact Evaluation on `val[:{_eval.n_eval:,}]`\n\n" + "\n".join(_rows)),
                    _rd_img,
                ],
                gap=1.0,
            )
    return (overview_view,)


@app.cell(hide_code=True)
def tab_curves(TAB_CURVES, active_tab, analysis, mo, render_fig):
    import json as _json

    from lpap.inspector import plot_training_curves

    if active_tab.value != TAB_CURVES:
        curves_view = None
    else:
        _stitched = analysis["stitched_log"]
        _primary = analysis["primary_log"]
        if _stitched is None or not _stitched.series:
            curves_view = mo.md("_No `log.sqlite` found for this run._")
        else:
            _img = render_fig(
                plot_training_curves(
                    _stitched,
                    eval_report=analysis["eval_report"],
                    compare=analysis["overlay_log"],
                )
            )
            _ce_lines = []
            _rec_s, _rec_v = _primary.get("train", "loss/rec") if _primary else (None, None)
            _sce_s, _sce_v = _primary.get("train", "loss/surr_ce") if _primary else (None, None)
            _rce_s, _rce_v = _primary.get("train", "loss/res_ce") if _primary else (None, None)
            if _primary is not None and _sce_v is not None and _sce_v.size and _rce_v.size:
                _ce_weight = float(_primary.latest_config.get("ce_weight", 0.05))
                _rec_last = float(_rec_v[-1]) if _rec_v is not None and _rec_v.size else 0.0
                _ce_term = _ce_weight * (float(_sce_v[-1]) + float(_rce_v[-1]))
                _tot = max(_rec_last + _ce_term, 1e-12)
                _ce_lines.append(
                    f"**Latest loss balance (step `{int(_sce_s[-1]):,}`):** "
                    f"`loss/rec = {_rec_last:.5f}` ({100 * _rec_last / _tot:.1f}%) · "
                    f"`{_ce_weight} * (surr_ce + res_ce) = {_ce_term:.5f}` ({100 * _ce_term / _tot:.1f}%) · "
                    f"`surr_ce = {float(_sce_v[-1]):.4f}`, `res_ce = {float(_rce_v[-1]):.4f}`"
                )
            _cfg_acc = (
                mo.accordion(
                    {
                        f"Latest session config ({_primary.run}, {len(_primary.sessions)} session(s))": mo.md(
                            f"```json\n{_json.dumps(_primary.latest_config, indent=2)}\n```"
                        )
                    }
                )
                if _primary is not None
                else mo.md("")
            )
            curves_view = mo.vstack(
                [_img, mo.md("\n\n".join(_ce_lines)) if _ce_lines else mo.md(""), _cfg_acc],
                gap=0.8,
            )
    return (curves_view,)


@app.cell(hide_code=True)
def tab_reconstructions(
    TAB_RECON,
    active_tab,
    analysis,
    gallery_offset,
    gallery_preset,
    mo,
    render_fig,
):
    from lpap.inspector import plot_reconstruction_gallery

    if active_tab.value != TAB_RECON:
        recon_view = None
    else:
        _loaded = analysis["loaded"]
        _picks = analysis["extreme_picks"]
        _eval = analysis["eval_report"]
        if _loaded is None or not _loaded.has_codec:
            recon_view = mo.md("_Full codec checkpoint required for reconstruction gallery._")
        else:
            _mode = gallery_preset.value
            if _mode == "wins" and _picks is not None:
                _indices = list(_picks.biggest_wins_vs_pca)
                _title = f"{_loaded.run} — Biggest LPAP wins over PCA@{_picks.ceff_k} (MSE × 1e-3)"
            elif _mode == "losses" and _picks is not None:
                _indices = list(_picks.biggest_losses_vs_pca)
                _title = f"{_loaded.run} — Biggest PCA@{_picks.ceff_k} wins over LPAP (MSE × 1e-3)"
            elif _mode == "hardest" and _picks is not None:
                _indices = list(_picks.hardest)
                _title = f"{_loaded.run} — Hardest validation images (highest MSE × 1e-3)"
            elif _mode == "easiest" and _picks is not None:
                _indices = list(_picks.easiest)
                _title = f"{_loaded.run} — Easiest validation images (lowest MSE × 1e-3)"
            elif _mode == "custom":
                _start = int(gallery_offset.value)
                _indices = list(range(_start, min(_start + 8, analysis["n_eval"])))
                _title = f"{_loaded.run} — Validation slice val[{_start}:{_start + len(_indices)}] (MSE × 1e-3)"
            else:
                _indices = list(range(8))
                _title = f"{_loaded.run} — Standard val[:8] reconstructions (MSE × 1e-3)"

            _ceff_k = int(round(_eval.tiers[0].c_eff)) if _eval is not None else None
            _img = render_fig(
                plot_reconstruction_gallery(
                    _loaded,
                    dataset,
                    _indices,
                    pca=analysis["pca"],
                    ceff_k=_ceff_k,
                    title=_title,
                )
            )
            _controls = mo.hstack(
                [gallery_preset, gallery_offset] if _mode == "custom" else [gallery_preset],
                gap=1.0,
                align="end",
            )
            recon_view = mo.vstack([_controls, _img], gap=0.8)
    return (recon_view,)


@app.cell(hide_code=True)
def tab_energies_static(TAB_ENERGIES, active_tab, analysis, render_fig):
    from lpap.inspector import plot_energy_gallery, plot_energy_spectrum_and_atoms

    if active_tab.value != TAB_ENERGIES:
        energy_static_imgs = None
    else:
        _loaded = analysis["loaded"]
        _stats = analysis["energy_stats"]
        if _loaded is None or _stats is None:
            energy_static_imgs = None
        else:
            energy_static_imgs = (
                render_fig(plot_energy_spectrum_and_atoms(_loaded, _stats, compare_stats=analysis["compare_energy"])),
                render_fig(plot_energy_gallery(_loaded, _stats, dataset, list(range(8)))),
            )
    return (energy_static_imgs,)


@app.cell(hide_code=True)
def tab_energies(
    TAB_ENERGIES,
    active_tab,
    analysis,
    atom_rank_slider,
    atom_sigma_slider,
    deep_dive_index,
    energy_static_imgs,
    mo,
    render_fig,
):
    from lpap.inspector import plot_atom_inspector

    if active_tab.value != TAB_ENERGIES:
        energy_view = None
    else:
        _loaded = analysis["loaded"]
        _stats = analysis["energy_stats"]
        if _loaded is None or _stats is None or energy_static_imgs is None:
            energy_view = mo.md("_Energizer or lifter weights required for energy inspection._")
        else:
            _spec_img, _gal_img = energy_static_imgs
            _items = [_spec_img]
            if _loaded.renderer is not None:
                _atom_img = render_fig(
                    plot_atom_inspector(
                        _loaded,
                        _stats,
                        dataset,
                        int(atom_rank_slider.value),
                        val_position=int(deep_dive_index.value),
                        sigma_scale=float(atom_sigma_slider.value),
                    )
                )
                _items.append(mo.md("#### Interactive Basis Atom Explorer"))
                _items.append(mo.hstack([atom_rank_slider, atom_sigma_slider], gap=1.2, align="end"))
                _items.append(_atom_img)
            _items.append(mo.md("#### Energy & Restoration Gallery (`val[:8]`)"))
            _items.append(_gal_img)
            energy_view = mo.vstack(_items, gap=1.0)
    return (energy_view,)


@app.cell(hide_code=True)
def tab_resolver_compute(TAB_RESOLVER, active_tab, analysis, mo, render_fig):
    from lpap.inspector import (
        audit_lane_geometry,
        plot_lane_geometry_and_sudoku,
        plot_resolver_error_breakdown,
        plot_resolver_error_by_rank,
        run_resolver_diagnostics,
    )

    if active_tab.value != TAB_RESOLVER:
        resolver_bundle = None
    else:
        _loaded = analysis["loaded"]
        _cmp_loaded = analysis["compare_loaded"]
        _n_eval = analysis["n_eval"]
        if _loaded is None or not _loaded.can_energize:
            resolver_bundle = None
        else:
            with mo.status.spinner(
                title=f"Running Resolver error, lane geometry & Sudoku audits on val[:{_n_eval:,}]..."
            ):
                _errors = None
                _sudoku = None
                _cmp_errors = None
                _cmp_geom = None
                _cmp_sudoku = None
                if _loaded.has_codec:
                    _diag = run_resolver_diagnostics(_loaded, dataset, n_eval=_n_eval)
                    _errors, _geom, _sudoku = _diag.errors, _diag.geometry, _diag.sudoku
                else:
                    _geom = audit_lane_geometry(_loaded, dataset, n_eval=_n_eval)

                if _cmp_loaded is not None and _cmp_loaded.can_energize:
                    if _cmp_loaded.has_codec:
                        _cdiag = run_resolver_diagnostics(_cmp_loaded, dataset, n_eval=_n_eval)
                        _cmp_errors, _cmp_geom, _cmp_sudoku = _cdiag.errors, _cdiag.geometry, _cdiag.sudoku
                    else:
                        _cmp_geom = audit_lane_geometry(_cmp_loaded, dataset, n_eval=_n_eval)

                _err_img = (
                    render_fig(plot_resolver_error_breakdown(_errors, compare=_cmp_errors))
                    if _errors is not None
                    else None
                )
                _rank_img = (
                    render_fig(plot_resolver_error_by_rank(_errors, compare=_cmp_errors))
                    if _errors is not None
                    else None
                )
                _geom_img = render_fig(
                    plot_lane_geometry_and_sudoku(
                        _geom,
                        _sudoku,
                        compare_geom=_cmp_geom,
                        compare_sudoku=_cmp_sudoku,
                    )
                )
                resolver_bundle = {
                    "errors": _errors,
                    "geometry": _geom,
                    "sudoku": _sudoku,
                    "compare_errors": _cmp_errors,
                    "compare_geometry": _cmp_geom,
                    "compare_sudoku": _cmp_sudoku,
                    "err_img": _err_img,
                    "rank_img": _rank_img,
                    "geom_img": _geom_img,
                }
    return (resolver_bundle,)


@app.cell(hide_code=True)
def tab_resolver(TAB_RESOLVER, active_tab, mo, resolver_bundle, resolver_tier_picker):
    if active_tab.value != TAB_RESOLVER:
        resolver_view = None
    elif resolver_bundle is None:
        resolver_view = mo.md("_Energizer or full codec checkpoint required for Resolver & lane diagnostics._")
    else:
        _errors = resolver_bundle["errors"]
        _geom = resolver_bundle["geometry"]
        _sudoku = resolver_bundle["sudoku"]
        _items = []

        # Headline KPI cards
        _cards = []
        if _errors is not None and _errors.tiers:
            _occ1_shares = [f"{t.category('occ1').true_e2_share * 100:.0f}%" for t in _errors.tiers]
            _cards.append(
                mo.stat(
                    value=" / ".join(_occ1_shares),
                    label="occ=1 Share of True ‖Δe‖²",
                    caption="across tiers (true energy MSE, not naive a²)",
                    bordered=True,
                )
            )
            _pigeons = [t.category("occ2_pigeonhole").lane_events for t in _errors.tiers]
            _cards.append(
                mo.stat(
                    value=f"{sum(_pigeons):,}",
                    label="Pigeonhole Violations",
                    caption=" / ".join(
                        f"{t.name.split('_')[0]}:{p:,}" for t, p in zip(_errors.tiers, _pigeons, strict=True)
                    ),
                    bordered=True,
                )
            )
        if _sudoku is not None and _sudoku.tiers:
            _rescues = [
                f"{t.linear_rescue_occ1 * 100:.0f}%" if t.linear_rescue_occ1 is not None else "—" for t in _sudoku.tiers
            ]
            _cards.append(
                mo.stat(
                    value=" / ".join(_rescues),
                    label="Linear Sudoku Rescue (occ=1)",
                    caption=f"mean LOO R²={_sudoku.mean_r2:.2f} (train[:{_sudoku.n_train:,}])",
                    bordered=True,
                )
            )
        if _geom.tiers:
            _best_g = min(_geom.tiers, key=lambda t: t.collision_score_ratio)
            _max_c = max(_geom.tiers, key=lambda t: t.same_lane_top_corr)
            _cards.append(
                mo.stat(
                    value=f"{_best_g.collision_score_ratio:.2f}× ({_best_g.name.split('_')[0]})",
                    label="Best Collision Avoidance",
                    caption=(
                        f"p{_best_g.collision_score_pct:.0f} vs rand · "
                        f"same-lane corr {_max_c.same_lane_top_corr:+.2f} vs {_geom.global_top_corr:+.3f}"
                    ),
                    bordered=True,
                )
            )
        if _cards:
            _items.append(mo.hstack(_cards, widths="equal", gap=0.8))

        # Section 1: Resolver true energy MSE breakdown
        if _errors is not None and resolver_bundle["err_img"] is not None:
            _items.append(mo.md("#### 1. True Energy MSE Error Decomposition (`‖dec_e − oracle_e‖²`)"))
            _items.append(resolver_bundle["err_img"])
            _err_rows = [
                "| Tier | Hard / Soft `‖Δe‖²` (×1e-3) | 1st-err rank (med / p10) | occ=1 | occ=2 3rd-probe | occ=2 pigeonhole | occ=2 opp-swap | occ=2 same-swap | occ≥3 | occ=1 rank (true → pred) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for _t in _errors.tiers:
                _c = _t.category
                _fer_str = (
                    f"**#{_t.first_err_rank_median:.0f}** / #{_t.first_err_rank_p10:.0f}"
                    if _t.first_err_rank_median is not None and _t.first_err_rank_p10 is not None
                    else "none"
                )
                _err_rows.append(
                    f"| `{_t.name}` | **{_t.hard_energy_mse * 1e3:.3f}** / {_t.soft_energy_mse * 1e3:.3f} | "
                    f"{_fer_str} | "
                    f"**{_c('occ1').true_e2_share * 100:.1f}%** ({_c('occ1').lane_events:,}) | "
                    f"{_c('occ2_third_probe').true_e2_share * 100:.1f}% ({_c('occ2_third_probe').lane_events:,}) | "
                    f"{_c('occ2_pigeonhole').true_e2_share * 100:.1f}% ({_c('occ2_pigeonhole').lane_events:,}) | "
                    f"{_c('occ2_swap_opp').true_e2_share * 100:.1f}% ({_c('occ2_swap_opp').lane_events:,}) | "
                    f"{_c('occ2_swap_same').true_e2_share * 100:.1f}% ({_c('occ2_swap_same').lane_events:,}) | "
                    f"{_c('occ3plus').true_e2_share * 100:.1f}% ({_c('occ3plus').lane_events:,}) | "
                    f"{_t.occ1_true_median_rank:.0f} → **{_t.occ1_pred_median_rank:.0f}** ({_t.occ1_pred_top_quarter_share * 100:.0f}% top-Q1) |"
                )
            _items.append(mo.md("\n".join(_err_rows)))

        # Section 2: Resolver error heatmap & histograms by bucket |amp| rank
        if _errors is not None and resolver_bundle["rank_img"] is not None:
            _items.append(mo.md("#### 2. Resolver Errors by Bucket `|amp|` Rank (Heatmap & Histograms)"))
            _items.append(resolver_bundle["rank_img"])

        # Section 3: Lane Geometry & Sudoku Headroom
        _items.append(mo.md("#### 3. Permutation Co-Adaptation & Linear Sudoku Headroom"))
        _items.append(resolver_bundle["geom_img"])
        _g_rows = [
            "| Tier | Top-M colliding pairs (actual / rand) | Collision score (pct) | Same-lane corr (top-K / all) | Cross-tier shared | Res vs Lin occ=1 | Lin rescue occ=1 | Lin rescue occ=2 (same / opp) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _gt in _geom.tiers:
            _m_str = ", ".join(f"@{m}:{act}/{exp:.1f}" for m, act, exp in _gt.top_m_collisions)
            _st = _sudoku.tier(_gt.name) if _sudoku is not None else None
            if _st is not None:
                _acc_str = f"{_st.resolver_occ1_acc * 100:.1f}% vs {_st.linear_occ1_acc * 100:.1f}%"
                _r1 = f"**{_st.linear_rescue_occ1 * 100:.1f}%**" if _st.linear_rescue_occ1 is not None else "—"
                _rs = f"{_st.linear_rescue_occ2_same * 100:.0f}%" if _st.linear_rescue_occ2_same is not None else "—"
                _ro = f"{_st.linear_rescue_occ2_opp * 100:.0f}%" if _st.linear_rescue_occ2_opp is not None else "—"
                _r2 = f"{_rs} / {_ro}"
            else:
                _acc_str = _r1 = _r2 = "—"
            _g_rows.append(
                f"| `{_gt.name}` | {_m_str} | **{_gt.collision_score_ratio:.2f}×** (p{_gt.collision_score_pct:.0f}) | "
                f"**{_gt.same_lane_top_corr:+.2f}** / {_gt.same_lane_all_corr:+.2f} | "
                f"{_gt.cross_tier_shared_top_pairs} | {_acc_str} | {_r1} | {_r2} |"
            )
        _items.append(
            mo.md(
                f"_Global top-{_geom.top_k} baseline corr = `{_geom.global_top_corr:+.3f}` "
                f"(`|corr| = {_geom.global_top_abs_corr:.3f}`)._\n\n" + "\n".join(_g_rows)
            )
        )

        # Section 4: Interactive per-tier top error lanes & worst validation indices
        if _errors is not None and _errors.tiers:
            try:
                _sel = _errors.tier(resolver_tier_picker.value)
            except KeyError:
                _sel = _errors.tiers[0]
            _lane_rows = [
                "| Rank | Lane | True `‖Δe‖²` share | Naive `a²` share | Error events | Top-2 RMS slots (ranks) | Top-pair corr |",
                "|---:|---:|---:|---:|---:|---|---:|",
            ]
            for _rk, _ln in enumerate(_sel.top_lanes, start=1):
                _slot_str = ", ".join(f"{s} (#{r})" for s, r in zip(_ln.top_slots, _ln.top_ranks, strict=True))
                _corr_str = f"{_ln.top_pair_corr:+.2f}" if _ln.top_pair_corr is not None else "—"
                _lane_rows.append(
                    f"| {_rk} | `{_ln.lane}` | **{_ln.true_e2_share * 100:.2f}%** | {_ln.naive_a2_share * 100:.2f}% | "
                    f"{_ln.error_events:,} | {_slot_str} | {_corr_str} |"
                )
            _items.append(mo.md("#### 4. Top Error Lanes & Worst Images (by True `‖Δe‖²`)"))
            _items.append(
                mo.hstack(
                    [
                        resolver_tier_picker,
                        mo.md(
                            f"**Top-10 lanes share:** `{_sel.top10_lane_e2_share * 100:.1f}%` · "
                            f"**Worst `val[i]` (try in Deep Dive):** `{list(_sel.worst_val_indices)}`"
                        ),
                    ],
                    gap=1.2,
                    align="end",
                    wrap=True,
                )
            )
            _items.append(mo.md("\n".join(_lane_rows)))

        resolver_view = mo.vstack(_items, gap=1.0)
    return (resolver_view,)


@app.cell(hide_code=True)
def tab_deep_dive(
    TAB_DEEP_DIVE,
    active_tab,
    analysis,
    deep_dive_index,
    deep_dive_tier,
    mo,
    render_fig,
):
    from lpap.inspector import plot_single_image_deep_dive

    if active_tab.value != TAB_DEEP_DIVE:
        deep_dive_view = None
    else:
        _loaded = analysis["loaded"]
        _stats = analysis["energy_stats"]
        _eval = analysis["eval_report"]
        _picks = analysis["extreme_picks"]
        if _loaded is None or _stats is None or not _loaded.has_codec:
            deep_dive_view = mo.md("_Full codec checkpoint required for single-image deep dive._")
        else:
            _tier = deep_dive_tier.value
            _ceff_k = None
            if _eval is not None:
                try:
                    _ceff_k = int(round(_eval.tier(_tier).c_eff))
                except KeyError:
                    _ceff_k = None
            _img = render_fig(
                plot_single_image_deep_dive(
                    _loaded,
                    _stats,
                    dataset,
                    int(deep_dive_index.value),
                    tier=_tier,
                    pca=analysis["pca"],
                    ceff_k=_ceff_k,
                )
            )
            _hints = ""
            if _picks is not None:
                _hints = (
                    f"**Quick indices to try:** "
                    f"biggest LPAP wins `{list(_picks.biggest_wins_vs_pca[:5])}` · "
                    f"biggest PCA wins `{list(_picks.biggest_losses_vs_pca[:5])}` · "
                    f"hardest `{list(_picks.hardest[:5])}` · "
                    f"easiest `{list(_picks.easiest[:5])}`"
                )
            deep_dive_view = mo.vstack(
                [
                    mo.hstack([deep_dive_index, deep_dive_tier], gap=1.2, align="end"),
                    mo.md(_hints) if _hints else mo.md(""),
                    _img,
                ],
                gap=0.8,
            )
    return (deep_dive_view,)


if __name__ == "__main__":
    app.run()
