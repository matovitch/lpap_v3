import marimo

__generated_with = "0.25.1"
app = marimo.App(width="full", app_title="LPAP Inspector")


@app.cell
def imports():
    from pathlib import Path

    import marimo as mo
    import torch

    from lpap.inspector import (
        IncompatibleCheckpointError,
        analyze_run,
        default_store,
        fit_or_load_pca_ref,
        inspect_single_image,
        list_available_runs,
        load_local_dataset,
        load_run,
        plot_energy_spectrum,
        plot_rd_curve,
        plot_reconstruction_panel,
        plot_renderer_atoms,
        plot_resolver_diagnostics,
        plot_single_image_deep_dive,
        plot_training_curves,
        rank_samples,
        summary_rows,
    )

    return (
        IncompatibleCheckpointError,
        Path,
        analyze_run,
        default_store,
        fit_or_load_pca_ref,
        inspect_single_image,
        list_available_runs,
        load_local_dataset,
        load_run,
        mo,
        plot_energy_spectrum,
        plot_rd_curve,
        plot_reconstruction_panel,
        plot_renderer_atoms,
        plot_resolver_diagnostics,
        plot_single_image_deep_dive,
        plot_training_curves,
        rank_samples,
        summary_rows,
        torch,
    )


@app.cell
def header(mo):
    refresh_btn = mo.ui.run_button(label="Refresh from HF")
    mo.hstack(
        [
            mo.md(
                "# LPAP Inspector\nClean-core evaluation, rate–distortion vs exact PCA, atoms, and Resolver cascade diagnostics."
            ),
            refresh_btn,
        ],
        justify="space-between",
        align="center",
    )
    return (refresh_btn,)


@app.cell
def setup_data(Path, default_store, fit_or_load_pca_ref, list_available_runs, load_local_dataset):
    # Intentionally independent of refresh_btn: re-listing runs would recreate the
    # Run dropdown and reset the selection to the default.
    _root = Path("lpap_root")
    store = default_store(_root)
    dataset = load_local_dataset(_root)
    pca_ref = fit_or_load_pca_ref(dataset, cache_path=_root / "pca_ref.pt")
    available_runs = list_available_runs(store, include_remote=True)
    return available_runs, dataset, pca_ref, store


@app.cell
def run_controls(available_runs, mo, torch):
    _ckpt_runs = [name for name, files in available_runs.items() if "best.pt" in files or "last.pt" in files]
    _default_run = next((r for r in reversed(_ckpt_runs) if "core" in r), _ckpt_runs[-1] if _ckpt_runs else None)

    run_dropdown = mo.ui.dropdown(
        options=_ckpt_runs,
        value=_default_run,
        label="Run",
    )
    compare_dropdown = mo.ui.dropdown(
        options=["(none)", *_ckpt_runs],
        value="(none)",
        label="Compare run",
    )
    ckpt_dropdown = mo.ui.dropdown(
        options=["best.pt", "last.pt"],
        value="best.pt",
        label="Checkpoint",
    )
    split_dropdown = mo.ui.dropdown(
        options=["validation", "train"],
        value="validation",
        label="Split",
    )
    samples_slider = mo.ui.slider(
        start=64,
        stop=1024,
        step=64,
        value=512,
        label="Samples",
    )
    device_dropdown = mo.ui.dropdown(
        options=["auto", "cuda", "cpu"] if torch.cuda.is_available() else ["cpu"],
        value="auto" if torch.cuda.is_available() else "cpu",
        label="Device",
    )
    mo.hstack(
        [run_dropdown, ckpt_dropdown, compare_dropdown, split_dropdown, samples_slider, device_dropdown],
        wrap=True,
        gap=1.0,
    )
    return (
        ckpt_dropdown,
        compare_dropdown,
        device_dropdown,
        run_dropdown,
        samples_slider,
        split_dropdown,
    )


@app.cell
def evaluate_runs(
    IncompatibleCheckpointError,
    analyze_run,
    ckpt_dropdown,
    compare_dropdown,
    dataset,
    device_dropdown,
    load_run,
    mo,
    pca_ref,
    refresh_btn,
    run_dropdown,
    samples_slider,
    split_dropdown,
    store,
):
    bundle = None
    compare_bundle = None
    load_error = None
    # Refresh only ETag-checks the selected run's files (hub.fetch); does not touch the Run dropdown.
    _refresh = bool(refresh_btn.value)

    _dev = None if device_dropdown.value == "auto" else device_dropdown.value
    if not run_dropdown.value:
        load_error = "No runs with checkpoints found locally or on Hugging Face."
    else:
        try:
            _loaded = load_run(
                store,
                run_dropdown.value,
                checkpoint_name=ckpt_dropdown.value,
                device=_dev,
                refresh=_refresh,
            )
            bundle = analyze_run(
                _loaded,
                dataset,
                pca_ref,
                split=split_dropdown.value,
                n_samples=int(samples_slider.value),
                batch_size=64,
            )
        except (IncompatibleCheckpointError, FileNotFoundError) as exc:
            load_error = str(exc)

        if (
            bundle is not None
            and compare_dropdown.value
            and compare_dropdown.value not in ("(none)", run_dropdown.value)
        ):
            try:
                _cmp_loaded = load_run(
                    store,
                    compare_dropdown.value,
                    checkpoint_name=ckpt_dropdown.value,
                    device=_dev,
                    refresh=_refresh,
                )
                compare_bundle = analyze_run(
                    _cmp_loaded,
                    dataset,
                    pca_ref,
                    split=split_dropdown.value,
                    n_samples=int(samples_slider.value),
                    batch_size=64,
                )
            except (IncompatibleCheckpointError, FileNotFoundError) as exc:
                mo.output.append(mo.callout(mo.md(f"**Compare run skipped:** {exc}"), kind="warn"))

    _banner = None
    if load_error is not None:
        _banner = mo.callout(mo.md(f"**Could not load run:** {load_error}"), kind="warn")
    elif bundle is not None:
        _r = bundle.run
        _best = f"{_r.best_metric * 1e3:.3f}e-3" if _r.best_metric is not None else "n/a"
        _mean_rec = (sum(t.mean_mse for t in bundle.tiers.values()) + bundle.lossless_mean_mse) / (
            len(bundle.tiers) + 1
        )
        _banner = mo.callout(
            mo.md(
                f"**{_r.run_name}** (`{_r.checkpoint_name}`, `{_r.weights_kind}` weights) — step **{_r.step:,}** | "
                f"ckpt best `rec/mean`: **{_best}** | "
                f"evaluated `{bundle.split}` ({len(bundle.sample_indices)} imgs): "
                f"mean rec **{_mean_rec * 1e3:.3f}e-3** | device `{_r.device}`"
            ),
            kind="info",
        )
    _banner
    return bundle, compare_bundle


@app.cell
def tab_controls(bundle, mo):
    _tier_names = list(bundle.tiers.keys()) if bundle is not None else ["c128_k16"]
    _max_sample = max(0, len(bundle.sample_indices) - 1) if bundle is not None else 0
    _max_atom_start = max(0, int(bundle.energies.shape[-1]) - 64) if bundle is not None else 0

    recon_tier = mo.ui.dropdown(options=_tier_names, value=_tier_names[0], label="Sort by tier")
    recon_sort = mo.ui.dropdown(
        options={
            "Biggest LPAP wins over PCA": "lpap_wins",
            "Biggest PCA wins over LPAP": "pca_wins",
            "Worst Resolver penalty": "worst_resolver",
            "Hardest images (highest MSE)": "hardest",
            "Easiest images (lowest MSE)": "easiest",
            "Dataset order": "order",
        },
        value="Biggest LPAP wins over PCA",
        label="Sort order",
    )
    recon_rank_slider = mo.ui.slider(start=0, stop=_max_sample, step=1, value=0, label="Ranked pick")

    atom_preset = mo.ui.dropdown(
        options={
            "Top (0..63)": 0,
            "Upper-mid (192..255)": min(192, _max_atom_start),
            "Mid (384..447)": min(384, _max_atom_start),
            "Lower-mid (640..703)": min(640, _max_atom_start),
            "Smallest / Tail (960..1023)": min(960, _max_atom_start),
        },
        value="Top (0..63)",
        label="Atom rank slice",
    )
    atom_offset = mo.ui.slider(
        start=0, stop=_max_atom_start, step=16, value=0, label="Custom start rank (0 = use preset)"
    )

    res_tier = mo.ui.dropdown(options=_tier_names, value=_tier_names[0], label="Resolver tier")

    dd_tier = mo.ui.dropdown(options=_tier_names, value=_tier_names[0], label="Deep-dive tier")
    dd_sample = mo.ui.number(start=0, stop=_max_sample, step=1, value=0, label="Sample pos (0..S-1)")
    return (
        atom_offset,
        atom_preset,
        dd_sample,
        dd_tier,
        recon_rank_slider,
        recon_sort,
        recon_tier,
        res_tier,
    )


@app.cell
def tab_nav(bundle, mo):
    mo.stop(bundle is None)
    tab_bar = mo.ui.tabs(
        {
            "Overview & R-D": "",
            "Training Curves": "",
            "Reconstructions": "",
            "Energy & Atoms": "",
            "Resolver & Cascades": "",
            "Single-Image Deep Dive": "",
        }
    )
    tab_bar
    return (tab_bar,)


@app.cell
def tab_overview(bundle, compare_bundle, mo, plot_rd_curve, summary_rows, tab_bar):
    mo.stop(bundle is None or tab_bar.value != "Overview & R-D")
    mo.vstack(
        [
            mo.ui.table(summary_rows(bundle), selection=None),
            plot_rd_curve(bundle, compare=compare_bundle),
        ]
    )
    return


@app.cell
def tab_curves(bundle, compare_bundle, mo, plot_training_curves, tab_bar):
    mo.stop(bundle is None or tab_bar.value != "Training Curves")
    if bundle.log_data.series:
        _out = plot_training_curves(
            bundle.log_data,
            run_label=bundle.run.run_name,
            compare_log=compare_bundle.log_data if compare_bundle is not None else None,
            compare_label=compare_bundle.run.run_name if compare_bundle is not None else None,
            tier_names=list(bundle.tiers.keys()),
        )
    else:
        _out = mo.callout(mo.md("No `log.sqlite` found for this run."), kind="neutral")
    _out
    return


@app.cell
def tab_reconstructions(
    bundle,
    mo,
    plot_reconstruction_panel,
    rank_samples,
    recon_rank_slider,
    recon_sort,
    recon_tier,
    tab_bar,
):
    mo.stop(bundle is None or tab_bar.value != "Reconstructions")
    _recon_tier = recon_tier.value if recon_tier.value in bundle.tiers else next(iter(bundle.tiers))
    _order = rank_samples(bundle, _recon_tier, recon_sort.value)
    _pick_pos = int(_order[min(int(recon_rank_slider.value), len(_order) - 1)])
    mo.vstack(
        [
            mo.hstack([recon_tier, recon_sort, recon_rank_slider], wrap=True, gap=1.0),
            mo.md(
                f"Showing rank **#{int(recon_rank_slider.value)}** → local pos `{_pick_pos}` "
                f"(dataset idx `{int(bundle.sample_indices[_pick_pos])}`)"
            ),
            plot_reconstruction_panel(bundle, _pick_pos),
        ]
    )
    return


@app.cell
def tab_energy_atoms(atom_offset, atom_preset, bundle, mo, plot_energy_spectrum, plot_renderer_atoms, tab_bar):
    mo.stop(bundle is None or tab_bar.value != "Energy & Atoms")
    _atom_start = int(atom_offset.value) if int(atom_offset.value) > 0 else int(atom_preset.value)
    mo.vstack(
        [
            plot_energy_spectrum(bundle),
            mo.hstack([atom_preset, atom_offset], wrap=True, gap=1.0),
            plot_renderer_atoms(bundle, start_rank=_atom_start, count=64),
        ]
    )
    return


@app.cell
def tab_resolver(bundle, mo, plot_resolver_diagnostics, res_tier, tab_bar):
    mo.stop(bundle is None or tab_bar.value != "Resolver & Cascades")
    _res_tier = res_tier.value if res_tier.value in bundle.tiers else next(iter(bundle.tiers))
    _t = bundle.tiers[_res_tier]
    _res_summary = mo.md(
        f"**{_res_tier}** — "
        f"Res Acc: **{_t.mean_res_acc * 100:.2f}%** | Res wAcc: **{_t.mean_res_wacc * 100:.2f}%** | "
        f"Surr wAcc: **{_t.mean_surr_wacc * 100:.2f}%** | "
        f"H(dib): **{_t.mean_dib_bits:.3f} b** | "
        f"Same-lane dup collision: **{_t.dup_collision_rate * 100:.2f}%** | "
        f"Resolver penalty: **{(_t.mean_mse - _t.mean_oracle_mse) * 1e3:.3f}e-3**"
    )
    mo.vstack(
        [
            res_tier,
            _res_summary,
            plot_resolver_diagnostics(bundle, _res_tier),
        ]
    )
    return


@app.cell
def tab_deep_dive(bundle, dd_sample, dd_tier, inspect_single_image, mo, plot_single_image_deep_dive, tab_bar):
    mo.stop(bundle is None or tab_bar.value != "Single-Image Deep Dive")
    _dd_tier = dd_tier.value if dd_tier.value in bundle.tiers else next(iter(bundle.tiers))
    _dd = inspect_single_image(bundle, int(dd_sample.value), _dd_tier)
    _dd_summary = mo.md(
        f"**Sample pos `{_dd.sample_pos}` (dataset idx `{_dd.dataset_idx}`, `{_dd.tier_name}`)** — "
        f"LPAP MSE: **{_dd.mse_lpap * 1e3:.3f}e-3** | Oracle: **{_dd.mse_oracle * 1e3:.3f}e-3** | "
        f"Raw scatter: **{_dd.mse_raw_scatter * 1e3:.3f}e-3** | "
        f"PCA@{round(_dd.c_eff)}: **{_dd.mse_pca_ceff * 1e3:.3f}e-3** | "
        f"Res errors: **{_dd.res_errors}** ({_dd.res_acc * 100:.1f}%, wAcc {_dd.res_wacc * 100:.1f}%) | "
        f"Surr misses: **{_dd.surr_misses}** (wAcc {_dd.surr_wacc * 100:.1f}%) | "
        f"H(dib): **{_dd.dib_bits:.2f} b** (max d={_dd.max_dib})"
    )
    _mistakes_block = (
        mo.ui.table(_dd.top_mistakes, selection=None)
        if _dd.top_mistakes
        else mo.callout(mo.md("Zero Resolver errors on this image!"), kind="success")
    )
    mo.vstack(
        [
            mo.hstack([dd_tier, dd_sample], wrap=True, gap=1.0),
            _dd_summary,
            plot_single_image_deep_dive(_dd),
            mo.md("### Top Costliest Resolver Mistakes (Exact Single-Bucket Counterfactual MSE)"),
            _mistakes_block,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
