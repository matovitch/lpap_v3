"""Standalone Matplotlib figure builders for the LPAP inspector."""

from __future__ import annotations

import math
from typing import Any

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from lpap.data import hilbert_unflatten
from lpap.inspector.analyze import InspectionBundle, SingleImageDeepDive, compute_renderer_atoms
from lpap.inspector.load import RunLogData

matplotlib.use("Agg", force=False)

TIER_COLORS = {
    "c128_k16": "#2563eb",
    "c256_k24": "#7c3aed",
    "c512_k32": "#059669",
    "lossless": "#d97706",
}


def _style_ax(ax: Any, *, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)


def plot_rd_curve(bundle: InspectionBundle, compare: InspectionBundle | None = None) -> Figure:
    """Rate–Distortion curve: LPAP & Oracle vs continuous exact PCA@k."""
    fig = Figure(figsize=(11.5, 4.4), dpi=120)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.45, 1.0]})

    ks = np.arange(1, len(bundle.pca_curve) + 1)
    mask = ks <= min(768, len(ks))
    ax1.plot(ks[mask], bundle.pca_curve[mask] * 1e3, color="#64748b", lw=2.0, label="Exact PCA@k")

    c_effs = [t.mean_c_eff for t in bundle.tiers.values()]
    mses = [t.mean_mse * 1e3 for t in bundle.tiers.values()]
    oracles = [t.mean_oracle_mse * 1e3 for t in bundle.tiers.values()]
    ax1.plot(c_effs, mses, "-o", color="#2563eb", lw=2.2, ms=7, label=f"{bundle.run.run_name} (rec)")
    ax1.plot(c_effs, oracles, "--s", color="#10b981", lw=1.6, ms=5.5, label=f"{bundle.run.run_name} (oracle)")

    for t in bundle.tiers.values():
        ax1.annotate(
            f"{t.name}\n({t.delta_vs_pca_pct:+.1f}%)",
            (t.mean_c_eff, t.mean_mse * 1e3),
            textcoords="offset points",
            xytext=(6, 8),
            fontsize=8,
            color="#1e3a8a",
        )

    if compare is not None:
        c2 = [t.mean_c_eff for t in compare.tiers.values()]
        m2 = [t.mean_mse * 1e3 for t in compare.tiers.values()]
        ax1.plot(c2, m2, "-^", color="#dc2626", lw=1.9, ms=6.5, label=f"{compare.run.run_name} (rec)")

    ax1.set_yscale("log")
    ax1.set_xlabel("Effective rate $C_{\\mathrm{eff}} = C \\cdot (16 + H(\\mathrm{dib})) / 16$")
    ax1.set_ylabel("Reconstruction MSE ($\\times 10^{-3}$, log scale)")
    ax1.set_title("Rate–Distortion vs Exact PCA")
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1)

    # Panel 2: Error decomposition per tier.
    names = list(bundle.tiers.keys())
    x = np.arange(len(names))
    oracle_vals = np.array([bundle.tiers[n].mean_oracle_mse * 1e3 for n in names])
    res_gap_vals = np.array([(bundle.tiers[n].mean_mse - bundle.tiers[n].mean_oracle_mse) * 1e3 for n in names])
    pca_vals = np.array([bundle.tiers[n].pca_at_mean_ceff_mse * 1e3 for n in names])

    w = 0.36
    ax2.bar(x - w / 2, oracle_vals, width=w, color="#10b981", label="LPAP Oracle")
    ax2.bar(
        x - w / 2, np.maximum(res_gap_vals, 0.0), bottom=oracle_vals, width=w, color="#f59e0b", label="Resolver penalty"
    )
    ax2.bar(x + w / 2, pca_vals, width=w, color="#94a3b8", label="PCA@C_eff")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel("MSE ($\\times 10^{-3}$)")
    ax2.set_title("Oracle vs Resolver Penalty vs PCA")
    ax2.legend(frameon=False, fontsize=8.5)
    _style_ax(ax2)

    fig.tight_layout()
    return fig


def plot_training_curves(
    log_data: RunLogData,
    *,
    run_label: str = "run",
    compare_log: RunLogData | None = None,
    compare_label: str | None = None,
    tier_names: list[str] | None = None,
) -> Figure:
    """2×2 dashboard of validation MSE, accuracies, DIB entropy, and losses/grad norms."""
    tiers = tier_names or ["c128_k16", "c256_k24", "c512_k32"]
    fig = Figure(figsize=(12.0, 7.6), dpi=120)
    axes = fig.subplots(2, 2)
    ax_mse, ax_acc, ax_dib, ax_loss = axes.flat

    # 1. Val rec MSE per tier + mean.
    for name in [*tiers, "lossless"]:
        s = log_data.get("validation", f"rec/{name}")
        if s is not None:
            ax_mse.plot(s[0], s[1] * 1e3, color=TIER_COLORS.get(name, "#334155"), lw=1.7, label=name)
        if compare_log is not None:
            s2 = compare_log.get("validation", f"rec/{name}")
            if s2 is not None:
                ax_mse.plot(s2[0], s2[1] * 1e3, color=TIER_COLORS.get(name, "#334155"), lw=1.2, ls="--", alpha=0.65)
    mean_s = log_data.get("validation", "rec/mean")
    if mean_s is not None:
        ax_mse.plot(mean_s[0], mean_s[1] * 1e3, color="#0f172a", lw=2.2, label=f"mean ({run_label})")
    raw_s = log_data.get("validation", "raw/rec/mean")
    if raw_s is not None:
        ax_mse.plot(raw_s[0], raw_s[1] * 1e3, color="#94a3b8", lw=1.2, ls=":", label="raw (pre-EMA)")
    if compare_log is not None:
        m2 = compare_log.get("validation", "rec/mean")
        if m2 is not None:
            ax_mse.plot(m2[0], m2[1] * 1e3, color="#dc2626", lw=1.8, ls="--", label=f"mean ({compare_label or 'cmp'})")
    ax_mse.set_yscale("log")
    ax_mse.set_title("Validation Reconstruction MSE ($\\times 10^{-3}$)")
    ax_mse.set_xlabel("Step")
    ax_mse.legend(frameon=False, fontsize=7.5, ncol=2)
    _style_ax(ax_mse)

    # 2. Resolver acc & wAcc + Surrogate wAcc.
    for name in tiers:
        color = TIER_COLORS.get(name, "#334155")
        s_acc = log_data.get("validation", f"res_acc/{name}")
        s_wacc = log_data.get("validation", f"res_wacc/{name}")
        s_swacc = log_data.get("validation", f"surr_wacc/{name}")
        if s_acc is not None:
            ax_acc.plot(s_acc[0], s_acc[1] * 100, color=color, lw=1.8, label=f"{name} res_acc")
        if s_wacc is not None:
            ax_acc.plot(s_wacc[0], s_wacc[1] * 100, color=color, lw=1.2, ls="--", alpha=0.8)
        if s_swacc is not None:
            ax_acc.plot(s_swacc[0], s_swacc[1] * 100, color=color, lw=1.0, ls=":", alpha=0.7)
        if compare_log is not None:
            c_acc = compare_log.get("validation", f"res_acc/{name}")
            if c_acc is not None:
                ax_acc.plot(c_acc[0], c_acc[1] * 100, color=color, lw=1.1, ls="-.", alpha=0.55)
    ax_acc.set_title("Val Accuracies (solid=res_acc, dashed=res_wacc, dotted=surr_wacc)")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("%")
    ax_acc.legend(frameon=False, fontsize=7.5)
    _style_ax(ax_acc)

    # 3. H(dib) bits over training.
    for name in tiers:
        color = TIER_COLORS.get(name, "#334155")
        s_dib = log_data.get("validation", f"dib_bits/{name}")
        if s_dib is not None:
            ax_dib.plot(s_dib[0], s_dib[1], color=color, lw=1.8, label=name)
        if compare_log is not None:
            c_dib = compare_log.get("validation", f"dib_bits/{name}")
            if c_dib is not None:
                ax_dib.plot(c_dib[0], c_dib[1], color=color, lw=1.2, ls="--", alpha=0.6)
    ax_dib.set_title("DIB Entropy $H(\\mathrm{dib})$ (bits/bucket)")
    ax_dib.set_xlabel("Step")
    ax_dib.set_ylabel("Bits")
    ax_dib.legend(frameon=False, fontsize=8)
    _style_ax(ax_dib)

    # 4. Train losses & grad norms.
    for key, lbl, color in [
        ("loss/res_ce", "res_ce", "#2563eb"),
        ("loss/surr_ce", "surr_ce", "#7c3aed"),
        ("grad_norm/transform", "grad_norm/transform", "#059669"),
        ("grad_norm/res", "grad_norm/res", "#d97706"),
    ]:
        s = log_data.get("train", key)
        if s is not None:
            ax_loss.plot(s[0], s[1], color=color, lw=1.3, alpha=0.85, label=lbl)
    ax_loss.set_yscale("log")
    ax_loss.set_title("Train Losses & Pre-Clip Grad Norms")
    ax_loss.set_xlabel("Step")
    ax_loss.legend(frameon=False, fontsize=8)
    _style_ax(ax_loss)

    fig.tight_layout()
    return fig


def plot_reconstruction_panel(bundle: InspectionBundle, sample_pos: int) -> Figure:
    """3-row comparison (LPAP / PCA@C_eff / 4x |LPAP error|) across all tiers."""
    tier_list = list(bundle.tiers.values())
    ncols = 1 + len(tier_list) + 1
    fig = Figure(figsize=(2.4 * ncols, 6.8), dpi=120)
    axes = fig.subplots(3, ncols)

    orig = hilbert_unflatten(bundle.signals[sample_pos : sample_pos + 1])[0].numpy()
    ll = hilbert_unflatten(bundle.lossless_recons[sample_pos : sample_pos + 1])[0].numpy()

    # Column 0: Original.
    axes[0, 0].imshow(orig, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(f"Original\nidx={int(bundle.sample_indices[sample_pos])}", fontsize=8.5)
    axes[1, 0].axis("off")
    axes[2, 0].axis("off")
    axes[0, 0].set_ylabel("LPAP", fontsize=9, fontweight="bold")

    for col, t in enumerate(tier_list, start=1):
        rec = hilbert_unflatten(t.recons[sample_pos : sample_pos + 1])[0].numpy()
        k_pca = max(1, min(bundle.signals.shape[-1], int(round(float(t.c_eff[sample_pos])))))
        pca_img = hilbert_unflatten(bundle.pca_ref.reconstruct(bundle.signals[sample_pos : sample_pos + 1], k_pca))[
            0
        ].numpy()
        pca_mse = float(np.mean((pca_img - orig) ** 2))
        lpap_mse = float(t.mse[sample_pos])
        delta = 100.0 * (lpap_mse - pca_mse) / max(pca_mse, 1e-12)
        err = np.clip(np.abs(rec - orig) * 4.0, 0.0, 1.0)

        axes[0, col].imshow(np.clip(rec, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, col].set_title(
            f"{t.name}\nMSE {lpap_mse * 1e3:.2f}e-3 ({delta:+.1f}%)\nacc {t.res_acc[sample_pos] * 100:.1f}% | H={t.dib_bits[sample_pos]:.2f}b",
            fontsize=7.8,
        )
        axes[1, col].imshow(np.clip(pca_img, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, col].set_title(f"PCA@{k_pca}\nMSE {pca_mse * 1e3:.2f}e-3", fontsize=7.8)
        axes[2, col].imshow(err, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[2, col].set_title(f"4x |err|\noracle {t.oracle_mse[sample_pos] * 1e3:.2f}e-3", fontsize=7.8)

    # Last column: Lossless.
    ll_mse = float(bundle.lossless_mse[sample_pos])
    axes[0, -1].imshow(np.clip(ll, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, -1].set_title(f"lossless\nMSE {ll_mse * 1e3:.2f}e-3", fontsize=8)
    axes[1, -1].axis("off")
    axes[2, -1].imshow(np.clip(np.abs(ll - orig) * 4.0, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2, -1].set_title("4x |err|", fontsize=8)

    axes[1, 1].set_ylabel("PCA@C_eff", fontsize=9, fontweight="bold")
    axes[2, 1].set_ylabel("4x |Error|", fontsize=9, fontweight="bold")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    return fig


def plot_energy_spectrum(bundle: InspectionBundle) -> Figure:
    """Energy coordinate std spectrum, keep-rate by rank, and kurtosis distribution."""
    fig = Figure(figsize=(12.0, 3.8), dpi=120)
    ax1, ax2, ax3 = fig.subplots(1, 3)

    order = bundle.energy_rank_order
    ranks = np.arange(len(order))

    ax1.plot(ranks, bundle.energy_std[order], color="#2563eb", lw=1.8)
    ax1.set_yscale("log")
    ax1.set_title(f"Coordinate Std Spectrum (eff_dim = {bundle.energy_eff_dim:.1f})")
    ax1.set_xlabel("Rank (sorted by descending std)")
    ax1.set_ylabel("Std (log scale)")
    _style_ax(ax1)

    # Smoothed keep-rate vs rank per tier.
    win = max(1, len(order) // 64)
    kernel = np.ones(win) / win
    for name, t in bundle.tiers.items():
        kr = t.coord_keep_rate[order]
        smooth = np.convolve(kr, kernel, mode="same")
        ax2.plot(ranks, smooth * 100, color=TIER_COLORS.get(name, "#334155"), lw=1.6, label=name)
    ax2.set_title("Coordinate Selection Rate vs Std Rank")
    ax2.set_xlabel("Rank")
    ax2.set_ylabel("Selected (%)")
    ax2.legend(frameon=False, fontsize=8)
    _style_ax(ax2)

    kurt_clipped = np.clip(bundle.energy_kurtosis[order], 0.0, 40.0)
    ax3.scatter(ranks, kurt_clipped, s=8, alpha=0.55, color="#7c3aed")
    ax3.axhline(3.0, color="#64748b", ls="--", lw=1.0, label="Gaussian (3.0)")
    ax3.set_title("Coordinate Kurtosis (clipped at 40)")
    ax3.set_xlabel("Rank")
    ax3.set_ylabel("Kurtosis")
    ax3.legend(frameon=False, fontsize=8)
    _style_ax(ax3)

    fig.tight_layout()
    return fig


def plot_renderer_atoms(bundle: InspectionBundle, *, start_rank: int = 0, count: int = 64) -> Figure:
    """Render a grid of directional renderer atoms sorted by energy std rank."""
    atoms, meta = compute_renderer_atoms(bundle, start_rank=start_rank, count=count)
    n = len(meta)
    cols = min(8, n)
    rows = math.ceil(n / cols)
    fig = Figure(figsize=(1.45 * cols, 1.55 * rows), dpi=115)
    axes = np.atleast_2d(fig.subplots(rows, cols))

    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        if i >= n:
            ax.axis("off")
            continue
        img = atoms[i]
        vmax = max(float(np.abs(img).max()), 1e-6)
        ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        m = meta[i]
        ax.set_title(f"#{m['rank']} c{m['coord']}\nσ={m['std']:.2f}", fontsize=6.8, pad=2)

    fig.suptitle(
        f"Renderer Atoms — ranks {meta[0]['rank']}..{meta[-1]['rank']} (sorted by energy std)",
        fontsize=10.5,
        y=0.995,
    )
    fig.tight_layout()
    return fig


def plot_resolver_diagnostics(bundle: InspectionBundle, tier_name: str) -> Figure:
    """2×2 Resolver & Cascade panel: DIB, lane occupancy, |a| rank deciles, confidence."""
    t = bundle.tiers[tier_name]
    fig = Figure(figsize=(11.8, 7.2), dpi=120)
    (ax_dib, ax_occ), (ax_rank, ax_conf) = fig.subplots(2, 2)

    # 1. DIB distribution & error rate by DIB.
    ds = np.arange(t.k_max)
    dib_frac = t.dib_hist / max(t.dib_hist.sum(), 1) * 100
    ax_dib.bar(ds, dib_frac, color="#93c5fd", alpha=0.85, label="Bucket share (%)")
    ax_dib.set_xlabel("DIB $d$")
    ax_dib.set_ylabel("Share of buckets (%)", color="#1d4ed8")
    ax_dib.set_title(f"{tier_name}: DIB Distribution & Error Rate (H={t.mean_dib_bits:.2f}b)")
    _style_ax(ax_dib)
    ax_dib_r = ax_dib.twinx()
    valid_d = t.dib_hist >= 10
    ax_dib_r.plot(
        ds[valid_d], t.dib_err_rate[valid_d] * 100, "-o", color="#dc2626", lw=1.8, ms=4.5, label="Error rate (%)"
    )
    ax_dib_r.set_ylabel("Resolver error rate (%)", color="#dc2626")
    ax_dib_r.spines["top"].set_visible(False)

    # 2. Lane occupancy & error rate.
    occs = np.arange(1, t.probe_count + 1)
    occ_frac = t.occ_hist[1:] / max(t.occ_hist[1:].sum(), 1) * 100
    ax_occ.bar(occs, occ_frac, color="#c4b5fd", alpha=0.85)
    ax_occ.set_xlabel("Lane occupancy (surviving buckets from same lane)")
    ax_occ.set_ylabel("Share of buckets (%)", color="#5b21b6")
    ax_occ.set_title(f"Lane Occupancy & Error Rate (dup collision={t.dup_collision_rate * 100:.2f}%)")
    _style_ax(ax_occ)
    ax_occ_r = ax_occ.twinx()
    valid_o = t.occ_hist[1:] >= 10
    ax_occ_r.plot(occs[valid_o], t.occ_err_rate[1:][valid_o] * 100, "-s", color="#dc2626", lw=1.8, ms=4.5)
    ax_occ_r.set_ylabel("Resolver error rate (%)", color="#dc2626")
    ax_occ_r.spines["top"].set_visible(False)

    # 3. Error rate & error energy share by within-image |a| rank decile.
    dec = np.arange(10)
    w = 0.38
    ax_rank.bar(dec - w / 2, t.rank_decile_err_rate * 100, width=w, color="#f59e0b", label="Bucket err rate (%)")
    ax_rank.bar(
        dec + w / 2, t.rank_decile_err_energy_share * 100, width=w, color="#dc2626", label="Share of wrong $a^2$ (%)"
    )
    ax_rank.set_xticks(dec)
    ax_rank.set_xticklabels([f"D{i}" for i in range(10)])
    ax_rank.set_xlabel("Within-image $|a|$ rank decile (D0 = largest $|a|$, D9 = smallest)")
    ax_rank.set_ylabel("%")
    ax_rank.set_title("Errors & Misplaced Energy by Amplitude Rank")
    ax_rank.legend(frameon=False, fontsize=8)
    _style_ax(ax_rank)

    # 4. Confidence histogram (correct vs wrong).
    centers = np.linspace(0.025, 0.975, 20)
    c_norm = t.conf_correct_hist / max(t.conf_correct_hist.sum(), 1) * 100
    w_norm = t.conf_wrong_hist / max(t.conf_wrong_hist.sum(), 1) * 100
    ax_conf.bar(centers, c_norm, width=0.042, alpha=0.65, color="#10b981", label="Correct")
    ax_conf.bar(centers, w_norm, width=0.042, alpha=0.65, color="#dc2626", label="Wrong")
    ax_conf.set_xlabel("Max predicted probability $\\max_p P(p)$")
    ax_conf.set_ylabel("Density (%)")
    ax_conf.set_title("Resolver Confidence Distribution")
    ax_conf.legend(frameon=False, fontsize=8.5)
    _style_ax(ax_conf)

    fig.tight_layout()
    return fig


def plot_single_image_deep_dive(dd: SingleImageDeepDive) -> Figure:
    """Visual breakdown for one image: Original, LPAP, Oracle, PCA@C_eff, and LPAP-Oracle diff."""
    fig = Figure(figsize=(12.2, 3.0), dpi=120)
    axes = fig.subplots(1, 5)
    panels = [
        (dd.signal, f"Original\nidx={dd.dataset_idx}", "gray", 0.0, 1.0),
        (np.clip(dd.lpap_recon, 0, 1), f"LPAP ({dd.tier_name})\nMSE {dd.mse_lpap * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (np.clip(dd.oracle_recon, 0, 1), f"Oracle Resolver\nMSE {dd.mse_oracle * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (np.clip(dd.pca_recon, 0, 1), f"PCA@{round(dd.c_eff)}\nMSE {dd.mse_pca_ceff * 1e3:.2f}e-3", "gray", 0.0, 1.0),
        (
            np.clip(np.abs(dd.lpap_recon - dd.oracle_recon) * 5.0, 0, 1),
            f"5x |LPAP − Oracle|\nres err={dd.res_errors} | max d={dd.max_dib}",
            "inferno",
            0.0,
            1.0,
        ),
    ]
    for ax, (img, title, cmap, vmin, vmax) in zip(axes, panels, strict=True):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    return fig
