"""Clean-core inspection, evaluation, and visualization package for LPAP runs."""

from lpap.inspector.analyze import (
    InspectionBundle,
    SingleImageDeepDive,
    TierEval,
    analyze_run,
    compute_renderer_atoms,
    inspect_single_image,
    rank_samples,
    summary_rows,
)
from lpap.inspector.load import (
    IncompatibleCheckpointError,
    LoadedRun,
    RunLogData,
    default_store,
    list_available_runs,
    load_local_dataset,
    load_run,
    read_run_log,
)
from lpap.inspector.pca import PCAReference, fit_or_load_pca_ref
from lpap.inspector.plots import (
    TIER_COLORS,
    plot_energy_spectrum,
    plot_rd_curve,
    plot_reconstruction_panel,
    plot_renderer_atoms,
    plot_resolver_diagnostics,
    plot_single_image_deep_dive,
    plot_training_curves,
)

__all__ = [
    "TIER_COLORS",
    "IncompatibleCheckpointError",
    "InspectionBundle",
    "LoadedRun",
    "PCAReference",
    "RunLogData",
    "SingleImageDeepDive",
    "TierEval",
    "analyze_run",
    "compute_renderer_atoms",
    "default_store",
    "fit_or_load_pca_ref",
    "inspect_single_image",
    "list_available_runs",
    "load_local_dataset",
    "load_run",
    "plot_energy_spectrum",
    "plot_rd_curve",
    "plot_reconstruction_panel",
    "plot_renderer_atoms",
    "plot_resolver_diagnostics",
    "plot_single_image_deep_dive",
    "plot_training_curves",
    "rank_samples",
    "read_run_log",
    "summary_rows",
]
