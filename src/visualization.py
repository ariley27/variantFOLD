"""
visualization.py
Produces publication-quality plots from the comparison DataFrame.
All plots are parameterized through config — no hardcoded labels or paths.
 
Standalone usage (no RNAfold, IntaRNA, or comparison re-run required):
    python -m src.visualization --config config/config.yaml
 
    # Load from a specific CSV instead of the one defined in config:
    python -m src.visualization --config config/config.yaml --csv path/to/results.csv
 
    # Generate only specific plot types:
    python -m src.visualization --config config/config.yaml --plots mfe_barplot binding_energy_barplot
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import seaborn as sns

import argparse
import sys

from src.config_loader import PipelineConfig, load_config
from src.comparison import load_comparison_csv, load_config
from src.comparison import load_comparison_csv

logger = logging.getLogger(__name__)

# Consistent style across all plots
_STYLE = "whitegrid"
_PALETTE = "coolwarm"
_FIGSIZE_BAR = (10, 5)
_FIGSIZE_SCATTER = (6, 6)
_FIGSIZE_HEATMAP = (8, 6)


def generate_all_plots(df: pd.DataFrame, config: PipelineConfig) -> list[Path]:
    """
    Generate all enabled plots from config and save to the output directory.

    Args:
        df:     Comparison DataFrame from comparison.build_comparison_table().
        config: Pipeline config.

    Returns:
        List of Paths to the saved plot files.
    """
    output_dir = config.visualization.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    plots_cfg = config.visualization.plots
    fmt = config.visualization.format
    dpi = config.visualization.dpi
    saved: list[Path] = []

    plot_dispatch = {
        "mfe_barplot": (_plot_metric_bar, {"metric": "MFE", "delta": True}),
        "mea_barplot": (_plot_metric_bar, {"metric": "MEA", "delta": True}),
        "mfe_vs_mea_scatter": (_plot_scatter, {"x": "MFE", "y": "MEA"}),
        "binding_energy_barplot": (
            _plot_metric_bar,
            {"metric": "binding_energy", "delta": True},
        ),
        "accessibility_heatmap": (_plot_accessibility_heatmap, {}),
    }

    for plot_name, (fn, kwargs) in plot_dispatch.items():
        if not plots_cfg.get(plot_name, False):
            continue
        logger.info(f"Generating plot: {plot_name}")
        try:
            fig = fn(df, config, **kwargs)
            path = output_dir / f"{plot_name}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            saved.append(path)
            logger.debug(f"Saved: {path}")
        except Exception as e:
            logger.warning(f"Could not generate '{plot_name}': {e}")

    logger.info(f"{len(saved)} plot(s) saved to: {output_dir}")
    return saved


def generate_selected_plots(
    df: pd.DataFrame,
    config: PipelineConfig,
    plot_names: list[str],
) -> list[Path]:
    """
    Generate only the specified plot types, ignoring config.visualization.plots.
    Used by the standalone CLI when --plots is provided.
 
    Args:
        df:         Comparison DataFrame.
        config:     Pipeline config (for output_dir, dpi, format).
        plot_names: List of plot type names to generate.
 
    Returns:
        List of Paths to the saved plot files.
    """
    output_dir = config.visualization.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
 
    fmt = config.visualization.format
    dpi = config.visualization.dpi
    saved: list[Path] = []
 
    plot_dispatch = {
        "mfe_barplot": (_plot_metric_bar, {"metric": "MFE", "delta": True}),
        "mea_barplot": (_plot_metric_bar, {"metric": "MEA", "delta": True}),
        "mfe_vs_mea_scatter": (_plot_scatter, {"x": "MFE", "y": "MEA"}),
        "binding_energy_barplot": (
            _plot_metric_bar,
            {"metric": "binding_energy", "delta": True},
        ),
        "accessibility_heatmap": (_plot_accessibility_heatmap, {}),
    }
 
    for plot_name in plot_names:
        if plot_name not in plot_dispatch:
            logger.warning(f"Unknown plot type '{plot_name}' — skipping.")
            continue
        fn, kwargs = plot_dispatch[plot_name]
        logger.info(f"Generating plot: {plot_name}")
        try:
            fig = fn(df, config, **kwargs)
            path = output_dir / f"{plot_name}.{fmt}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            saved.append(path)
            logger.debug(f"Saved: {path}")
        except Exception as e:
            logger.warning(f"Could not generate '{plot_name}': {e}")
 
    logger.info(f"{len(saved)} plot(s) saved to: {output_dir}")
    return saved

# ---------------------------------------------------------------------------
# Individual plot functions
# ---------------------------------------------------------------------------


def _plot_metric_bar(
    df: pd.DataFrame,
    config: PipelineConfig,
    metric: str,
    delta: bool = True,
) -> plt.Figure:
    """
    Bar plot of a metric (or its delta) across all variants,
    sorted by value, colored by sign.
    """
    col = f"delta_{metric}" if delta else metric
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found in comparison DataFrame.")

    plot_df = df[["variant_label", col]].dropna().sort_values(col)
    ref_label = config.comparison.reference_label

    colors = ["#d73027" if v > 0 else "#4575b4" for v in plot_df[col]]

    sns.set_style(_STYLE)
    fig, ax = plt.subplots(figsize=_FIGSIZE_BAR)

    bars = ax.bar(
        range(len(plot_df)),
        plot_df[col],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_xticks(range(len(plot_df)))
    ax.set_xticklabels(plot_df["variant_label"], rotation=90, fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    ylabel = f"Δ{metric} relative to {ref_label}" if delta else metric
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Variant")
    ax.set_title(f"{ylabel} across variants")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    fig.tight_layout()
    return fig


def _plot_scatter(
    df: pd.DataFrame,
    config: PipelineConfig,
    x: str,
    y: str,
) -> plt.Figure:
    """
    Scatter plot of two metrics with variant labels as annotations.
    Reference variant is highlighted.
    """
    if x not in df.columns or y not in df.columns:
        raise ValueError(f"Columns '{x}' or '{y}' not found in comparison DataFrame.")

    plot_df = df[["variant_label", x, y]].dropna()
    ref_label = config.comparison.reference_label

    sns.set_style(_STYLE)
    fig, ax = plt.subplots(figsize=_FIGSIZE_SCATTER)

    # Non-reference points
    non_ref = plot_df[plot_df["variant_label"] != ref_label]
    ax.scatter(
        non_ref[x], non_ref[y], color="#4575b4", alpha=0.7, s=60, label="Variants"
    )

    # Reference point
    ref = plot_df[plot_df["variant_label"] == ref_label]
    if not ref.empty:
        ax.scatter(
            ref[x],
            ref[y],
            color="#d73027",
            s=80,
            zorder=5,
            label=f"Reference ({ref_label})",
        )

    # Annotations
    for _, row in plot_df.iterrows():
        ax.annotate(
            row["variant_label"],
            (row[x], row[y]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
            alpha=0.7,
        )

    ax.set_xlabel(f"{x} (kcal/mol)")
    ax.set_ylabel(y)
    ax.set_title(f"{x} vs {y}")
    ax.legend(fontsize=8)

    fig.tight_layout()
    return fig


def _plot_accessibility_heatmap(
    df: pd.DataFrame,
    config: PipelineConfig,
) -> plt.Figure:
    """
    Heatmap of mean_accessibility per variant per miRNA.
    Rows = variants sorted by MFE, columns = miRNA names.
    """
    required = {"variant_label", "mirna_name", "mean_accessibility"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Accessibility heatmap requires columns: {required}. "
            f"Found: {set(df.columns)}"
        )

    pivot = df.pivot_table(
        index="variant_label",
        columns="mirna_name",
        values="mean_accessibility",
        aggfunc="mean",
    )

    # Sort rows by MFE if available
    if "MFE" in df.columns:
        mfe_order = (
            df[["variant_label", "MFE"]]
            .drop_duplicates()
            .sort_values("MFE")["variant_label"]
        )
        pivot = pivot.reindex(mfe_order)

    sns.set_style("white")
    fig, ax = plt.subplots(figsize=_FIGSIZE_HEATMAP)

    sns.heatmap(
        pivot,
        ax=ax,
        cmap=_PALETTE,
        center=pivot.values.mean() if not pivot.empty else 0,
        annot=True,
        fmt=".3f",
        linewidths=0.5,
        cbar_kws={"label": "Mean unpaired probability"},
    )

    ax.set_title("Accessibility at miRNA target region across variants")
    ax.set_xlabel("miRNA")
    ax.set_ylabel("Variant (sorted by MFE)")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.visualization",
        description=(
            "Generate plots from an existing comparison CSV.\n"
            "No RNAfold, IntaRNA, or comparison re-run is performed."
        ),
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        required=True,
        help="Path to the pipeline YAML config file.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help=(
            "Path to comparison CSV. If omitted, uses the path defined in config "
            "(config.comparison.output_file)."
        ),
    )
    parser.add_argument(
        "--plots",
        nargs="+",
        choices=_ALL_PLOT_NAMES,
        default=None,
        metavar="PLOT",
        help=(
            f"Which plots to generate. If omitted, all plots enabled in config are "
            f"produced. Choices: {', '.join(_ALL_PLOT_NAMES)}."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()
 
 
def _setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
 
 
if __name__ == "__main__":
    args = _parse_args()
    _setup_logging(args.log_level)
 
    try:
        config = load_config(args.config)
 
        # Determine CSV source: CLI override takes priority over config path
        if args.csv is not None:
            csv_path = args.csv
            if not csv_path.exists():
                raise FileNotFoundError(f"CSV not found: {csv_path}")
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded comparison table ({len(df)} rows) from {csv_path}")
        else:
            df = load_comparison_csv(config)
 
        # Generate plots — selected subset or all config-enabled
        if args.plots is not None:
            saved = generate_selected_plots(df, config, args.plots)
        else:
            saved = generate_all_plots(df, config)
 
        print(f"\nDone. {len(saved)} plot(s) written to: {config.visualization.output_dir}")
        for p in saved:
            print(f"  {p}")
 
    except Exception as e:
        logging.getLogger(__name__).error(str(e), exc_info=True)
        sys.exit(1)
