"""
comparison.py
Aggregates RNAfold and IntaRNA results across all variants.
Computes delta metrics relative to the reference variant.
Produces a structured CSV output.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config_loader import PipelineConfig
from src.rna_folding import FoldingResult
from src.interaction_analysis import InteractionResult, AccessibilityResult

logger = logging.getLogger(__name__)

# Metrics that can be delta-compared (reference subtracted)
_DELTA_METRICS = [
    "MFE",
    "ensemble_free_energy",
    "MEA",
    "CFE",
    "ensemble_diversity",
    "mfe_frequency",
    "binding_energy",
    "mean_accessibility",
]


def build_comparison_table(
    folding_results: list[FoldingResult],
    interaction_results: list[InteractionResult],
    accessibility_results: list[AccessibilityResult],
    config: PipelineConfig,
) -> pd.DataFrame:
    """
    Merge all result types into a single comparison DataFrame.

    Computes delta columns (Δmetric) relative to the reference variant
    for all numeric metrics in config.comparison.metrics.

    Args:
        folding_results:      One FoldingResult per variant.
        interaction_results:  One InteractionResult per variant × miRNA.
        accessibility_results: One AccessibilityResult per variant × miRNA.
        config:               Pipeline config.

    Returns:
        DataFrame with one row per variant × miRNA combination,
        including raw values and delta columns.
    """
    ref_label = config.comparison.reference_label

    folding_df = _folding_to_df(folding_results)
    interaction_df = _interaction_to_df(interaction_results)
    accessibility_df = _accessibility_to_df(accessibility_results)

    # Merge on variant_label (and mirna_name for interaction/accessibility)
    combined = folding_df.merge(interaction_df, on="variant_label", how="left")
    combined = combined.merge(
        accessibility_df, on=["variant_label", "mirna_name"], how="left"
    )

    combined = _add_delta_columns(combined, ref_label, config)
    combined = _sort_by_mfe(combined)

    logger.info(
        f"Comparison table built: {len(combined)} row(s), "
        f"{len(combined.columns)} column(s)."
    )
    return combined


def save_comparison_csv(df: pd.DataFrame, config: PipelineConfig) -> Path:
    """
    Write the comparison DataFrame to CSV.

    Returns the path of the written file.
    """
    output_path = config.comparison.output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Comparison CSV written: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Private helpers — dataframe construction
# ---------------------------------------------------------------------------


def _folding_to_df(results: list[FoldingResult]) -> pd.DataFrame:
    rows = [r.to_dict() for r in results]
    return pd.DataFrame(rows)


def _interaction_to_df(results: list[InteractionResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame(columns=["variant_label", "mirna_name"])
    rows = [r.to_dict() for r in results]
    return pd.DataFrame(rows)


def _accessibility_to_df(results: list[AccessibilityResult]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame(columns=["variant_label", "mirna_name"])
    rows = [r.to_dict() for r in results]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Private helpers — delta computation
# ---------------------------------------------------------------------------


def _add_delta_columns(
    df: pd.DataFrame,
    ref_label: str,
    config: PipelineConfig,
) -> pd.DataFrame:
    """
    For each numeric metric in config.comparison.metrics, add a Δ column
    computed as (variant_value - reference_value).

    The reference row is identified by variant_label == ref_label.
    If the reference row is absent, logs a warning and skips delta computation.
    """
    ref_rows = df[df["variant_label"] == ref_label]
    if ref_rows.empty:
        logger.warning(
            f"Reference variant '{ref_label}' not found in results. "
            "Delta columns will not be computed."
        )
        return df

    ref_row = ref_rows.iloc[0]
    configured_metrics = config.comparison.metrics

    for metric in configured_metrics:
        col = _metric_to_column(metric)
        if col not in df.columns:
            logger.debug(f"Metric '{metric}' not present in results; skipping delta.")
            continue

        ref_value = ref_row.get(col)
        if ref_value is None or pd.isna(ref_value):
            logger.debug(f"Reference value for '{metric}' is None; skipping delta.")
            continue

        df[f"delta_{col}"] = df[col] - ref_value

    return df


def _metric_to_column(metric: str) -> str:
    """Map config metric name to DataFrame column name."""
    mapping = {
        "MFE": "MFE",
        "ensemble_free_energy": "ensemble_free_energy",
        "MEA": "MEA",
        "CFE": "CFE",
        "ensemble_diversity": "ensemble_diversity",
        "mfe_frequency": "mfe_frequency",
        "binding_energy": "binding_energy",
        "mean_accessibility": "mean_accessibility",
    }
    return mapping.get(metric, metric)


def _sort_by_mfe(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by MFE ascending (most stable first) if column is present."""
    if "MFE" in df.columns:
        return df.sort_values("MFE", ascending=True).reset_index(drop=True)
    return df
