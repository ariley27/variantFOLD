"""
comparison.py
Aggregates RNAfold and IntaRNA results across all variants.
Computes delta metrics relative to the reference variant.
Produces a structured CSV output.
 
Standalone usage (no RNAfold or IntaRNA re-run required):
    python -m src.comparison --config config/config.yaml
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

import argparse
import sys

from src.config_loader import PipelineConfig, load_config
from src.rna_folding import FoldingResult, load_folding_results
from src.interaction_analysis import InteractionResult, AccessibilityResult, load_interaction_results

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
    folding_df = _folding_to_df(folding_results)
    interaction_df = _interaction_to_df(interaction_results)
    accessibility_df = _accessibility_to_df(accessibility_results)

    # Merge on variant_label (and mirna_name for interaction/accessibility)
    combined = folding_df.merge(interaction_df, on="variant_label", how="left")
    combined = combined.merge(
        accessibility_df, on=["variant_label", "mirna_name"], how="left"
    )

    ref_label = _resolve_reference_label(combined, config.comparison.reference_label)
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


def load_comparison_csv(config: PipelineConfig) -> pd.DataFrame:
    """
    Reload the comparison DataFrame from the CSV checkpoint written by
    save_comparison_csv(). Called by main.py when --from-stage visualization
    is requested, and by visualization.py when run standalone.
 
    Raises:
        FileNotFoundError: if the CSV does not exist.
    """
    csv_path = config.comparison.output_file
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Comparison CSV not found: {csv_path}\n"
            "Run the pipeline from 'comparison' stage or earlier first."
        )
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded comparison table ({len(df)} rows) from {csv_path}")
    return df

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


def _resolve_reference_label(df: pd.DataFrame, configured_label: str) -> str:
    """
    Return the binary variant label that represents the reference (all-reference-allele)
    variant.

    Config's reference_label is a sequence name (e.g. 'C57BL6J'), not a binary label.
    Variant labels in the DataFrame are always binary strings ('0000', '0010', …).
    The reference variant is always the all-zeros label ('000…0' of length = n_snps).

    Falls back to configured_label as-is if it already appears in variant_label
    (supports the case where a user explicitly sets reference_label to a binary string).
    """
    if df.empty:
        logger.warning("No variants in results; cannot derive binary reference label.")
        return configured_label

    if configured_label in df["variant_label"].values:
        return configured_label

    n_snps = len(df["variant_label"].iloc[0])
    binary_ref = "0" * n_snps
    logger.info(
        f"Config reference_label '{configured_label}' is a sequence name, not a binary "
        f"label. Auto-derived reference variant label: '{binary_ref}'."
    )
    return binary_ref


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

# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
 
 
def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.comparison",
        description=(
            "Rebuild the comparison CSV from saved folding and interaction results.\n"
            "No RNAfold or IntaRNA re-run is performed."
        ),
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        required=True,
        help="Path to the pipeline YAML config file.",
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
 
        folding_results = load_folding_results(config)
        interaction_results, accessibility_results = load_interaction_results(config)
 
        df = build_comparison_table(
            folding_results, interaction_results, accessibility_results, config
        )
        csv_path = save_comparison_csv(df, config)
 
        print(f"\nDone. Comparison CSV written to: {csv_path}")
        print(df.to_string(max_rows=10))
 
    except Exception as e:
        logging.getLogger(__name__).error(str(e), exc_info=True)
        sys.exit(1)