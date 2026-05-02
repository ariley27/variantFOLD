"""
main.py
Pipeline entry point. Orchestrates all modules in order.
Run with: python -m src.main --config config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config_loader import load_config, PipelineConfig
from src.input_processing import load_sequences
from src.snp_detection import detect_snps
from src.variant_generation import generate_variants, write_variants_to_fasta
from src.rna_folding import run_rnafold_all
from src.interaction_analysis import run_interaction_analysis
from src.comparison import build_comparison_table, save_comparison_csv
from src.visualization import generate_all_plots


def run_pipeline(config: PipelineConfig) -> None:
    """Execute all pipeline stages in order."""

    logger = logging.getLogger(__name__)
    logger.info(f"Starting pipeline: {config.project.name}")

    # ------------------------------------------------------------------
    # Stage 1 — Load and validate input sequences
    # ------------------------------------------------------------------
    logger.info("=== Stage 1: Input Processing ===")
    sequences = load_sequences(config)
    reference = next(s for s in sequences if s.is_reference)

    # ------------------------------------------------------------------
    # Stage 2 — Detect SNPs
    # ------------------------------------------------------------------
    logger.info("=== Stage 2: SNP Detection ===")
    snps = detect_snps(sequences, config)

    if not snps:
        logger.warning("No SNPs detected. Pipeline will run on the reference sequence only.")

    # ------------------------------------------------------------------
    # Stage 3 — Generate combinatorial variants
    # ------------------------------------------------------------------
    logger.info("=== Stage 3: Variant Generation ===")
    variants = generate_variants(reference, snps, config)
    write_variants_to_fasta(variants, config.variant_generation.output_dir)

    # ------------------------------------------------------------------
    # Stage 4 — RNA folding
    # ------------------------------------------------------------------
    logger.info("=== Stage 4: RNA Folding (RNAfold) ===")
    folding_results = run_rnafold_all(variants, config)

    # ------------------------------------------------------------------
    # Stage 5 — miRNA interaction + accessibility
    # ------------------------------------------------------------------
    logger.info("=== Stage 5: Interaction Analysis (IntaRNA / RNAplfold) ===")
    interaction_results, accessibility_results = run_interaction_analysis(variants, config)

    # ------------------------------------------------------------------
    # Stage 6 — Comparative analysis
    # ------------------------------------------------------------------
    logger.info("=== Stage 6: Comparative Analysis ===")
    comparison_df = build_comparison_table(
        folding_results, interaction_results, accessibility_results, config
    )
    csv_path = save_comparison_csv(comparison_df, config)
    logger.info(f"Results saved: {csv_path}")

    # ------------------------------------------------------------------
    # Stage 7 — Visualization
    # ------------------------------------------------------------------
    logger.info("=== Stage 7: Visualization ===")
    saved_plots = generate_all_plots(comparison_df, config)
    logger.info(f"{len(saved_plots)} plot(s) generated.")

    logger.info("Pipeline complete.")


def _setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="variantFOLD: RNA variant analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --config config/config.yaml
  python -m src.main --config config/config.yaml --log-level DEBUG
        """,
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the pipeline YAML config file.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override the log level set in config (default: use config value).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # Load config first to get log level, then override if CLI flag given
    config = load_config(args.config)
    log_level = args.log_level or config.project.log_level
    _setup_logging(log_level)

    # Add a file handler for persistent logs
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(log_dir / f"{config.project.name}.log")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    logging.getLogger().addHandler(file_handler)

    try:
        run_pipeline(config)
    except Exception as e:
        logging.getLogger(__name__).error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()