"""
main.py
Pipeline entry point. Orchestrates all modules in order.
Setup environment:
    module load anaconda3/2024.02-1
    conda activate rna-tools

Full run:
    python -m src.main --config config/config.yaml

Resume from a specific stage (skips earlier expensive stages):
    python -m src.main --config config/config.yaml --from-stage comparison
    python -m src.main --config config/config.yaml --from-stage visualization

Adjust log verbosity:
    python -m src.main --config config/config.yaml --log-level DEBUG

Valid stages (in order):
    input, snp, variants, folding, interaction, comparison, visualization
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config_loader import load_config, PipelineConfig
from src.input_processing import load_sequences
from src.snp_detection import detect_snps
from src.variant_generation import generate_variants, load_variants_from_fasta, write_variants_to_fasta
from src.rna_folding import run_rnafold_all, save_folding_results, load_folding_results
from src.interaction_analysis import run_interaction_analysis, save_interaction_results, load_interaction_results
from src.comparison import build_comparison_table, save_comparison_csv, load_comparison_csv
from src.visualization import generate_all_plots


# ---------------------------------------------------------------------------
# Stage ordering — determines which stages to skip when --from-stage is used
# ---------------------------------------------------------------------------
 
_STAGES = [
    "input",
    "snp",
    "variants",
    "folding",
    "interaction",
    "comparison",
    "visualization",
]
 
 
def _stage_index(name: str) -> int:
    return _STAGES.index(name)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(config: PipelineConfig, from_stage: str) -> None:
    """
    Execute pipeline stages in order, starting from from_stage.
    Stages before from_stage are skipped and their results loaded from disk.
    """
    logger = logging.getLogger(__name__)
    start = _stage_index(from_stage)
 
    if start > 0:
        logger.info(
            f"Resuming pipeline from stage '{from_stage}'. "
            f"Skipping: {', '.join(_STAGES[:start])}."
        )
    else:
        logger.info(f"Starting pipeline: {config.project.name}")

    # ------------------------------------------------------------------
    # Stage 1 — Load and validate input sequences
    # ------------------------------------------------------------------
    if start <= _stage_index("input"):
        logger.info("=== Stage 1: Input Processing ===")
        sequences = load_sequences(config)
        reference = next(s for s in sequences if s.is_reference)
    else:
        sequences = None
        reference = None

    # ------------------------------------------------------------------
    # Stage 2 — Detect SNPs
    # ------------------------------------------------------------------
    if start <= _stage_index("snp"):
        logger.info("=== Stage 2: SNP Detection ===")
        snps = detect_snps(sequences, config)
        if not snps:
            logger.warning("No SNPs detected. Pipeline will run on the reference sequence only.")
    else:
        snps = None

    # ------------------------------------------------------------------
    # Stage 3 — Generate combinatorial variants
    # ------------------------------------------------------------------
    if start <= _stage_index("variants"):
        logger.info("=== Stage 3: Variant Generation ===")
        variants = generate_variants(reference, snps, config)
        write_variants_to_fasta(variants, config.variant_generation.output_dir)
    else:
        logger.info("=== Stage 3: Variant Generation [SKIPPED — loading from disk] ===")
        variants = load_variants_from_fasta(config.variant_generation.output_dir)

    # ------------------------------------------------------------------
    # Stage 4 — RNA folding
    # ------------------------------------------------------------------
    if start <= _stage_index("folding"):
        logger.info("=== Stage 4: RNA Folding (RNAfold) ===")
        folding_results = run_rnafold_all(variants, config)
        save_folding_results(folding_results, config.rna_folding.output_dir)
    else:
        logger.info("=== Stage 4: RNA Folding [SKIPPED — loading from disk] ===")
        folding_results = load_folding_results(config)

    # ------------------------------------------------------------------
    # Stage 5 — miRNA interaction + accessibility
    # ------------------------------------------------------------------
    if start <= _stage_index("interaction"):
        logger.info("=== Stage 5: Interaction Analysis (IntaRNA / RNAplfold) ===")
        interaction_results, accessibility_results = run_interaction_analysis(
            variants, config
        )
        save_interaction_results(interaction_results, accessibility_results, config.interaction_analysis.output_dir)
    else:
        logger.info("=== Stage 5: Interaction Analysis [SKIPPED — loading from disk] ===")
        interaction_results, accessibility_results = load_interaction_results(config)

    # ------------------------------------------------------------------
    # Stage 6 — Comparative analysis
    # ------------------------------------------------------------------
    if start <= _stage_index("comparison"):
        logger.info("=== Stage 6: Comparative Analysis ===")
        comparison_df = build_comparison_table(
            folding_results, interaction_results, accessibility_results, config
        )
        csv_path = save_comparison_csv(comparison_df, config)
        logger.info(f"Results saved: {csv_path}")
    else:
        logger.info("=== Stage 6: Comparative Analysis [SKIPPED — loading from disk] ===")
        comparison_df = load_comparison_csv(config)

    # ------------------------------------------------------------------
    # Stage 7 — Visualization
    # ------------------------------------------------------------------
    logger.info("=== Stage 7: Visualization ===")
    saved_plots = generate_all_plots(comparison_df, config)
    logger.info(f"{len(saved_plots)} plot(s) generated.")

    logger.info("Pipeline complete.")


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="variantFOLD: RNA variant analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full run
  python -m src.main --config config/config.yaml
 
  # Skip RNAfold + IntaRNA; re-run comparison and visualization
  python -m src.main --config config/config.yaml --from-stage comparison
 
  # Re-run visualization only (comparison CSV must exist)
  python -m src.main --config config/config.yaml --from-stage visualization
 
  # Debug logging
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
        "--from-stage",
        default="input",
        choices=_STAGES,
        metavar="STAGE",
        help=(
            f"Resume pipeline from this stage, loading all earlier results from disk. "
            f"Choices: {', '.join(_STAGES)}. Default: input (full run)."
        ),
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
        run_pipeline(config, args.from_stage)
    except Exception as e:
        logging.getLogger(__name__).error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()