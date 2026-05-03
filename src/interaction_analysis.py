"""
interaction_analysis.py
Runs IntaRNA for miRNA-target interaction prediction across all variants.
Also runs RNAplfold for per-position accessibility analysis.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config_loader import PipelineConfig, MiRNAEntry
from src.utils import Variant

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InteractionResult:
    """
    Stores IntaRNA output for one variant × one miRNA combination.
    Fields are None if IntaRNA found no interaction.
    """

    variant_label: str
    mirna_name: str
    binding_energy: float | None = None  # kcal/mol (negative = favorable)
    target_start: int | None = None  # 1-based start in target sequence
    target_end: int | None = None  # 1-based end in target sequence
    query_start: int | None = None  # 1-based start in miRNA
    query_end: int | None = None  # 1-based end in miRNA
    hybrid_structure: str | None = None  # Dot-bracket hybrid notation

    def to_dict(self) -> dict:
        return {
            "variant_label": self.variant_label,
            "mirna_name": self.mirna_name,
            "binding_energy": self.binding_energy,
            "target_start": self.target_start,
            "target_end": self.target_end,
            "query_start": self.query_start,
            "query_end": self.query_end,
            "hybrid_structure": self.hybrid_structure,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "InteractionResult":
        """Reconstruct an InteractionResult from a dict (e.g. loaded from JSON)."""
        return cls(
            variant_label=d["variant_label"],
            mirna_name=d["mirna_name"],
            binding_energy=d.get("binding_energy"),
            target_start=d.get("target_start"),
            target_end=d.get("target_end"),
            query_start=d.get("query_start"),
            query_end=d.get("query_end"),
            hybrid_structure=d.get("hybrid_structure"),
        )


@dataclass
class AccessibilityResult:
    """
    Stores RNAplfold per-position unpaired probabilities for a variant.
    mean_accessibility is averaged over the user-defined target region.
    """

    variant_label: str
    mirna_name: str  # region this accessibility was computed for
    mean_accessibility: float | None = (
        None  # mean unpaired probability in target region
    )
    position_scores: dict[int, float] = field(default_factory=dict)  # {position: prob}

    def to_dict(self) -> dict:
        return {
            "variant_label": self.variant_label,
            "mirna_name": self.mirna_name,
            "mean_accessibility": self.mean_accessibility,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "AccessibilityResult":
        """Reconstruct an AccessibilityResult from a dict (e.g. loaded from JSON)."""
        return cls(
            variant_label=d["variant_label"],
            mirna_name=d["mirna_name"],
            mean_accessibility=d.get("mean_accessibility"),
        )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def run_interaction_analysis(
    variants: list[Variant],
    config: PipelineConfig,
) -> tuple[list[InteractionResult], list[AccessibilityResult]]:
    """
    Run IntaRNA and (optionally) RNAplfold for every variant × miRNA combination.

    Returns:
        Tuple of (interaction_results, accessibility_results).
        accessibility_results is empty if config.accessibility.enabled is False.
    """
    intarna_dir = config.interaction_analysis.output_dir
    intarna_dir.mkdir(parents=True, exist_ok=True)

    interaction_results: list[InteractionResult] = []
    accessibility_results: list[AccessibilityResult] = []

    mirnas = config.interaction_analysis.mirna_entries

    for mirna in mirnas:
        mirna_fasta = _write_mirna_fasta(mirna, intarna_dir)

        for variant in variants:
            variant_fasta = _write_variant_fasta(variant, intarna_dir)

            # IntaRNA
            logger.info(
                f"Running IntaRNA: variant={variant.binary_label}, miRNA={mirna.name}"
            )
            intarna_result = _run_intarna(
                variant_fasta, mirna_fasta, variant.binary_label, mirna, config
            )
            interaction_results.append(intarna_result)

            # RNAplfold accessibility
            if config.accessibility.enabled:
                logger.info(f"Running RNAplfold: variant={variant.binary_label}")
                acc_result = _run_rnaplfold(
                    variant_fasta, variant.binary_label, mirna, config
                )
                accessibility_results.append(acc_result)

    save_interaction_results(interaction_results, accessibility_results, intarna_dir)
    logger.info(
        f"Interaction analysis complete: "
        f"{len(interaction_results)} IntaRNA result(s), "
        f"{len(accessibility_results)} accessibility result(s)."
    )
    return interaction_results, accessibility_results

def save_interaction_results(
    interaction_results: list[InteractionResult],
    accessibility_results: list[AccessibilityResult],
    output_dir: Path,
) -> None:
    """
    Serialize parsed interaction and accessibility results to JSON checkpoints.
    Written to:
        <output_dir>/interaction_results.json
        <output_dir>/accessibility_results.json
    """
    int_path = output_dir / "interaction_results.json"
    acc_path = output_dir / "accessibility_results.json"
 
    with int_path.open("w") as f:
        json.dump([r.to_dict() for r in interaction_results], f, indent=2)
    logger.info(f"Interaction results serialized: {int_path}")
 
    with acc_path.open("w") as f:
        json.dump([r.to_dict() for r in accessibility_results], f, indent=2)
    logger.info(f"Accessibility results serialized: {acc_path}")
 
 
def load_interaction_results(
    config: PipelineConfig,
) -> tuple[list[InteractionResult], list[AccessibilityResult]]:
    """
    Reload InteractionResult and AccessibilityResult objects from the JSON
    checkpoints written by save_interaction_results(). Called by main.py
    when --from-stage skips the interaction stage.
 
    Raises:
        FileNotFoundError: if either checkpoint file does not exist.
    """
    output_dir = config.interaction_analysis.output_dir
    int_path = output_dir / "interaction_results.json"
    acc_path = output_dir / "accessibility_results.json"
 
    for path in (int_path, acc_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Interaction checkpoint not found: {path}\n"
                "Run the pipeline from 'interaction' stage or earlier first."
            )
 
    with int_path.open() as f:
        interaction_results = [InteractionResult.from_dict(d) for d in json.load(f)]
 
    with acc_path.open() as f:
        accessibility_results = [AccessibilityResult.from_dict(d) for d in json.load(f)]
 
    logger.info(
        f"Loaded {len(interaction_results)} interaction result(s) "
        f"and {len(accessibility_results)} accessibility result(s) from {output_dir}"
    )
    return interaction_results, accessibility_results


# ---------------------------------------------------------------------------
# Private helpers — file I/O
# ---------------------------------------------------------------------------


def _write_mirna_fasta(mirna: MiRNAEntry, output_dir: Path) -> Path:
    """Write miRNA sequence to a temporary FASTA file for IntaRNA input."""
    path = output_dir / f"{mirna.name.replace('-', '_')}_query.fasta"
    path.write_text(f">{mirna.name}\n{mirna.sequence}\n")
    return path


def _write_variant_fasta(variant: Variant, output_dir: Path) -> Path:
    """Write variant sequence to a FASTA file for tool input."""
    path = output_dir / f"{variant.binary_label}_target.fasta"
    path.write_text(f">{variant.fasta_header}\n{variant.sequence}\n")
    return path


# ---------------------------------------------------------------------------
# Private helpers — IntaRNA
# ---------------------------------------------------------------------------


def _build_intarna_command(
    target_fasta: Path,
    query_fasta: Path,
    output_csv: Path,
    config: PipelineConfig,
) -> list[str]:
    """Construct the IntaRNA command list from config parameters."""
    p = config.interaction_analysis.intarna_params
    cmd = [
        "IntaRNA",
        "-t",
        str(target_fasta),
        "-q",
        str(query_fasta),
        f"--outMode={p.get('out_mode', 'C')}",
        f"--outCsvCols={p.get('out_csv_cols', 'id1,id2,E,hybridDB,start1,end1,start2,end2')}",
        f"--seedBP={p.get('seed_bp', 7)}",
        f"--seedMaxUP={p.get('seed_max_up', 0)}",
        f"--tAccW={p.get('tAccW', 150)}",
        f"--tAccL={p.get('tAccL', 100)}",
        "--out",
        str(output_csv),
    ]
    return cmd


def _run_intarna(
    target_fasta: Path,
    query_fasta: Path,
    variant_label: str,
    mirna: MiRNAEntry,
    config: PipelineConfig,
) -> InteractionResult:
    """
    Run IntaRNA and parse the best interaction from the CSV output.
    Returns an InteractionResult with None fields if no interaction is found.

    Raises:
        RuntimeError: if IntaRNA exits with a non-zero return code.
    """
    output_csv = (
        config.interaction_analysis.output_dir
        / f"{variant_label}_{mirna.name}_intarna.csv"
    )
    cmd = _build_intarna_command(target_fasta, query_fasta, output_csv, config)

    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"IntaRNA failed for variant '{variant_label}', miRNA '{mirna.name}' "
            f"(exit code {e.returncode}):\n{e.stderr}"
        ) from e
    except FileNotFoundError:
        raise RuntimeError(
            "IntaRNA executable not found. "
            "Ensure IntaRNA is installed and active in your conda environment."
        )

    return _parse_intarna_csv(output_csv, variant_label, mirna.name)


def _parse_intarna_csv(
    csv_path: Path,
    variant_label: str,
    mirna_name: str,
) -> InteractionResult:
    """
    Parse IntaRNA CSV output and return the best (lowest energy) interaction.
    IntaRNA uses semicolons as delimiters in CSV output mode.
    """
    result = InteractionResult(variant_label=variant_label, mirna_name=mirna_name)

    if not csv_path.exists():
        logger.warning(f"IntaRNA output not found: {csv_path}")
        return result

    try:
        df = pd.read_csv(csv_path, sep=";")
    except Exception as e:
        logger.warning(f"Could not parse IntaRNA CSV {csv_path}: {e}")
        return result

    if df.empty:
        logger.info(
            f"No interaction found: variant={variant_label}, miRNA={mirna_name}"
        )
        return result

    best = df.iloc[0]

    # Column names vary slightly between IntaRNA versions — handle both
    result.binding_energy = _safe_float(best, ["E"])
    result.target_start = _safe_int(best, ["start1", "startT"])
    result.target_end = _safe_int(best, ["end1", "endT"])
    result.query_start = _safe_int(best, ["start2", "startQ"])
    result.query_end = _safe_int(best, ["end2", "endQ"])
    result.hybrid_structure = _safe_str(best, ["hybridDB", "hybridDBfull"])

    return result


# ---------------------------------------------------------------------------
# Private helpers — RNAplfold
# ---------------------------------------------------------------------------


def _run_rnaplfold(
    target_fasta: Path,
    variant_label: str,
    mirna: MiRNAEntry,
    config: PipelineConfig,
) -> AccessibilityResult:
    """
    Run RNAplfold on a variant sequence and extract mean unpaired probability
    over the miRNA's target region.

    RNAplfold writes lunp files to the current directory, so we run it
    from the accessibility output directory.

    Raises:
        RuntimeError: if RNAplfold exits with a non-zero return code.
    """
    acc_dir = config.accessibility.output_dir
    acc_dir.mkdir(parents=True, exist_ok=True)

    acc_cfg = config.accessibility
    region_len = (mirna.target_end or 1) - (mirna.target_start or 1) + 1

    cmd = [
        "RNAplfold",
        f"-W",
        str(acc_cfg.window),
        f"-L",
        str(acc_cfg.max_bp_span),
        "-u",
        str(region_len),
    ]

    try:
        with open(target_fasta) as fasta_in:
            subprocess.run(
                cmd,
                stdin=fasta_in,
                capture_output=True,
                text=True,
                check=True,
                cwd=str(acc_dir),  # lunp files land here
            )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"RNAplfold failed for variant '{variant_label}' "
            f"(exit code {e.returncode}):\n{e.stderr}"
        ) from e
    except FileNotFoundError:
        raise RuntimeError(
            "RNAplfold executable not found. "
            "Ensure ViennaRNA is installed and active in your conda environment."
        )

    # RNAplfold names the lunp file after the sequence ID in the FASTA header
    lunp_file = acc_dir / f"{variant_label}_lunp"
    if not lunp_file.exists():
        # Try the default name RNAplfold may use
        lunp_candidates = list(acc_dir.glob("*_lunp"))
        if lunp_candidates:
            lunp_file = lunp_candidates[0]

    return _parse_lunp(
        lunp_file, variant_label, mirna.name, mirna.target_start, mirna.target_end
    )


def _parse_lunp(
    lunp_file: Path,
    variant_label: str,
    mirna_name: str,
    target_start: int | None,
    target_end: int | None,
) -> AccessibilityResult:
    """
    Parse an RNAplfold _lunp file and compute mean unpaired probability
    over the target region.

    lunp file format (after 2-line header):
        position    prob_length_1    prob_length_2 ...
    """
    result = AccessibilityResult(variant_label=variant_label, mirna_name=mirna_name)

    if not lunp_file.exists():
        logger.warning(f"lunp file not found: {lunp_file}")
        return result

    scores: list[float] = []
    position_scores: dict[int, float] = {}

    with lunp_file.open() as f:
        for _ in range(2):  # skip 2-line header
            next(f)
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            pos = int(parts[0])
            prob = float(parts[1])  # column 1 = unpaired probability for length u
            position_scores[pos] = prob
            if target_start is not None and target_end is not None:
                if target_start <= pos <= target_end:
                    scores.append(prob)

    result.position_scores = position_scores
    result.mean_accessibility = sum(scores) / len(scores) if scores else None

    return result


# ---------------------------------------------------------------------------
# Utility — safe column access across IntaRNA versions
# ---------------------------------------------------------------------------


def _safe_float(row: pd.Series, candidates: list[str]) -> float | None:
    for col in candidates:
        if col in row.index:
            try:
                return float(row[col])
            except (ValueError, TypeError):
                pass
    return None


def _safe_int(row: pd.Series, candidates: list[str]) -> int | None:
    for col in candidates:
        if col in row.index:
            try:
                return int(row[col])
            except (ValueError, TypeError):
                pass
    return None


def _safe_str(row: pd.Series, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            return str(row[col])
    return None
