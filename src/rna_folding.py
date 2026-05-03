"""
rna_folding.py
Runs RNAfold on variant sequences and parses thermodynamic output.
Designed for easy extension to other ViennaRNA tools (RNAplfold, RNAalifold).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from src.config_loader import PipelineConfig
from src.utils import Variant

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class FoldingResult:
    """
    Stores all thermodynamic metrics produced by RNAfold for a single variant.
    Fields are None if the corresponding RNAfold flag was not enabled or
    the value could not be parsed.
    """

    variant_label: str  # binary label e.g. "0010"
    mfe: float | None = None  # Minimum Free Energy (kcal/mol)
    mfe_structure: str | None = None  # MFE dot-bracket structure
    ensemble_free_energy: float | None = None
    mfe_frequency: float | None = None  # Frequency of MFE structure in ensemble
    ensemble_diversity: float | None = None
    mea: float | None = None  # Maximum Expected Accuracy score
    mea_structure: str | None = None  # MEA dot-bracket structure
    centroid_free_energy: float | None = None  # CFE
    centroid_structure: str | None = None

    def to_dict(self) -> dict:
        return {
            "variant_label": self.variant_label,
            "MFE": self.mfe,
            "mfe_structure": self.mfe_structure,
            "ensemble_free_energy": self.ensemble_free_energy,
            "mfe_frequency": self.mfe_frequency,
            "ensemble_diversity": self.ensemble_diversity,
            "MEA": self.mea,
            "mea_structure": self.mea_structure,
            "CFE": self.centroid_free_energy,
            "centroid_structure": self.centroid_structure,
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "FoldingResult":
        """Reconstruct a FoldingResult from a dict (e.g. loaded from JSON)."""
        return cls(
            variant_label=d["variant_label"],
            mfe=d.get("MFE"),
            mfe_structure=d.get("mfe_structure"),
            ensemble_free_energy=d.get("ensemble_free_energy"),
            mfe_frequency=d.get("mfe_frequency"),
            ensemble_diversity=d.get("ensemble_diversity"),
            mea=d.get("MEA"),
            mea_structure=d.get("mea_structure"),
            centroid_free_energy=d.get("CFE"),
            centroid_structure=d.get("centroid_structure"),
        )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def run_rnafold_all(
    variants: list[Variant],
    config: PipelineConfig,
) -> list[FoldingResult]:
    """
    Run RNAfold on every variant and return a list of FoldingResult objects.

    Args:
        variants: List of Variant objects from variant_generation.
        config:   Pipeline config (provides flags, temperature, output_dir).

    Returns:
        List of FoldingResult objects, one per variant.
    """
    output_dir = config.rna_folding.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for variant in variants:
        logger.info(f"Running RNAfold on variant: {variant.binary_label}")
        sequence = _extract_region(variant.sequence, config)
        raw_output = _run_rnafold(sequence, variant.binary_label, config, output_dir)
        result = _parse_rnafold_output(raw_output, variant.binary_label)
        results.append(result)
        logger.debug(f"  MFE={result.mfe}, MEA={result.mea}")

    logger.info(f"RNAfold complete: {len(results)} variant(s) processed.")
    return results

def save_folding_results(results: list[FoldingResult], output_dir: Path) -> Path:
    """
    Serialize parsed FoldingResult objects to JSON for checkpoint reuse.
    Written to <output_dir>/folding_results.json.
    Returns the path of the written file.
    """
    out_path = output_dir / "folding_results.json"
    with out_path.open("w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    logger.info(f"Folding results serialized: {out_path}")
    return out_path
 
 
def load_folding_results(config: PipelineConfig) -> list[FoldingResult]:
    """
    Reload FoldingResult objects from the JSON checkpoint written by
    save_folding_results(). Called by main.py when --from-stage skips
    the folding stage.
 
    Raises:
        FileNotFoundError: if the checkpoint file does not exist.
    """
    json_path = config.rna_folding.output_dir / "folding_results.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Folding checkpoint not found: {json_path}\n"
            "Run the pipeline from 'folding' stage or earlier first."
        )
    with json_path.open() as f:
        data = json.load(f)
    results = [FoldingResult.from_dict(d) for d in data]
    logger.info(f"Loaded {len(results)} folding result(s) from {json_path}")
    return results

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_region(sequence: str, config: PipelineConfig) -> str:
    """
    Return a subsequence if a folding region is defined in config.
    Coordinates are 1-based inclusive; converted to 0-based slicing.
    Returns full sequence if no region is defined.
    """
    region = config.rna_folding.region
    if not region.is_defined:
        return sequence

    start = region.start - 1  # 1-based → 0-based
    end = region.end  # inclusive end → exclusive slice end
    extracted = sequence[start:end]

    if not extracted:
        raise ValueError(
            f"Folding region [{region.start}, {region.end}] produced an empty "
            f"subsequence. Check that coordinates are within sequence length."
        )
    return extracted


def _build_rnafold_command(config: PipelineConfig) -> list[str]:
    """Build the RNAfold command from config parameters."""
    cmd = [
        "RNAfold",
        f"--temp={config.rna_folding.temperature}",
        "--noPS",  # suppress PostScript structure plots
    ]
    if config.rna_folding.compute_partfunc:
        cmd.append("--partfunc")
    if config.rna_folding.compute_mea:
        cmd.append("--MEA")
    return cmd


def _run_rnafold(
    sequence: str,
    variant_label: str,
    config: PipelineConfig,
    output_dir: Path,
) -> str:
    """
    Execute RNAfold via subprocess, passing the sequence on stdin.
    Saves raw output to a text file for reproducibility.
    Returns the raw stdout string.

    Raises:
        RuntimeError: if RNAfold exits with a non-zero return code.
    """
    cmd = _build_rnafold_command(config)

    try:
        proc = subprocess.run(
            cmd,
            input=sequence,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"RNAfold failed for variant '{variant_label}' "
            f"(exit code {e.returncode}):\n{e.stderr}"
        ) from e
    except FileNotFoundError:
        raise RuntimeError(
            "RNAfold executable not found. "
            "Ensure ViennaRNA is installed and active in your conda environment."
        )

    raw_output = proc.stdout

    # Save raw output for reproducibility
    out_file = output_dir / f"{variant_label}_rnafold.txt"
    out_file.write_text(raw_output)

    return raw_output


def _parse_rnafold_output(raw_output: str, variant_label: str) -> FoldingResult:
    """
    Parse RNAfold stdout into a FoldingResult.

    RNAfold output structure (with --partfunc --MEA):
        Line 1: sequence
        Line 2: MFE structure + (energy)
        Line 3: ensemble structure + [ensemble_free_energy]
        Line 4: centroid structure + {CFE d=X}
        Line 5: MEA structure + MEA=X; MEA_energy (energy)
        Lines 6+: frequency of mfe structure..., ensemble diversity...
    """
    result = FoldingResult(variant_label=variant_label)

    # MFE: dot-bracket string followed by energy in parentheses
    mfe_match = re.search(
        r"^([.()]+)\s+\(\s*([+-]?\d+\.\d+)\)", raw_output, re.MULTILINE
    )
    if mfe_match:
        result.mfe_structure = mfe_match.group(1)
        result.mfe = float(mfe_match.group(2))

    # Ensemble free energy: value in square brackets
    ensemble_match = re.search(r"\[\s*([+-]?\d+\.\d+)\]", raw_output)
    if ensemble_match:
        result.ensemble_free_energy = float(ensemble_match.group(1))

    # Centroid free energy: value in curly braces followed by d=
    centroid_match = re.search(
        r"^([.()]+)\s+\{\s*([+-]?\d+\.\d+)\s+d=", raw_output, re.MULTILINE
    )
    if centroid_match:
        result.centroid_structure = centroid_match.group(1)
        result.centroid_free_energy = float(centroid_match.group(2))

    # MEA score
    mea_score_match = re.search(r"MEA=(\d+\.\d+)", raw_output)
    if mea_score_match:
        result.mea = float(mea_score_match.group(1))

    # MEA structure: line containing MEA= also starts with dot-bracket
    mea_struct_match = re.search(r"^([.()]+)\s+.*MEA=", raw_output, re.MULTILINE)
    if mea_struct_match:
        result.mea_structure = mea_struct_match.group(1)

    # Frequency of MFE structure in ensemble
    freq_match = re.search(
        r"frequency of mfe structure in ensemble\s+([0-9.e+-]+)", raw_output
    )
    if freq_match:
        result.mfe_frequency = float(freq_match.group(1))

    # Ensemble diversity
    diversity_match = re.search(r"ensemble diversity\s+(\d+\.\d+)", raw_output)
    if diversity_match:
        result.ensemble_diversity = float(diversity_match.group(1))

    return result
