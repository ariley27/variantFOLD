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
    target_start: int | None = None      # 1-based start in target sequence
    target_end: int | None = None        # 1-based end in target sequence
    query_start: int | None = None       # 1-based start in miRNA
    query_end: int | None = None         # 1-based end in miRNA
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
    mean_accessibility is averaged over the binding region used by IntaRNA
    for this specific variant (not the static config region).
    """

    variant_label: str
    mirna_name: str
    mean_accessibility: float | None = None       # mean unpaired prob in binding region
    position_scores: dict[int, float] = field(default_factory=dict)  # {position: prob}

    def to_dict(self) -> dict:
        return {
            "variant_label": self.variant_label,
            "mirna_name": self.mirna_name,
            "mean_accessibility": self.mean_accessibility,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AccessibilityResult":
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

    RNAplfold accessibility is extracted at the binding site predicted by
    IntaRNA for that specific variant — not the static config region — so
    that accessibility tracks where the miRNA actually binds.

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
            # Write the variant FASTA with binary_label as the sequence ID.
            # This is critical: RNAplfold derives the lunp filename from the
            # sequence ID (first whitespace-delimited token of the header).
            # Using binary_label here makes the lunp filename deterministic.
            variant_fasta = _write_variant_fasta(variant, intarna_dir)

            # --- IntaRNA ---
            logger.info(
                f"Running IntaRNA: variant={variant.binary_label}, miRNA={mirna.name}"
            )
            intarna_result = _run_intarna(
                variant_fasta, mirna_fasta, variant.binary_label, mirna, config
            )
            interaction_results.append(intarna_result)

            # --- RNAplfold ---
            if config.accessibility.enabled:
                logger.info(
                    f"Running RNAplfold: variant={variant.binary_label}"
                )
                # Use the IntaRNA-predicted binding coordinates as the extraction
                # region so accessibility reflects where this variant actually binds.
                # Fall back to the config target_region if IntaRNA returned nothing.
                binding_start = intarna_result.target_start or mirna.target_start
                binding_end   = intarna_result.target_end   or mirna.target_end

                acc_result = _run_rnaplfold(
                    variant_fasta,
                    variant.binary_label,
                    mirna,
                    binding_start,
                    binding_end,
                    config,
                )
                accessibility_results.append(acc_result)

    save_interaction_results(interaction_results, accessibility_results, intarna_dir)
    logger.info(
        f"Interaction analysis complete: "
        f"{len(interaction_results)} IntaRNA result(s), "
        f"{len(accessibility_results)} accessibility result(s)."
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
    """
    Write variant sequence to a FASTA file for tool input.

    The FASTA header uses binary_label as the sequence ID (first token),
    followed by the full descriptive header. This guarantees that
    RNAplfold names its output file '{binary_label}_lunp', which is
    deterministic and unique per variant.

    Format:  >{binary_label} {full_fasta_header}
    Example: >0010 0010_Tgfbr2_3UTR | SNP1_C57BL6J_SNP2_129S1_SvImJ
    """
    path = output_dir / f"{variant.binary_label}_target.fasta"
    path.write_text(f">{variant.binary_label} {variant.fasta_header}\n{variant.sequence}\n")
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
        "-t", str(target_fasta),
        "-q", str(query_fasta),
        f"--outMode={p.get('out_mode', 'C')}",
        f"--outCsvCols={p.get('out_csv_cols', 'id1,id2,E,hybridDB,start1,end1,start2,end2')}",
        f"--seedBP={p.get('seed_bp', 7)}",
        f"--seedMaxUP={p.get('seed_max_up', 0)}",
        f"--tAccW={p.get('tAccW', 150)}",
        f"--tAccL={p.get('tAccL', 100)}",
        "--out", str(output_csv),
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
        logger.info(f"No interaction found: variant={variant_label}, miRNA={mirna_name}")
        return result

    best = df.iloc[0]

    result.binding_energy   = _safe_float(best, ["E"])
    result.target_start     = _safe_int(best, ["start1", "startT"])
    result.target_end       = _safe_int(best, ["end1", "endT"])
    result.query_start      = _safe_int(best, ["start2", "startQ"])
    result.query_end        = _safe_int(best, ["end2", "endQ"])
    result.hybrid_structure = _safe_str(best, ["hybridDB", "hybridDBfull"])

    return result


# ---------------------------------------------------------------------------
# Private helpers — RNAplfold
# ---------------------------------------------------------------------------


def _run_rnaplfold(
    target_fasta: Path,
    variant_label: str,
    mirna: MiRNAEntry,
    binding_start: int | None,
    binding_end: int | None,
    config: PipelineConfig,
) -> AccessibilityResult:
    """
    Run RNAplfold on a variant sequence and extract mean unpaired probability
    over the actual binding region for this variant.

    Design notes
    ------------
    lunp filename
        RNAplfold names the output file after the sequence ID — the first
        whitespace-delimited token of the FASTA header.  _write_variant_fasta
        ensures that token is always the binary_label, making the expected
        lunp path deterministic: {acc_dir}/{binary_label}_lunp.

    -u parameter
        Must be >= the length of the region we want to query. We set it to
        binding_end so that every position up to the furthest binding site
        position carries a valid probability. This is safe even when
        binding_end equals the full sequence length (RNAplfold handles it).

    Extraction region
        We pass the IntaRNA-predicted binding_start/binding_end so that the
        returned accessibility reflects where this variant's miRNA actually
        binds, not the static config target_region.

    Raises:
        RuntimeError: if RNAplfold exits with a non-zero return code.
    """
    acc_dir = config.accessibility.output_dir
    acc_dir.mkdir(parents=True, exist_ok=True)

    acc_cfg = config.accessibility

    # -u must cover at least the furthest position we will query.
    # Fall back to the config target_end if binding_end is None.
    u_param = binding_end or mirna.target_end or 30

    cmd = [
        "RNAplfold",
        "-W", str(acc_cfg.window),
        "-L", str(acc_cfg.max_bp_span),
        "-u", str(u_param),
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

    # The lunp filename is guaranteed to be {binary_label}_lunp because
    # _write_variant_fasta wrote the header as ">{binary_label} ...".
    lunp_file = acc_dir / f"{variant_label}_lunp"
    if not lunp_file.exists():
        logger.warning(
            f"Expected lunp file not found: {lunp_file}. "
            f"Check that the FASTA sequence ID matches '{variant_label}'."
        )
        return AccessibilityResult(variant_label=variant_label, mirna_name=mirna.name)

    return _parse_lunp(
        lunp_file,
        variant_label,
        mirna.name,
        binding_start,
        binding_end,
        u_param,
    )


def _parse_lunp(
    lunp_file: Path,
    variant_label: str,
    mirna_name: str,
    target_start: int | None,
    target_end: int | None,
    u_param: int,
) -> AccessibilityResult:
    """
    Parse an RNAplfold _lunp file and compute mean unpaired probability
    over the target region.

    lunp file format (after 2-line header):
        #i    l=1    l=2    ...    l=u_param
        1     p(1,1) p(1,2) ...    p(1,u)
        2     p(2,1) p(2,2) ...    p(2,u)
        ...

    p(i, l) = probability that nucleotides [i-l+1 .. i] are all unpaired.
    We want l = binding site length = (target_end - target_start + 1), which
    is the column index that matches the window length of the miRNA duplex.
    Column 1 (index 0 after position) = l=1 (single-nucleotide unpaired prob).
    Column k = l=k.

    Strategy: select the column corresponding to the binding site length.
    If that column does not exist (u_param was set smaller), fall back to
    column 1 (per-nucleotide unpaired probability) and take the mean over
    positions in [target_start, target_end].
    """
    result = AccessibilityResult(variant_label=variant_label, mirna_name=mirna_name)

    if not lunp_file.exists():
        logger.warning(f"lunp file not found: {lunp_file}")
        return result

    # Determine which column to read.
    # If binding coordinates are known, read the column matching site length.
    # Otherwise fall back to l=1 (single-nucleotide unpaired probability).
    if target_start is not None and target_end is not None:
        site_len = target_end - target_start + 1
        col_index = min(site_len, u_param)  # 1-based column (l=col_index)
    else:
        col_index = 1

    scores: list[float] = []
    position_scores: dict[int, float] = {}

    with lunp_file.open() as f:
        for _ in range(2):      # skip 2-line header
            next(f)
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            pos = int(parts[0])

            # parts[0] = position; parts[1] = l=1; parts[col_index] = l=col_index
            # Guard against lines that are shorter than expected.
            if len(parts) <= col_index:
                col_index = len(parts) - 1  # graceful degradation

            try:
                prob = float(parts[col_index])
            except (ValueError, IndexError):
                logger.debug(f"Skipping malformed lunp line at position {pos}")
                continue

            position_scores[pos] = prob

            if target_start is not None and target_end is not None:
                if target_start <= pos <= target_end:
                    scores.append(prob)

    result.position_scores = position_scores
    result.mean_accessibility = sum(scores) / len(scores) if scores else None

    if result.mean_accessibility is None:
        logger.warning(
            f"No positions in [{target_start}, {target_end}] found in lunp "
            f"for variant '{variant_label}'. Check target coordinates."
        )

    return result


# ---------------------------------------------------------------------------
# Persistence — save / load
# ---------------------------------------------------------------------------


def save_interaction_results(
    interaction_results: list[InteractionResult],
    accessibility_results: list[AccessibilityResult],
    output_dir: Path,
) -> None:
    """Persist interaction and accessibility results as JSON for stage-skipping."""
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "interaction_results.json").write_text(
        json.dumps([r.to_dict() for r in interaction_results], indent=2)
    )
    (output_dir / "accessibility_results.json").write_text(
        json.dumps([r.to_dict() for r in accessibility_results], indent=2)
    )
    logger.debug(f"Interaction results saved to {output_dir}")


def load_interaction_results(
    config: PipelineConfig,
) -> tuple[list[InteractionResult], list[AccessibilityResult]]:
    """Load previously saved interaction and accessibility results from JSON."""
    output_dir = config.interaction_analysis.output_dir

    int_path = output_dir / "interaction_results.json"
    acc_path = output_dir / "accessibility_results.json"

    if not int_path.exists():
        raise FileNotFoundError(
            f"Interaction results file not found: {int_path}. "
            "Re-run the interaction stage or remove --start-from."
        )
    if not acc_path.exists():
        raise FileNotFoundError(
            f"Accessibility results file not found: {acc_path}. "
            "Re-run the interaction stage or remove --start-from."
        )

    interaction_results = [
        InteractionResult.from_dict(d) for d in json.loads(int_path.read_text())
    ]
    accessibility_results = [
        AccessibilityResult.from_dict(d) for d in json.loads(acc_path.read_text())
    ]

    logger.info(
        f"Loaded {len(interaction_results)} interaction result(s) and "
        f"{len(accessibility_results)} accessibility result(s) from disk."
    )
    return interaction_results, accessibility_results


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
