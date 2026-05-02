"""
snp_detection.py
Detects SNP positions across a set of aligned Sequence objects.
Compares every non-reference sequence against the reference.
Returns a list of SNP objects with per-label alleles.
"""

from __future__ import annotations

import logging

from src.config_loader import PipelineConfig
from src.utils import Sequence, SNP

logger = logging.getLogger(__name__)


def detect_snps(sequences: list[Sequence], config: PipelineConfig) -> list[SNP]:
    """
    Detect all SNP positions across aligned sequences.

    Each position where any non-reference sequence differs from the reference
    is recorded as a SNP. Alleles for ALL sequences are stored at that position,
    including the reference, so downstream modules have complete information.

    Args:
        sequences: List of Sequence objects (reference must be present).
        config:    Pipeline config (provides max_snps limit).

    Returns:
        List of SNP objects sorted by position (1-based).

    Raises:
        ValueError: if no reference sequence is found, or if detected SNP
                    count exceeds config.snp_detection.max_snps.
    """
    reference = _get_reference(sequences)
    non_references = [s for s in sequences if not s.is_reference]

    logger.info(
        f"Detecting SNPs: reference='{reference.label}', "
        f"comparing {len(non_references)} other sequence(s)."
    )

    snp_positions = _find_snp_positions(reference, non_references)
    snps = _build_snps(snp_positions, sequences)

    _enforce_snp_limit(snps, config.snp_detection.max_snps)
    _log_snp_summary(snps, reference.label)

    return snps


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _get_reference(sequences: list[Sequence]) -> Sequence:
    """Return the reference sequence. Raises if none or multiple found."""
    refs = [s for s in sequences if s.is_reference]
    if not refs:
        raise ValueError(
            "No reference sequence found. Ensure one sequence has is_reference=True."
        )
    if len(refs) > 1:
        raise ValueError(
            f"Multiple reference sequences found: {[s.label for s in refs]}. "
            "Exactly one sequence must be the reference."
        )
    return refs[0]


def _find_snp_positions(
    reference: Sequence, non_references: list[Sequence]
) -> set[int]:
    """
    Return the set of 0-based positions where any non-reference sequence
    differs from the reference.
    """
    snp_positions: set[int] = set()

    for alt in non_references:
        for i, (ref_base, alt_base) in enumerate(zip(reference.sequence, alt.sequence)):
            if ref_base != alt_base:
                snp_positions.add(i)

    return snp_positions


def _build_snps(positions: set[int], sequences: list[Sequence]) -> list[SNP]:
    """
    Build SNP objects for each detected position.
    Alleles for ALL sequences are recorded at each SNP site.
    Positions are converted to 1-based for biological convention.
    """
    snps: list[SNP] = []

    for i in sorted(positions):
        alleles = {seq.label: seq.sequence[i] for seq in sequences}
        snps.append(SNP(position=i + 1, alleles=alleles))

    return snps


def _enforce_snp_limit(snps: list[SNP], max_snps: int | None) -> None:
    """
    Raise ValueError if SNP count exceeds the configured maximum.
    This prevents accidental combinatorial explosion in variant generation.
    """
    if max_snps is None:
        return

    n = len(snps)
    if n > max_snps:
        raise ValueError(
            f"Detected {n} SNPs, which exceeds the configured max_snps limit of {max_snps}. "
            f"This would generate up to 2^{n} = {2**n:,} variant combinations. "
            "To proceed, increase max_snps in config or enable sample_mode in variant_generation."
        )


def _log_snp_summary(snps: list[SNP], ref_label: str) -> None:
    """Log a readable summary of all detected SNPs."""
    logger.info(f"Detected {len(snps)} SNP(s):")
    for snp in snps:
        ref_allele = snp.alleles.get(ref_label, "?")
        alt_alleles = {k: v for k, v in snp.alleles.items() if k != ref_label}
        alt_str = ", ".join(f"{k}={v}" for k, v in alt_alleles.items())
        logger.info(f"  Position {snp.position}: {ref_label}={ref_allele} | {alt_str}")
