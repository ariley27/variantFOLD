"""
variant_generation.py
Generates all combinatorial SNP variant sequences from a reference sequence
and a set of detected SNPs. Writes each variant to a FASTA file.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from src.config_loader import PipelineConfig
from src.utils import Sequence, SNP, Variant

logger = logging.getLogger(__name__)


def generate_variants(
    reference: Sequence,
    snps: list[SNP],
    config: PipelineConfig,
) -> list[Variant]:
    """
    Generate all combinatorial variants from the reference sequence and SNPs.

    For N SNPs, 2^N combinations are possible. Each position is either the
    reference allele (bit=0) or the first alternate allele found at that
    position (bit=1). The reference and full-alternate variants are always
    included.

    Respects max_combinations and sample_mode from config.

    Args:
        reference:  The reference Sequence object.
        snps:       List of SNP objects sorted by position (from snp_detection).
        config:     Pipeline config.

    Returns:
        List of Variant objects sorted by binary label.
    """
    n = len(snps)
    total = 2**n

    logger.info(f"Generating variants: {n} SNP(s) → {total} possible combination(s).")

    # Build the full index of all binary labels (0 to 2^n - 1)
    all_labels = [format(i, f"0{n}b") for i in range(total)]

    selected_labels = _apply_combination_limit(all_labels, config, n, total)
    variants = [
        _build_variant(label, reference, snps, config) for label in selected_labels
    ]

    logger.info(f"Generated {len(variants)} variant(s).")
    return variants


def write_variants_to_fasta(variants: list[Variant], output_dir: Path) -> None:
    """
    Write each variant to its own FASTA file in output_dir.

    File names follow the pattern: {binary_label}_variant.fasta
    e.g. 0010_variant.fasta

    Args:
        variants:   List of Variant objects.
        output_dir: Directory to write FASTA files into (created if absent).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        filename = output_dir / f"{variant.binary_label}_variant.fasta"
        with filename.open("w") as f:
            f.write(f">{variant.fasta_header}\n{variant.sequence}\n")
        logger.debug(f"Written: {filename.name}")

    logger.info(f"FASTA files written to: {output_dir}")


def load_variants_from_fasta(output_dir: Path) -> list[Variant]:
    """
    Reconstruct Variant objects from FASTA files previously written by
    write_variants_to_fasta. Used when skipping the variant generation stage.

    Reads all files matching the pattern {binary_label}_variant.fasta in
    output_dir. Returns variants sorted by binary_label.

    Note: allele_map is not stored in FASTA files and will be empty on
    loaded variants. Downstream stages only require binary_label, sequence,
    and fasta_header.

    Args:
        output_dir: Directory containing *_variant.fasta files.

    Returns:
        List of Variant objects sorted by binary_label.

    Raises:
        FileNotFoundError: If output_dir does not exist or contains no variant files.
    """
    if not output_dir.exists():
        raise FileNotFoundError(
            f"Variant output directory not found: {output_dir}. "
            "Run the pipeline from the variant generation stage first."
        )

    fasta_files = sorted(output_dir.glob("*_variant.fasta"))
    if not fasta_files:
        raise FileNotFoundError(
            f"No variant FASTA files found in: {output_dir}. "
            "Run the pipeline from the variant generation stage first."
        )

    variants: list[Variant] = []
    for fasta_path in fasta_files:
        binary_label = fasta_path.name.removesuffix("_variant.fasta")
        lines = fasta_path.read_text().splitlines()
        if len(lines) < 2 or not lines[0].startswith(">"):
            raise ValueError(f"Malformed FASTA file: {fasta_path}")
        fasta_header = lines[0][1:]  # strip leading '>'
        sequence = "".join(lines[1:])
        variants.append(
            Variant(
                binary_label=binary_label,
                sequence=sequence,
                allele_map={},
                fasta_header=fasta_header,
            )
        )
        logger.debug(f"Loaded: {fasta_path.name}")

    logger.info(f"Loaded {len(variants)} variant(s) from: {output_dir}")
    return variants


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _apply_combination_limit(
    all_labels: list[str],
    config: PipelineConfig,
    n: int,
    total: int,
) -> list[str]:
    """
    Return the list of binary labels to generate, respecting max_combinations.

    - If total <= max_combinations (or max_combinations is None): return all.
    - If total > max_combinations and sample_mode is False: raise ValueError.
    - If total > max_combinations and sample_mode is True: randomly sample,
      always preserving the all-reference ("000...0") and all-alternate
      ("111...1") labels.
    """
    max_comb = config.variant_generation.max_combinations

    if max_comb is None or total <= max_comb:
        return all_labels

    if not config.variant_generation.sample_mode:
        raise ValueError(
            f"{total:,} combinations (2^{n}) exceeds max_combinations={max_comb:,}. "
            "Either increase max_combinations or set sample_mode: true in config "
            "to randomly sample variants instead."
        )

    # Sample mode: preserve pure reference and pure alternate, sample the rest
    seed = config.variant_generation.sample_seed
    rng = random.Random(seed)

    pure_ref = "0" * n
    pure_alt = "1" * n
    protected = {pure_ref, pure_alt}
    remaining = [lbl for lbl in all_labels if lbl not in protected]

    n_sample = max_comb - len(protected)
    sampled = rng.sample(remaining, min(n_sample, len(remaining)))
    selected = sorted(protected | set(sampled))

    logger.warning(
        f"sample_mode enabled: sampled {len(selected)} of {total:,} variants "
        f"(seed={seed})."
    )
    return selected


def _build_variant(
    binary_label: str,
    reference: Sequence,
    snps: list[SNP],
    config: PipelineConfig,
) -> Variant:
    """
    Construct a single Variant from a binary label string.

    Each bit in binary_label corresponds to one SNP in order:
      '0' → use the reference allele at that position
      '1' → use the first non-reference allele at that position
    """
    seq_list = list(reference.sequence)
    allele_map: dict[int, str] = {}
    ref_label = reference.label

    for bit, snp in zip(binary_label, snps):
        idx = snp.position - 1  # convert 1-based to 0-based

        if bit == "0":
            allele_map[snp.position] = ref_label
            # sequence already holds reference bases — no change needed
        else:
            alt_label = _get_alt_label(snp, ref_label)
            seq_list[idx] = snp.allele_for(alt_label)
            allele_map[snp.position] = alt_label

    return Variant(
        binary_label=binary_label,
        sequence="".join(seq_list),
        allele_map=allele_map,
        fasta_header=_build_fasta_header(binary_label, snps, allele_map, config),
    )


def _get_alt_label(snp: SNP, ref_label: str) -> str:
    """
    Return the first non-reference label from a SNP's alleles dict.
    Raises ValueError if no alternate allele exists.
    """
    for label in snp.alleles:
        if label != ref_label:
            return label
    raise ValueError(
        f"SNP at position {snp.position} has no alternate allele "
        f"(only label present is '{ref_label}')."
    )


def _build_fasta_header(
    binary_label: str,
    snps: list[SNP],
    allele_map: dict[int, str],
    config: PipelineConfig,
) -> str:
    """
    Build a human-readable FASTA header for a variant.

    Format:
        {binary_label}_{region_label} | SNP1_{label}_SNP2_{label}_...

    Example:
        0010_Tgfbr2_3UTR | SNP1_C57BL6J_SNP2_129S1_SvImJ_SNP3_C57BL6J_SNP4_C57BL6J
    """
    region_label = config.variant_generation.region_label
    snp_parts = [f"SNP{i + 1}_{allele_map[snp.position]}" for i, snp in enumerate(snps)]
    snp_str = "_".join(snp_parts)
    return f"{binary_label}_{region_label} | {snp_str}"
