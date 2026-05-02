"""
input_processing.py
Reads and validates input FASTA sequences defined in the pipeline config.
Returns a list of Sequence objects ready for SNP detection.
"""

from __future__ import annotations

import logging
from pathlib import Path

from src.config_loader import PipelineConfig
from src.utils import Sequence

logger = logging.getLogger(__name__)

# Accepted nucleotide characters (IUPAC standard, case-insensitive)
VALID_BASES = set("ATGCUatgcuNnRrYySsWwKkMmBbDdHhVv")


def load_sequences(config: PipelineConfig) -> list[Sequence]:
    """
    Load and validate all input sequences defined in config.

    Returns a list of Sequence objects. The reference sequence is always
    first in the returned list.

    Raises:
        FileNotFoundError: if any input file is missing.
        ValueError: if sequences fail validation (invalid bases, length mismatch).
    """
    entries = config.input.sequence_entries
    sequences: list[Sequence] = []

    for entry in entries:
        logger.info(f"Loading sequence '{entry.label}' from {entry.path}")
        header, seq = _read_fasta(entry.path)
        _validate_bases(seq, entry.label)
        sequences.append(
            Sequence(
                label=entry.label,
                fasta_header=header,
                sequence=seq,
                is_reference=entry.is_reference,
                source_path=str(entry.path),
            )
        )
        logger.debug(f"  Header : {header}")
        logger.debug(f"  Length : {len(seq)} bp")

    if config.input.aligned:
        _validate_lengths(sequences)

    # Always return reference first for consistent downstream ordering
    sequences.sort(key=lambda s: (0 if s.is_reference else 1, s.label))

    logger.info(f"Loaded {len(sequences)} sequence(s) successfully.")
    return sequences


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _read_fasta(path: Path) -> tuple[str, str]:
    """
    Parse a single-record FASTA file.

    Returns (header, sequence). Multi-line sequences are joined.
    Raises FileNotFoundError if the file does not exist.
    Raises ValueError if the file contains no sequence data or multiple records.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    header = ""
    sequence_lines: list[str] = []
    record_count = 0

    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                record_count += 1
                if record_count > 1:
                    raise ValueError(
                        f"Multiple FASTA records found in {path}. "
                        "Each input file must contain exactly one sequence."
                    )
                header = line[1:]
            else:
                sequence_lines.append(line)

    if not header:
        raise ValueError(f"No FASTA header found in {path}.")
    if not sequence_lines:
        raise ValueError(f"No sequence data found in {path}.")

    return header, "".join(sequence_lines)


def _validate_bases(sequence: str, label: str) -> None:
    """Raise ValueError if sequence contains characters outside IUPAC alphabet."""
    invalid = set(sequence) - VALID_BASES
    if invalid:
        raise ValueError(
            f"Sequence '{label}' contains invalid nucleotide characters: {invalid}. "
            "Expected standard IUPAC codes (A, T, G, C, U, N, and ambiguity codes)."
        )


def _validate_lengths(sequences: list[Sequence]) -> None:
    """
    Raise ValueError if sequences differ in length.
    Only called when config.input.aligned is True.
    """
    lengths = {s.label: len(s) for s in sequences}
    unique_lengths = set(lengths.values())

    if len(unique_lengths) > 1:
        length_report = ", ".join(
            f"{label}={length} bp" for label, length in lengths.items()
        )
        raise ValueError(
            f"Sequences are not the same length ({length_report}). "
            "Pre-aligned sequences are required when input.aligned is set to true in config. "
            "To use unaligned sequences, set input.aligned: false (alignment support is a future feature)."
        )

    logger.debug(
        f"Length validation passed: all sequences are {next(iter(unique_lengths))} bp."
    )
