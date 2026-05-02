"""
utils.py
Shared dataclasses and types used across pipeline modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Sequence:
    """
    Represents a single input sequence with its metadata.
    Label is user-defined in config and used as the stable identity
    throughout the pipeline.
    """

    label: str
    fasta_header: str  # Raw header from FASTA file (for traceability only)
    sequence: str
    is_reference: bool
    source_path: str  # Original file path (for logging/reproducibility)

    def __len__(self) -> int:
        return len(self.sequence)

    def __repr__(self) -> str:
        return (
            f"Sequence(label='{self.label}', "
            f"length={len(self)}, "
            f"reference={self.is_reference})"
        )


@dataclass
class SNP:
    """
    Represents a single SNP position across all input sequences.

    position: 1-based coordinate in the aligned sequence.
    alleles:  mapping of {label -> base} for every sequence at this position.
              e.g. {"C57BL6J": "G", "129S1_SvImJ": "A"}
    """

    position: int
    alleles: dict[str, str] = field(default_factory=dict)

    @property
    def reference_allele(self) -> str | None:
        """Returns the allele belonging to whichever label is marked reference."""
        # Reference identity is resolved externally; this is a convenience
        # placeholder for downstream modules that pass ref_label explicitly.
        return None

    def allele_for(self, label: str) -> str:
        if label not in self.alleles:
            raise KeyError(
                f"Label '{label}' not found in SNP at position {self.position}."
            )
        return self.alleles[label]

    def __repr__(self) -> str:
        allele_str = ", ".join(f"{k}={v}" for k, v in self.alleles.items())
        return f"SNP(position={self.position}, alleles={{{allele_str}}})"


@dataclass
class Variant:
    """
    Represents a single generated sequence variant.

    binary_label: zero-padded binary string encoding which allele is used at
                  each SNP position. '0' = reference allele, '1' = alternate.
                  Always padded to the total number of SNPs.
                  e.g. "0110" for 4 SNPs where positions 2 and 3 use alt allele.

    sequence:     Full nucleotide sequence string for this variant.

    allele_map:   Maps each SNP position (1-based) to the label of the sequence
                  whose allele was used at that position.
                  e.g. {209: "C57BL6J", 378: "129S1_SvImJ", 698: "C57BL6J"}

    fasta_header: Complete FASTA header string (without '>') for file output.
                  e.g. "0010_Tgfbr2_3UTR | SNP1_C57BL6J_SNP2_129S1_SvImJ_SNP3_C57BL6J"
    """

    binary_label: str
    sequence: str
    allele_map: dict[int, str]
    fasta_header: str

    def __repr__(self) -> str:
        return (
            f"Variant(binary_label='{self.binary_label}', length={len(self.sequence)})"
        )
