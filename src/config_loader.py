"""
config_loader.py
Loads, validates, and provides typed access to the pipeline YAML configuration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load and validate a YAML config file, returning a PipelineConfig object."""
    config_path = Path(config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config file is empty or malformed: {config_path}")

    config = PipelineConfig(raw, config_path.parent)
    config.validate()

    logger.info(f"Config loaded: {config_path}")
    return config


# ---------------------------------------------------------------------------
# Config object
# ---------------------------------------------------------------------------


class PipelineConfig:
    """
    Provides structured, validated access to all pipeline parameters.
    Paths are resolved relative to the config file's directory.
    """

    def __init__(self, raw: dict[str, Any], base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    # -- Top-level sections --------------------------------------------------

    @property
    def project(self) -> ProjectConfig:
        return ProjectConfig(self._get("project"), self._base_dir)

    @property
    def input(self) -> InputConfig:
        return InputConfig(self._get("input"), self._base_dir)

    @property
    def snp_detection(self) -> SNPDetectionConfig:
        return SNPDetectionConfig(self._get("snp_detection"))

    @property
    def variant_generation(self) -> VariantGenerationConfig:
        return VariantGenerationConfig(self._get("variant_generation"), self._base_dir)

    @property
    def rna_folding(self) -> RNAFoldingConfig:
        return RNAFoldingConfig(self._get("rna_folding"), self._base_dir)

    @property
    def interaction_analysis(self) -> InteractionAnalysisConfig:
        return InteractionAnalysisConfig(
            self._get("interaction_analysis"), self._base_dir
        )

    @property
    def accessibility(self) -> AccessibilityConfig:
        return AccessibilityConfig(self._get("accessibility"), self._base_dir)

    @property
    def comparison(self) -> ComparisonConfig:
        return ComparisonConfig(self._get("comparison"), self._base_dir)

    @property
    def visualization(self) -> VisualizationConfig:
        return VisualizationConfig(self._get("visualization"), self._base_dir)

    # -- Validation ----------------------------------------------------------

    def validate(self) -> None:
        """Run all validation checks. Raises ValueError on failure."""
        self._validate_input()
        self._validate_snp_limits()
        self._validate_mirna_sequences()
        self._validate_target_regions()
        self._validate_reference_label()
        logger.debug("Config validation passed.")

    def _validate_input(self) -> None:
        seqs = self.input.sequences
        if not seqs:
            raise ValueError("input.sequences must contain at least one entry.")

        ref_count = sum(1 for s in seqs if s.get("is_reference", False))
        if ref_count != 1:
            raise ValueError(
                f"Exactly one sequence must have is_reference: true (found {ref_count})."
            )

        for seq in seqs:
            path = self._base_dir / seq["path"]
            if not path.exists():
                raise FileNotFoundError(f"Input sequence file not found: {path}")

    def _validate_snp_limits(self) -> None:
        max_snps = self.snp_detection.max_snps
        if max_snps is not None and max_snps > 20:
            logger.warning(
                f"max_snps={max_snps} will generate up to 2^{max_snps} = "
                f"{2**max_snps:,} variants. Consider enabling sample_mode."
            )

    def _validate_mirna_sequences(self) -> None:
        valid_bases = set("AUGCaugc")
        for mirna in self.interaction_analysis.mirnas:
            seq = mirna["sequence"]
            invalid = set(seq) - valid_bases
            if invalid:
                raise ValueError(
                    f"miRNA '{mirna['name']}' contains invalid characters: {invalid}"
                )

    def _validate_target_regions(self) -> None:
        for mirna in self.interaction_analysis.mirnas:
            region = mirna.get("target_region", {})
            start = region.get("start")
            end = region.get("end")
            if start is not None and end is not None:
                if start < 1:
                    raise ValueError(
                        f"target_region.start must be >= 1 (got {start}) "
                        f"for miRNA '{mirna['name']}'."
                    )
                if end < start:
                    raise ValueError(
                        f"target_region.end ({end}) must be >= start ({start}) "
                        f"for miRNA '{mirna['name']}'."
                    )

    def _validate_reference_label(self) -> None:
        ref_label = self.comparison.reference_label
        labels = [s["label"] for s in self.input.sequences]
        if ref_label not in labels:
            raise ValueError(
                f"comparison.reference_label '{ref_label}' does not match any "
                f"input sequence label. Available labels: {labels}"
            )

    # -- Helpers -------------------------------------------------------------

    def _get(self, key: str) -> dict[str, Any]:
        if key not in self._raw:
            raise KeyError(f"Missing required config section: '{key}'")
        return self._raw[key]

    def __repr__(self) -> str:
        return f"PipelineConfig(project='{self.project.name}')"


# ---------------------------------------------------------------------------
# Section config classes
# ---------------------------------------------------------------------------


class ProjectConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def name(self) -> str:
        return self._raw["name"]

    @property
    def description(self) -> str:
        return self._raw.get("description", "")

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()

    @property
    def log_level(self) -> str:
        return self._raw.get("log_level", "INFO").upper()


class SequenceEntry:
    """Represents a single input sequence entry."""

    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def path(self) -> Path:
        return (self._base_dir / self._raw["path"]).resolve()

    @property
    def label(self) -> str:
        return self._raw["label"]

    @property
    def is_reference(self) -> bool:
        return self._raw.get("is_reference", False)

    def __repr__(self) -> str:
        return f"SequenceEntry(label='{self.label}', reference={self.is_reference})"


class InputConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def aligned(self) -> bool:
        return self._raw.get("aligned", True)

    @property
    def sequences(self) -> list[dict]:
        return self._raw.get("sequences", [])

    @property
    def sequence_entries(self) -> list[SequenceEntry]:
        return [SequenceEntry(s, self._base_dir) for s in self.sequences]

    @property
    def reference(self) -> SequenceEntry:
        for entry in self.sequence_entries:
            if entry.is_reference:
                return entry
        raise RuntimeError(
            "No reference sequence found."
        )  # Already caught by validation


class SNPDetectionConfig:
    def __init__(self, raw: dict) -> None:
        self._raw = raw

    @property
    def max_snps(self) -> int | None:
        return self._raw.get("max_snps", 15)

    @property
    def min_allele_freq(self) -> float | None:
        return self._raw.get("min_allele_freq", None)


class VariantGenerationConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def max_combinations(self) -> int | None:
        return self._raw.get("max_combinations", 1024)

    @property
    def sample_mode(self) -> bool:
        return self._raw.get("sample_mode", False)

    @property
    def sample_seed(self) -> int:
        return self._raw.get("sample_seed", 42)

    @property
    def region_label(self) -> str:
        return self._raw.get("region_label", "region")

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()


class FoldingRegion:
    """Optional subregion for folding (1-based, inclusive)."""

    def __init__(self, raw: dict | None) -> None:
        self._raw = raw or {}

    @property
    def start(self) -> int | None:
        return self._raw.get("start")

    @property
    def end(self) -> int | None:
        return self._raw.get("end")

    @property
    def is_defined(self) -> bool:
        return self.start is not None and self.end is not None


class RNAFoldingConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def tool(self) -> str:
        return self._raw.get("tool", "RNAfold")

    @property
    def temperature(self) -> float:
        return float(self._raw.get("temperature", 37.0))

    @property
    def compute_partfunc(self) -> bool:
        return self._raw.get("compute_partfunc", True)

    @property
    def compute_mea(self) -> bool:
        return self._raw.get("compute_mea", True)

    @property
    def region(self) -> FoldingRegion:
        return FoldingRegion(self._raw.get("region"))

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()


class MiRNAEntry:
    """A single miRNA with its binding target region."""

    def __init__(self, raw: dict) -> None:
        self._raw = raw

    @property
    def name(self) -> str:
        return self._raw["name"]

    @property
    def sequence(self) -> str:
        return self._raw["sequence"]

    @property
    def target_start(self) -> int | None:
        return self._raw.get("target_region", {}).get("start")

    @property
    def target_end(self) -> int | None:
        return self._raw.get("target_region", {}).get("end")

    def __repr__(self) -> str:
        return f"MiRNAEntry(name='{self.name}', target={self.target_start}-{self.target_end})"


class InteractionAnalysisConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def tool(self) -> str:
        return self._raw.get("tool", "IntaRNA")

    @property
    def temperature(self) -> float:
        return float(self._raw.get("temperature", 37.0))

    @property
    def mirnas(self) -> list[dict]:
        return self._raw.get("mirnas", [])

    @property
    def mirna_entries(self) -> list[MiRNAEntry]:
        return [MiRNAEntry(m) for m in self.mirnas]

    @property
    def intarna_params(self) -> dict[str, Any]:
        return self._raw.get("intarna_params", {})

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()


class AccessibilityConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def enabled(self) -> bool:
        return self._raw.get("enabled", True)

    @property
    def tool(self) -> str:
        return self._raw.get("tool", "RNAplfold")

    @property
    def window(self) -> int:
        return int(self._raw.get("window", 200))

    @property
    def max_bp_span(self) -> int:
        return int(self._raw.get("max_bp_span", 150))

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()


class ComparisonConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def reference_label(self) -> str:
        return self._raw["reference_label"]

    @property
    def metrics(self) -> list[str]:
        return self._raw.get("metrics", ["MFE"])

    @property
    def output_file(self) -> Path:
        return (self._base_dir / self._raw["output_file"]).resolve()


class VisualizationConfig:
    def __init__(self, raw: dict, base_dir: Path) -> None:
        self._raw = raw
        self._base_dir = base_dir

    @property
    def output_dir(self) -> Path:
        return (self._base_dir / self._raw["output_dir"]).resolve()

    @property
    def format(self) -> str:
        return self._raw.get("format", "png")

    @property
    def dpi(self) -> int:
        return int(self._raw.get("dpi", 150))

    @property
    def plots(self) -> dict[str, bool]:
        return self._raw.get("plots", {})
