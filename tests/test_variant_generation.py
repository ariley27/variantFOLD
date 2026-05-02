"""
tests/test_variant_generation.py
Unit tests for variant_generation.py
Run with: pytest tests/test_variant_generation.py -v
"""

from __future__ import annotations

import pytest
import yaml
from pathlib import Path

from src.utils import Sequence, SNP, Variant
from src.variant_generation import (
    generate_variants,
    write_variants_to_fasta,
    _apply_combination_limit,
    _build_variant,
    _get_alt_label,
    _build_fasta_header,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def config(tmp_path):
    (tmp_path / "ref.fa").write_text(">ref\nATGCATGC\n")
    (tmp_path / "alt.fa").write_text(">alt\nATCCATGG\n")
    raw = {
        "project": {"name": "test", "output_dir": "out", "log_level": "INFO"},
        "input": {
            "aligned": True,
            "sequences": [
                {"path": "ref.fa", "label": "REF", "is_reference": True},
                {"path": "alt.fa", "label": "ALT", "is_reference": False},
            ],
        },
        "snp_detection": {"max_snps": 15, "min_allele_freq": None},
        "variant_generation": {
            "max_combinations": 1024,
            "sample_mode": False,
            "sample_seed": 42,
            "output_dir": "out/variants",
            "region_label": "TestRegion",
        },
        "rna_folding": {
            "tool": "RNAfold",
            "temperature": 37.0,
            "compute_partfunc": True,
            "compute_mea": True,
            "region": {"start": None, "end": None},
            "output_dir": "out/rf",
        },
        "interaction_analysis": {
            "tool": "IntaRNA",
            "temperature": 37.0,
            "output_dir": "out/ia",
            "mirnas": [
                {
                    "name": "m",
                    "sequence": "AUGC",
                    "target_region": {"start": 1, "end": 4},
                }
            ],
            "intarna_params": {},
        },
        "accessibility": {
            "enabled": True,
            "tool": "RNAplfold",
            "window": 200,
            "max_bp_span": 150,
            "output_dir": "out/acc",
        },
        "comparison": {
            "reference_label": "REF",
            "metrics": ["MFE"],
            "output_file": "out/results.csv",
        },
        "visualization": {
            "output_dir": "out/plots",
            "format": "png",
            "dpi": 150,
            "plots": {},
        },
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(raw))
    from src.config_loader import load_config

    return load_config(p)


@pytest.fixture
def reference():
    # ATGCATGC — positions 3 and 8 are SNP sites (1-based)
    return Sequence(
        label="REF",
        fasta_header="ref hdr",
        sequence="ATGCATGC",
        is_reference=True,
        source_path="ref.fa",
    )


@pytest.fixture
def two_snps():
    # SNP at position 3: REF=G, ALT=C
    # SNP at position 8: REF=C, ALT=G
    return [
        SNP(position=3, alleles={"REF": "G", "ALT": "C"}),
        SNP(position=8, alleles={"REF": "C", "ALT": "G"}),
    ]


# ---------------------------------------------------------------------------
# _get_alt_label
# ---------------------------------------------------------------------------


class TestGetAltLabel:
    def test_returns_alt(self, two_snps):
        assert _get_alt_label(two_snps[0], "REF") == "ALT"

    def test_raises_when_no_alt(self):
        snp = SNP(position=1, alleles={"REF": "A"})
        with pytest.raises(ValueError, match="no alternate allele"):
            _get_alt_label(snp, "REF")


# ---------------------------------------------------------------------------
# _build_fasta_header
# ---------------------------------------------------------------------------


class TestBuildFastaHeader:
    def test_format_all_ref(self, two_snps, config):
        allele_map = {3: "REF", 8: "REF"}
        header = _build_fasta_header("00", two_snps, allele_map, config)
        assert header == "00_TestRegion | SNP1_REF_SNP2_REF"

    def test_format_mixed(self, two_snps, config):
        allele_map = {3: "REF", 8: "ALT"}
        header = _build_fasta_header("01", two_snps, allele_map, config)
        assert header == "01_TestRegion | SNP1_REF_SNP2_ALT"

    def test_format_all_alt(self, two_snps, config):
        allele_map = {3: "ALT", 8: "ALT"}
        header = _build_fasta_header("11", two_snps, allele_map, config)
        assert header == "11_TestRegion | SNP1_ALT_SNP2_ALT"

    def test_binary_label_in_header(self, two_snps, config):
        allele_map = {3: "REF", 8: "ALT"}
        header = _build_fasta_header("01", two_snps, allele_map, config)
        assert header.startswith("01_")


# ---------------------------------------------------------------------------
# _build_variant
# ---------------------------------------------------------------------------


class TestBuildVariant:
    def test_all_ref_sequence_unchanged(self, reference, two_snps, config):
        v = _build_variant("00", reference, two_snps, config)
        assert v.sequence == reference.sequence

    def test_all_alt_sequence_mutated(self, reference, two_snps, config):
        v = _build_variant("11", reference, two_snps, config)
        seq = list(reference.sequence)
        seq[2] = "C"  # position 3 → index 2
        seq[7] = "G"  # position 8 → index 7
        assert v.sequence == "".join(seq)

    def test_single_snp_applied(self, reference, two_snps, config):
        v = _build_variant("10", reference, two_snps, config)
        assert v.sequence[2] == "C"  # SNP1 alt applied
        assert v.sequence[7] == "C"  # SNP2 unchanged (ref)

    def test_allele_map_all_ref(self, reference, two_snps, config):
        v = _build_variant("00", reference, two_snps, config)
        assert v.allele_map == {3: "REF", 8: "REF"}

    def test_allele_map_all_alt(self, reference, two_snps, config):
        v = _build_variant("11", reference, two_snps, config)
        assert v.allele_map == {3: "ALT", 8: "ALT"}

    def test_binary_label_stored(self, reference, two_snps, config):
        v = _build_variant("01", reference, two_snps, config)
        assert v.binary_label == "01"

    def test_fasta_header_present(self, reference, two_snps, config):
        v = _build_variant("00", reference, two_snps, config)
        assert "SNP1_REF" in v.fasta_header
        assert "SNP2_REF" in v.fasta_header


# ---------------------------------------------------------------------------
# _apply_combination_limit
# ---------------------------------------------------------------------------


class TestApplyCombinationLimit:
    def _make_labels(self, n):
        return [format(i, f"0{n}b") for i in range(2**n)]

    def test_under_limit_returns_all(self, config):
        labels = self._make_labels(2)  # 4 combinations
        result = _apply_combination_limit(labels, config, 2, 4)
        assert result == labels

    def test_no_limit_returns_all(self, config):
        config._raw["variant_generation"]["max_combinations"] = None
        labels = self._make_labels(4)
        result = _apply_combination_limit(labels, config, 4, 16)
        assert len(result) == 16

    def test_over_limit_no_sample_raises(self, config):
        config._raw["variant_generation"]["max_combinations"] = 2
        config._raw["variant_generation"]["sample_mode"] = False
        labels = self._make_labels(3)  # 8 > 2
        with pytest.raises(ValueError, match="exceeds max_combinations"):
            _apply_combination_limit(labels, config, 3, 8)

    def test_sample_mode_respects_max(self, config):
        config._raw["variant_generation"]["max_combinations"] = 3
        config._raw["variant_generation"]["sample_mode"] = True
        labels = self._make_labels(4)  # 16 total
        result = _apply_combination_limit(labels, config, 4, 16)
        assert len(result) == 3

    def test_sample_mode_always_includes_pure_ref_and_alt(self, config):
        config._raw["variant_generation"]["max_combinations"] = 3
        config._raw["variant_generation"]["sample_mode"] = True
        labels = self._make_labels(4)
        result = _apply_combination_limit(labels, config, 4, 16)
        assert "0000" in result
        assert "1111" in result

    def test_sample_mode_reproducible(self, config):
        config._raw["variant_generation"]["max_combinations"] = 5
        config._raw["variant_generation"]["sample_mode"] = True
        config._raw["variant_generation"]["sample_seed"] = 99
        labels = self._make_labels(4)
        r1 = _apply_combination_limit(labels, config, 4, 16)
        r2 = _apply_combination_limit(labels, config, 4, 16)
        assert r1 == r2


# ---------------------------------------------------------------------------
# generate_variants (integration)
# ---------------------------------------------------------------------------


class TestGenerateVariants:
    def test_correct_count_for_two_snps(self, reference, two_snps, config):
        variants = generate_variants(reference, two_snps, config)
        assert len(variants) == 4  # 2^2

    def test_all_variants_are_variant_objects(self, reference, two_snps, config):
        variants = generate_variants(reference, two_snps, config)
        assert all(isinstance(v, Variant) for v in variants)

    def test_binary_labels_zero_padded(self, reference, two_snps, config):
        variants = generate_variants(reference, two_snps, config)
        labels = {v.binary_label for v in variants}
        assert labels == {"00", "01", "10", "11"}

    def test_pure_ref_sequence_matches_reference(self, reference, two_snps, config):
        variants = generate_variants(reference, two_snps, config)
        pure_ref = next(v for v in variants if v.binary_label == "00")
        assert pure_ref.sequence == reference.sequence

    def test_sequences_correct_length(self, reference, two_snps, config):
        variants = generate_variants(reference, two_snps, config)
        for v in variants:
            assert len(v.sequence) == len(reference.sequence)

    def test_single_snp_variants_differ_at_correct_position(
        self, reference, two_snps, config
    ):
        variants = generate_variants(reference, two_snps, config)
        v_10 = next(v for v in variants if v.binary_label == "10")
        # Only position 3 (index 2) should differ from reference
        assert v_10.sequence[2] != reference.sequence[2]
        assert v_10.sequence[7] == reference.sequence[7]


# ---------------------------------------------------------------------------
# write_variants_to_fasta
# ---------------------------------------------------------------------------


class TestWriteVariantsToFasta:
    def test_creates_output_dir(self, reference, two_snps, config, tmp_path):
        out = tmp_path / "fasta_out"
        variants = generate_variants(reference, two_snps, config)
        write_variants_to_fasta(variants, out)
        assert out.is_dir()

    def test_correct_number_of_files(self, reference, two_snps, config, tmp_path):
        out = tmp_path / "fasta_out"
        variants = generate_variants(reference, two_snps, config)
        write_variants_to_fasta(variants, out)
        files = list(out.glob("*.fasta"))
        assert len(files) == 4

    def test_file_naming_convention(self, reference, two_snps, config, tmp_path):
        out = tmp_path / "fasta_out"
        variants = generate_variants(reference, two_snps, config)
        write_variants_to_fasta(variants, out)
        names = {f.name for f in out.glob("*.fasta")}
        assert "00_variant.fasta" in names
        assert "11_variant.fasta" in names

    def test_fasta_header_in_file(self, reference, two_snps, config, tmp_path):
        out = tmp_path / "fasta_out"
        variants = generate_variants(reference, two_snps, config)
        write_variants_to_fasta(variants, out)
        content = (out / "00_variant.fasta").read_text()
        assert content.startswith(">")
        assert "SNP1_REF" in content

    def test_sequence_in_file(self, reference, two_snps, config, tmp_path):
        out = tmp_path / "fasta_out"
        variants = generate_variants(reference, two_snps, config)
        write_variants_to_fasta(variants, out)
        content = (out / "00_variant.fasta").read_text()
        lines = content.strip().splitlines()
        assert lines[1] == reference.sequence
