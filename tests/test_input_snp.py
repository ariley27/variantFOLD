"""
tests/test_input_snp.py
Unit tests for input_processing.py and snp_detection.py
Run with: pytest tests/test_input_snp.py -v
"""

from __future__ import annotations

import pytest
import yaml
from pathlib import Path
from unittest.mock import MagicMock

from src.utils import Sequence, SNP
from src.input_processing import (
    load_sequences,
    _read_fasta,
    _validate_bases,
    _validate_lengths,
)
from src.snp_detection import (
    detect_snps,
    _get_reference,
    _find_snp_positions,
    _build_snps,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_seq_config(tmp_path):
    """Config with two aligned sequences: one reference, one alternate."""
    (tmp_path / "ref.fa").write_text(">ref header\nATGCATGC\n")
    (tmp_path / "alt.fa").write_text(">alt header\nATCCATGG\n")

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
            "output_dir": "out/v",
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
def ref_seq():
    return Sequence(
        label="REF",
        fasta_header="ref header",
        sequence="ATGCATGC",
        is_reference=True,
        source_path="ref.fa",
    )


@pytest.fixture
def alt_seq():
    return Sequence(
        label="ALT",
        fasta_header="alt header",
        sequence="ATCCATGG",
        is_reference=False,
        source_path="alt.fa",
    )


# ---------------------------------------------------------------------------
# _read_fasta
# ---------------------------------------------------------------------------


class TestReadFasta:
    def test_reads_single_record(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_text(">my header\nATGCATGC\n")
        header, seq = _read_fasta(f)
        assert header == "my header"
        assert seq == "ATGCATGC"

    def test_joins_multiline_sequence(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_text(">hdr\nATGC\nATGC\n")
        _, seq = _read_fasta(f)
        assert seq == "ATGCATGC"

    def test_strips_carriage_returns(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_bytes(b">hdr\r\nATGC\r\nATGC\r\n")
        _, seq = _read_fasta(f)
        assert seq == "ATGCATGC"

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _read_fasta(tmp_path / "nonexistent.fa")

    def test_raises_on_no_sequence(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_text(">header only\n")
        with pytest.raises(ValueError, match="No sequence data"):
            _read_fasta(f)

    def test_raises_on_no_header(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_text("ATGCATGC\n")
        with pytest.raises(ValueError, match="No FASTA header"):
            _read_fasta(f)

    def test_raises_on_multiple_records(self, tmp_path):
        f = tmp_path / "seq.fa"
        f.write_text(">record1\nATGC\n>record2\nATGC\n")
        with pytest.raises(ValueError, match="Multiple FASTA records"):
            _read_fasta(f)


# ---------------------------------------------------------------------------
# _validate_bases
# ---------------------------------------------------------------------------


class TestValidateBases:
    def test_valid_standard_bases(self):
        _validate_bases("ATGCATGC", "REF")  # should not raise

    def test_valid_with_n(self):
        _validate_bases("ATGCNATGC", "REF")  # N is valid IUPAC

    def test_valid_lowercase(self):
        _validate_bases("atgcatgc", "REF")  # lowercase allowed

    def test_raises_on_invalid_character(self):
        with pytest.raises(ValueError, match="invalid nucleotide"):
            _validate_bases("ATGCXATGC", "REF")

    def test_raises_on_digit(self):
        with pytest.raises(ValueError, match="invalid nucleotide"):
            _validate_bases("ATGC1ATGC", "REF")


# ---------------------------------------------------------------------------
# _validate_lengths
# ---------------------------------------------------------------------------


class TestValidateLengths:
    def test_equal_lengths_pass(self, ref_seq, alt_seq):
        _validate_lengths([ref_seq, alt_seq])  # should not raise

    def test_unequal_lengths_raise(self, ref_seq):
        short = Sequence(
            label="SHORT",
            fasta_header="hdr",
            sequence="ATG",
            is_reference=False,
            source_path="s.fa",
        )
        with pytest.raises(ValueError, match="not the same length"):
            _validate_lengths([ref_seq, short])


# ---------------------------------------------------------------------------
# load_sequences
# ---------------------------------------------------------------------------


class TestLoadSequences:
    def test_returns_sequence_objects(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        assert all(isinstance(s, Sequence) for s in seqs)

    def test_reference_is_first(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        assert seqs[0].is_reference is True

    def test_correct_labels(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        labels = {s.label for s in seqs}
        assert labels == {"REF", "ALT"}

    def test_sequences_loaded_correctly(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        ref = next(s for s in seqs if s.is_reference)
        assert ref.sequence == "ATGCATGC"

    def test_fasta_header_stored(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        ref = next(s for s in seqs if s.is_reference)
        assert ref.fasta_header == "ref header"

    def test_source_path_stored(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        for s in seqs:
            assert s.source_path != ""


# ---------------------------------------------------------------------------
# _get_reference
# ---------------------------------------------------------------------------


class TestGetReference:
    def test_returns_reference(self, ref_seq, alt_seq):
        ref = _get_reference([ref_seq, alt_seq])
        assert ref.label == "REF"

    def test_raises_if_no_reference(self, alt_seq):
        with pytest.raises(ValueError, match="No reference sequence"):
            _get_reference([alt_seq])

    def test_raises_if_multiple_references(self, ref_seq):
        second_ref = Sequence(
            label="REF2",
            fasta_header="hdr",
            sequence="ATGCATGC",
            is_reference=True,
            source_path="r2.fa",
        )
        with pytest.raises(ValueError, match="Multiple reference"):
            _get_reference([ref_seq, second_ref])


# ---------------------------------------------------------------------------
# _find_snp_positions
# ---------------------------------------------------------------------------


class TestFindSnpPositions:
    def test_detects_correct_positions(self, ref_seq, alt_seq):
        # REF: ATGCATGC
        # ALT: ATCCATGG
        # Diffs at index 2 (G->C) and 7 (C->G)
        positions = _find_snp_positions(ref_seq, [alt_seq])
        assert positions == {2, 7}

    def test_identical_sequences_no_snps(self, ref_seq):
        same = Sequence(
            label="SAME",
            fasta_header="hdr",
            sequence="ATGCATGC",
            is_reference=False,
            source_path="s.fa",
        )
        positions = _find_snp_positions(ref_seq, [same])
        assert positions == set()

    def test_multiple_alts_union_of_positions(self, ref_seq):
        alt1 = Sequence(
            label="ALT1",
            fasta_header="hdr",
            sequence="TTGCATGC",
            is_reference=False,
            source_path="a1.fa",
        )
        alt2 = Sequence(
            label="ALT2",
            fasta_header="hdr",
            sequence="ATGCATGA",
            is_reference=False,
            source_path="a2.fa",
        )
        positions = _find_snp_positions(ref_seq, [alt1, alt2])
        assert positions == {0, 7}


# ---------------------------------------------------------------------------
# _build_snps
# ---------------------------------------------------------------------------


class TestBuildSnps:
    def test_positions_are_one_based(self, ref_seq, alt_seq):
        snps = _build_snps({2}, [ref_seq, alt_seq])
        assert snps[0].position == 3  # 0-based index 2 → 1-based position 3

    def test_alleles_contain_all_labels(self, ref_seq, alt_seq):
        snps = _build_snps({2}, [ref_seq, alt_seq])
        assert set(snps[0].alleles.keys()) == {"REF", "ALT"}

    def test_alleles_correct_bases(self, ref_seq, alt_seq):
        # Index 2: REF=G, ALT=C
        snps = _build_snps({2}, [ref_seq, alt_seq])
        assert snps[0].alleles["REF"] == "G"
        assert snps[0].alleles["ALT"] == "C"

    def test_snps_sorted_by_position(self, ref_seq, alt_seq):
        snps = _build_snps({7, 2}, [ref_seq, alt_seq])
        positions = [s.position for s in snps]
        assert positions == sorted(positions)


# ---------------------------------------------------------------------------
# detect_snps (integration)
# ---------------------------------------------------------------------------


class TestDetectSnps:
    def test_returns_correct_snp_count(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        snps = detect_snps(seqs, two_seq_config)
        assert len(snps) == 2  # REF=ATGCATGC, ALT=ATCCATGG → 2 SNPs

    def test_snp_positions_correct(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        snps = detect_snps(seqs, two_seq_config)
        positions = [s.position for s in snps]
        assert 3 in positions  # 0-based index 2 → position 3
        assert 8 in positions  # 0-based index 7 → position 8

    def test_raises_when_snp_limit_exceeded(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        two_seq_config._raw["snp_detection"]["max_snps"] = 1
        with pytest.raises(ValueError, match="exceeds the configured max_snps"):
            detect_snps(seqs, two_seq_config)

    def test_no_limit_when_max_snps_none(self, two_seq_config):
        seqs = load_sequences(two_seq_config)
        two_seq_config._raw["snp_detection"]["max_snps"] = None
        snps = detect_snps(seqs, two_seq_config)
        assert len(snps) == 2  # should not raise
