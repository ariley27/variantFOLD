"""
tests/test_pipeline_modules.py
Tests for rna_folding.py, comparison.py, and visualization.py.
IntaRNA/RNAplfold subprocess calls are mocked — no external tools required.
Run with: pytest tests/test_pipeline_modules.py -v
"""

from __future__ import annotations

import pytest
import yaml
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd

from src.rna_folding import (
    FoldingResult, _parse_rnafold_output, _extract_region, _build_rnafold_command
)
from src.comparison import (
    build_comparison_table, save_comparison_csv,
    _add_delta_columns, _folding_to_df,
)
from src.visualization import generate_all_plots
from src.interaction_analysis import (
    InteractionResult, AccessibilityResult,
    _parse_intarna_csv, _parse_lunp,
)


# ---------------------------------------------------------------------------
# Shared config fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def config(tmp_path):
    (tmp_path / "ref.fa").write_text(">ref\nATGCATGC\n")
    (tmp_path / "alt.fa").write_text(">alt\nATCCATGG\n")
    raw = {
        "project": {"name": "test", "output_dir": "out", "log_level": "INFO"},
        "input": {"aligned": True, "sequences": [
            {"path": "ref.fa", "label": "REF", "is_reference": True},
            {"path": "alt.fa", "label": "ALT", "is_reference": False},
        ]},
        "snp_detection": {"max_snps": 15, "min_allele_freq": None},
        "variant_generation": {
            "max_combinations": 1024, "sample_mode": False,
            "sample_seed": 42, "output_dir": "out/variants",
            "region_label": "TestRegion",
        },
        "rna_folding": {
            "tool": "RNAfold", "temperature": 37.0,
            "compute_partfunc": True, "compute_mea": True,
            "region": {"start": None, "end": None},
            "output_dir": str(tmp_path / "rnafold"),
        },
        "interaction_analysis": {
            "tool": "IntaRNA", "temperature": 37.0,
            "output_dir": str(tmp_path / "intarna"),
            "mirnas": [{"name": "test-miR", "sequence": "AUGC",
                        "target_region": {"start": 2, "end": 4}}],
            "intarna_params": {
                "seed_bp": 7, "seed_max_up": 0,
                "tAccW": 150, "tAccL": 100,
                "out_mode": "C",
                "out_csv_cols": "id1,id2,E,hybridDB,start1,end1,start2,end2",
            },
        },
        "accessibility": {
            "enabled": True, "tool": "RNAplfold",
            "window": 200, "max_bp_span": 150,
            "output_dir": str(tmp_path / "accessibility"),
        },
        "comparison": {
            "reference_label": "REF",
            "metrics": ["MFE", "MEA", "ensemble_free_energy", "binding_energy"],
            "output_file": str(tmp_path / "results.csv"),
        },
        "visualization": {
            "output_dir": str(tmp_path / "plots"),
            "format": "png", "dpi": 72,
            "plots": {
                "mfe_barplot": True,
                "mea_barplot": True,
                "mfe_vs_mea_scatter": True,
                "binding_energy_barplot": True,
                "accessibility_heatmap": True,
            },
        },
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(raw))
    from src.config_loader import load_config
    return load_config(p)


# ---------------------------------------------------------------------------
# Sample RNAfold output (realistic)
# ---------------------------------------------------------------------------

SAMPLE_RNAFOLD_OUTPUT = """\
ATGCATGC
.(.(.)). (-2.50)
.(.(.)). [-3.10]
.(.(.)). { -2.80 d=1.20}
.(.(.)). MEA=5.60; (  -2.40)
 frequency of mfe structure in ensemble 0.4512; ensemble diversity 1.23
"""


# ---------------------------------------------------------------------------
# FoldingResult / _parse_rnafold_output
# ---------------------------------------------------------------------------

class TestParseRNAfoldOutput:
    def test_parses_mfe(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.mfe == pytest.approx(-2.50)

    def test_parses_mfe_structure(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.mfe_structure == ".(.(.))."

    def test_parses_ensemble_free_energy(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.ensemble_free_energy == pytest.approx(-3.10)

    def test_parses_centroid_free_energy(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.centroid_free_energy == pytest.approx(-2.80)

    def test_parses_mea_score(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.mea == pytest.approx(5.60)

    def test_parses_mfe_frequency(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.mfe_frequency == pytest.approx(0.4512)

    def test_parses_ensemble_diversity(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        assert result.ensemble_diversity == pytest.approx(1.23)

    def test_variant_label_stored(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "01")
        assert result.variant_label == "01"

    def test_missing_fields_are_none(self):
        result = _parse_rnafold_output("ATGC\n....\n", "00")
        assert result.ensemble_free_energy is None
        assert result.mea is None

    def test_to_dict_keys(self):
        result = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "00")
        d = result.to_dict()
        assert "variant_label" in d
        assert "MFE" in d
        assert "MEA" in d


# ---------------------------------------------------------------------------
# _extract_region
# ---------------------------------------------------------------------------

class TestExtractRegion:
    def test_full_sequence_when_no_region(self, config):
        seq = "ATGCATGC"
        assert _extract_region(seq, config) == seq

    def test_extracts_correct_subregion(self, config):
        config._raw["rna_folding"]["region"] = {"start": 2, "end": 5}
        seq = "ATGCATGC"
        # 1-based [2,5] → 0-based [1:5] = "TGCA"
        assert _extract_region(seq, config) == "TGCA"

    def test_raises_on_empty_region(self, config):
        config._raw["rna_folding"]["region"] = {"start": 100, "end": 200}
        with pytest.raises(ValueError, match="empty subsequence"):
            _extract_region("ATGC", config)


# ---------------------------------------------------------------------------
# _build_rnafold_command
# ---------------------------------------------------------------------------

class TestBuildRNAfoldCommand:
    def test_includes_temperature(self, config):
        cmd = _build_rnafold_command(config)
        assert any("--temp" in c for c in cmd)

    def test_includes_partfunc(self, config):
        cmd = _build_rnafold_command(config)
        assert "--partfunc" in cmd

    def test_includes_mea(self, config):
        cmd = _build_rnafold_command(config)
        assert "--MEA" in cmd

    def test_no_ps_flag_present(self, config):
        cmd = _build_rnafold_command(config)
        assert "--noPS" in cmd

    def test_partfunc_absent_when_disabled(self, config):
        config._raw["rna_folding"]["compute_partfunc"] = False
        cmd = _build_rnafold_command(config)
        assert "--partfunc" not in cmd


# ---------------------------------------------------------------------------
# _parse_intarna_csv
# ---------------------------------------------------------------------------

class TestParseIntarnaCsv:
    def test_parses_best_hit(self, tmp_path):
        csv = tmp_path / "result.csv"
        csv.write_text("id1;id2;E;hybridDB;start1;end1;start2;end2\n"
                       "target;query;-8.5;(((...)));10;20;1;8\n")
        result = _parse_intarna_csv(csv, "00", "test-miR")
        assert result.binding_energy == pytest.approx(-8.5)
        assert result.target_start == 10
        assert result.target_end == 20

    def test_returns_none_fields_when_no_file(self, tmp_path):
        result = _parse_intarna_csv(tmp_path / "none.csv", "00", "test-miR")
        assert result.binding_energy is None

    def test_returns_none_fields_when_empty(self, tmp_path):
        csv = tmp_path / "empty.csv"
        csv.write_text("id1;id2;E;hybridDB;start1;end1;start2;end2\n")
        result = _parse_intarna_csv(csv, "00", "test-miR")
        assert result.binding_energy is None

    def test_variant_label_stored(self, tmp_path):
        csv = tmp_path / "result.csv"
        csv.write_text("id1;id2;E;hybridDB;start1;end1;start2;end2\n"
                       "t;q;-5.0;...;1;5;1;4\n")
        result = _parse_intarna_csv(csv, "11", "test-miR")
        assert result.variant_label == "11"


# ---------------------------------------------------------------------------
# _parse_lunp
# ---------------------------------------------------------------------------

class TestParseLunp:
    def _write_lunp(self, path: Path, rows: list[tuple]) -> Path:
        lines = ["# RNAplfold output\n", "#i\tl=1\n"]
        for pos, prob in rows:
            lines.append(f"{pos}\t{prob}\n")
        path.write_text("".join(lines))
        return path

    def test_mean_in_target_region(self, tmp_path):
        lunp = self._write_lunp(
            tmp_path / "var_lunp",
            [(1, 0.1), (2, 0.5), (3, 0.9), (4, 0.3), (5, 0.2)],
        )
        result = _parse_lunp(lunp, "00", "test-miR", 2, 4)
        expected = (0.5 + 0.9 + 0.3) / 3
        assert result.mean_accessibility == pytest.approx(expected)

    def test_missing_file_returns_none(self, tmp_path):
        result = _parse_lunp(tmp_path / "none_lunp", "00", "test-miR", 1, 5)
        assert result.mean_accessibility is None

    def test_position_scores_populated(self, tmp_path):
        lunp = self._write_lunp(
            tmp_path / "var_lunp",
            [(1, 0.1), (2, 0.5)],
        )
        result = _parse_lunp(lunp, "00", "test-miR", 1, 2)
        assert 1 in result.position_scores
        assert 2 in result.position_scores


# ---------------------------------------------------------------------------
# comparison.py
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_folding_results():
    return [
        FoldingResult("REF", mfe=-10.0, mea=6.0, ensemble_free_energy=-11.0),
        FoldingResult("01",  mfe=-9.0,  mea=5.5, ensemble_free_energy=-10.5),
        FoldingResult("10",  mfe=-11.0, mea=6.5, ensemble_free_energy=-12.0),
        FoldingResult("11",  mfe=-8.0,  mea=5.0, ensemble_free_energy=-9.0),
    ]

@pytest.fixture
def sample_interaction_results():
    return [
        InteractionResult("REF", "test-miR", binding_energy=-5.0, target_start=2, target_end=4),
        InteractionResult("01",  "test-miR", binding_energy=-4.5, target_start=2, target_end=4),
        InteractionResult("10",  "test-miR", binding_energy=-5.5, target_start=2, target_end=4),
        InteractionResult("11",  "test-miR", binding_energy=-3.5, target_start=2, target_end=4),
    ]

@pytest.fixture
def sample_accessibility_results():
    return [
        AccessibilityResult("REF", "test-miR", mean_accessibility=0.6),
        AccessibilityResult("01",  "test-miR", mean_accessibility=0.5),
        AccessibilityResult("10",  "test-miR", mean_accessibility=0.7),
        AccessibilityResult("11",  "test-miR", mean_accessibility=0.4),
    ]


class TestBuildComparisonTable:
    def test_returns_dataframe(self, config, sample_folding_results,
                               sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        assert isinstance(df, pd.DataFrame)

    def test_has_variant_label_column(self, config, sample_folding_results,
                                      sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        assert "variant_label" in df.columns

    def test_delta_mfe_computed(self, config, sample_folding_results,
                                sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        assert "delta_MFE" in df.columns

    def test_reference_delta_mfe_is_zero(self, config, sample_folding_results,
                                          sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        ref_row = df[df["variant_label"] == "REF"]
        assert ref_row["delta_MFE"].values[0] == pytest.approx(0.0)

    def test_sorted_by_mfe(self, config, sample_folding_results,
                           sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        mfe_values = df["MFE"].dropna().tolist()
        assert mfe_values == sorted(mfe_values)

    def test_no_crash_empty_interaction(self, config, sample_folding_results):
        df = build_comparison_table(sample_folding_results, [], [], config)
        assert isinstance(df, pd.DataFrame)


class TestSaveComparisonCsv:
    def test_creates_csv_file(self, config, sample_folding_results,
                              sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        path = save_comparison_csv(df, config)
        assert path.exists()
        assert path.suffix == ".csv"

    def test_csv_has_correct_rows(self, config, sample_folding_results,
                                  sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        save_comparison_csv(df, config)
        loaded = pd.read_csv(config.comparison.output_file)
        assert len(loaded) == len(df)


# ---------------------------------------------------------------------------
# visualization.py
# ---------------------------------------------------------------------------

class TestGenerateAllPlots:
    def test_creates_plot_files(self, config, sample_folding_results,
                                sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_all_plots(df, config)
        assert len(saved) > 0
        for p in saved:
            assert p.exists()

    def test_correct_format(self, config, sample_folding_results,
                             sample_interaction_results, sample_accessibility_results):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_all_plots(df, config)
        for p in saved:
            assert p.suffix == ".png"

    def test_no_crash_on_missing_optional_columns(self, config):
        # Minimal df — accessibility heatmap should warn, not crash
        df = pd.DataFrame({
            "variant_label": ["REF", "01"],
            "MFE": [-10.0, -9.0],
            "delta_MFE": [0.0, 1.0],
            "MEA": [6.0, 5.5],
            "delta_MEA": [0.0, -0.5],
        })
        saved = generate_all_plots(df, config)
        # mfe_barplot and mea_barplot should succeed; others may be skipped
        assert isinstance(saved, list)