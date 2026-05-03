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
    FoldingResult, _parse_rnafold_output, _extract_region, _build_rnafold_command,
    save_folding_results, load_folding_results,
)
from src.comparison import (
    build_comparison_table, save_comparison_csv, load_comparison_csv,
    _add_delta_columns, _folding_to_df,
)
from src.visualization import generate_all_plots, generate_selected_plots
from src.interaction_analysis import (
    InteractionResult, AccessibilityResult,
    _parse_intarna_csv, _parse_lunp,
    save_interaction_results, load_interaction_results,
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
            {"path": str(tmp_path / "ref.fa"), "label": "REF", "is_reference": True},
            {"path": str(tmp_path / "alt.fa"), "label": "ALT", "is_reference": False},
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


# ---------------------------------------------------------------------------
# FoldingResult.from_dict + save/load checkpoint (rna_folding.py)
# ---------------------------------------------------------------------------
 
class TestFoldingResultFromDict:
    def test_roundtrip(self):
        original = _parse_rnafold_output(SAMPLE_RNAFOLD_OUTPUT, "01")
        restored = FoldingResult.from_dict(original.to_dict())
        assert restored.variant_label == original.variant_label
        assert restored.mfe == pytest.approx(original.mfe)
        assert restored.mea == pytest.approx(original.mea)
        assert restored.ensemble_free_energy == pytest.approx(original.ensemble_free_energy)
        assert restored.centroid_free_energy == pytest.approx(original.centroid_free_energy)
        assert restored.mfe_frequency == pytest.approx(original.mfe_frequency)
        assert restored.ensemble_diversity == pytest.approx(original.ensemble_diversity)
 
    def test_none_fields_survive_roundtrip(self):
        # Minimal output — most fields absent
        result = _parse_rnafold_output("ATGC\n....\n", "00")
        restored = FoldingResult.from_dict(result.to_dict())
        assert restored.mea is None
        assert restored.ensemble_free_energy is None
        assert restored.centroid_free_energy is None
 
    def test_variant_label_preserved(self):
        original = FoldingResult("00", mfe=-5.0)
        restored = FoldingResult.from_dict(original.to_dict())
        assert restored.variant_label == "00"
 
 
class TestSaveLoadFoldingResults:
    def test_save_creates_json(self, tmp_path, sample_folding_results):
        output_dir = tmp_path / "rnafold"
        output_dir.mkdir()
        path = save_folding_results(sample_folding_results, output_dir)
        assert path.exists()
        assert path.suffix == ".json"
        assert path.name == "folding_results.json"
 
    def test_load_restores_all_variants(self, tmp_path, config, sample_folding_results):
        output_dir = tmp_path / "rnafold"
        output_dir.mkdir()
        # Patch output_dir in config to point at our tmp directory
        config._raw["rna_folding"]["output_dir"] = str(output_dir)
        save_folding_results(sample_folding_results, output_dir)
        loaded = load_folding_results(config)
        assert len(loaded) == len(sample_folding_results)
 
    def test_load_preserves_mfe_values(self, tmp_path, config, sample_folding_results):
        output_dir = tmp_path / "rnafold"
        output_dir.mkdir()
        config._raw["rna_folding"]["output_dir"] = str(output_dir)
        save_folding_results(sample_folding_results, output_dir)
        loaded = load_folding_results(config)
        original_mfes = sorted(r.mfe for r in sample_folding_results)
        loaded_mfes = sorted(r.mfe for r in loaded)
        assert loaded_mfes == pytest.approx(original_mfes)
 
    def test_load_preserves_variant_labels(self, tmp_path, config, sample_folding_results):
        output_dir = tmp_path / "rnafold"
        output_dir.mkdir()
        config._raw["rna_folding"]["output_dir"] = str(output_dir)
        save_folding_results(sample_folding_results, output_dir)
        loaded = load_folding_results(config)
        original_labels = sorted(r.variant_label for r in sample_folding_results)
        loaded_labels = sorted(r.variant_label for r in loaded)
        assert loaded_labels == original_labels
 
    def test_load_raises_when_file_missing(self, tmp_path, config):
        config._raw["rna_folding"]["output_dir"] = str(tmp_path / "rnafold")
        with pytest.raises(FileNotFoundError, match="folding_results.json"):
            load_folding_results(config)
 
 
# ---------------------------------------------------------------------------
# InteractionResult.from_dict + AccessibilityResult.from_dict (interaction_analysis.py)
# ---------------------------------------------------------------------------
 
class TestInteractionResultFromDict:
    def test_roundtrip_full(self):
        original = InteractionResult(
            "01", "test-miR",
            binding_energy=-7.2, target_start=5, target_end=12,
            query_start=1, query_end=8, hybrid_structure="(((....)))",
        )
        restored = InteractionResult.from_dict(original.to_dict())
        assert restored.variant_label == original.variant_label
        assert restored.mirna_name == original.mirna_name
        assert restored.binding_energy == pytest.approx(original.binding_energy)
        assert restored.target_start == original.target_start
        assert restored.target_end == original.target_end
        assert restored.query_start == original.query_start
        assert restored.query_end == original.query_end
        assert restored.hybrid_structure == original.hybrid_structure
 
    def test_none_fields_survive_roundtrip(self):
        original = InteractionResult("00", "test-miR")
        restored = InteractionResult.from_dict(original.to_dict())
        assert restored.binding_energy is None
        assert restored.target_start is None
        assert restored.hybrid_structure is None
 
 
class TestAccessibilityResultFromDict:
    def test_roundtrip(self):
        original = AccessibilityResult("01", "test-miR", mean_accessibility=0.72)
        restored = AccessibilityResult.from_dict(original.to_dict())
        assert restored.variant_label == original.variant_label
        assert restored.mirna_name == original.mirna_name
        assert restored.mean_accessibility == pytest.approx(original.mean_accessibility)
 
    def test_none_accessibility_survives_roundtrip(self):
        original = AccessibilityResult("00", "test-miR", mean_accessibility=None)
        restored = AccessibilityResult.from_dict(original.to_dict())
        assert restored.mean_accessibility is None
 
 
# ---------------------------------------------------------------------------
# save/load interaction results checkpoint (interaction_analysis.py)
# ---------------------------------------------------------------------------
 
class TestSaveLoadInteractionResults:
    def test_save_creates_both_json_files(
        self, tmp_path, sample_interaction_results, sample_accessibility_results
    ):
        save_interaction_results(
            sample_interaction_results, sample_accessibility_results, tmp_path
        )
        assert (tmp_path / "interaction_results.json").exists()
        assert (tmp_path / "accessibility_results.json").exists()
 
    def test_load_restores_interaction_count(
        self, tmp_path, config, sample_interaction_results, sample_accessibility_results
    ):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        save_interaction_results(
            sample_interaction_results, sample_accessibility_results, output_dir
        )
        loaded_int, loaded_acc = load_interaction_results(config)
        assert len(loaded_int) == len(sample_interaction_results)
        assert len(loaded_acc) == len(sample_accessibility_results)
 
    def test_load_preserves_binding_energies(
        self, tmp_path, config, sample_interaction_results, sample_accessibility_results
    ):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        save_interaction_results(
            sample_interaction_results, sample_accessibility_results, output_dir
        )
        loaded_int, _ = load_interaction_results(config)
        original_energies = sorted(r.binding_energy for r in sample_interaction_results)
        loaded_energies = sorted(r.binding_energy for r in loaded_int)
        assert loaded_energies == pytest.approx(original_energies)
 
    def test_load_preserves_accessibility_values(
        self, tmp_path, config, sample_interaction_results, sample_accessibility_results
    ):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        save_interaction_results(
            sample_interaction_results, sample_accessibility_results, output_dir
        )
        _, loaded_acc = load_interaction_results(config)
        original_vals = sorted(r.mean_accessibility for r in sample_accessibility_results)
        loaded_vals = sorted(r.mean_accessibility for r in loaded_acc)
        assert loaded_vals == pytest.approx(original_vals)
 
    def test_load_raises_when_interaction_file_missing(self, tmp_path, config):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        # Write only the accessibility file — interaction file absent
        (output_dir / "accessibility_results.json").write_text("[]")
        with pytest.raises(FileNotFoundError, match="interaction_results.json"):
            load_interaction_results(config)
 
    def test_load_raises_when_accessibility_file_missing(
        self, tmp_path, config, sample_interaction_results
    ):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        # Write only the interaction file — accessibility file absent
        (output_dir / "interaction_results.json").write_text("[]")
        with pytest.raises(FileNotFoundError, match="accessibility_results.json"):
            load_interaction_results(config)
 
    def test_empty_lists_save_and_load_cleanly(self, tmp_path, config):
        output_dir = tmp_path / "intarna"
        output_dir.mkdir()
        config._raw["interaction_analysis"]["output_dir"] = str(output_dir)
        save_interaction_results([], [], output_dir)
        loaded_int, loaded_acc = load_interaction_results(config)
        assert loaded_int == []
        assert loaded_acc == []
 
 
# ---------------------------------------------------------------------------
# load_comparison_csv (comparison.py)
# ---------------------------------------------------------------------------
 
class TestLoadComparisonCsv:
    def test_loads_saved_csv(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        save_comparison_csv(df, config)
        loaded = load_comparison_csv(config)
        assert isinstance(loaded, pd.DataFrame)
        assert len(loaded) == len(df)
 
    def test_loaded_columns_match(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        save_comparison_csv(df, config)
        loaded = load_comparison_csv(config)
        assert set(loaded.columns) == set(df.columns)
 
    def test_raises_when_csv_missing(self, config):
        # Ensure the file does not exist
        config.comparison.output_file.unlink(missing_ok=True)
        with pytest.raises(FileNotFoundError, match="Comparison CSV not found"):
            load_comparison_csv(config)
 
 
# ---------------------------------------------------------------------------
# generate_selected_plots (visualization.py)
# ---------------------------------------------------------------------------
 
class TestGenerateSelectedPlots:
    def test_generates_only_requested_plots(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_selected_plots(df, config, ["mfe_barplot"])
        assert len(saved) == 1
        assert saved[0].stem == "mfe_barplot"
 
    def test_generates_multiple_selected_plots(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_selected_plots(
            df, config, ["mfe_barplot", "mea_barplot", "mfe_vs_mea_scatter"]
        )
        stems = {p.stem for p in saved}
        assert stems == {"mfe_barplot", "mea_barplot", "mfe_vs_mea_scatter"}
 
    def test_unknown_plot_name_skipped_no_crash(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        # "not_a_real_plot" should be silently skipped
        saved = generate_selected_plots(df, config, ["mfe_barplot", "not_a_real_plot"])
        assert len(saved) == 1
 
    def test_files_written_to_output_dir(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_selected_plots(df, config, ["mfe_barplot", "mea_barplot"])
        for p in saved:
            assert p.parent == config.visualization.output_dir
            assert p.exists()
 
    def test_empty_plot_list_returns_empty(
        self, config, sample_folding_results,
        sample_interaction_results, sample_accessibility_results
    ):
        df = build_comparison_table(
            sample_folding_results, sample_interaction_results,
            sample_accessibility_results, config
        )
        saved = generate_selected_plots(df, config, [])
        assert saved == []