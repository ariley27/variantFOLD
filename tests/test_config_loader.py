"""
tests/test_config_loader.py
Unit tests for config_loader.py
Run with: pytest tests/test_config_loader.py -v
"""

import pytest
import yaml
from pathlib import Path

from src.config_loader import load_config, PipelineConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def valid_config_file(tmp_path):
    """Write a minimal valid config to a temp directory with real-looking input files."""
    # Create dummy FASTA files so path validation passes
    (tmp_path / "seq_ref.fa").write_text(">ref\nATCG\n")
    (tmp_path / "seq_alt.fa").write_text(">alt\nATGG\n")

    config = {
        "project": {
            "name": "test_project",
            "output_dir": "data/output",
            "log_level": "DEBUG",
        },
        "input": {
            "aligned": True,
            "sequences": [
                {"path": "seq_ref.fa", "label": "REF", "is_reference": True},
                {"path": "seq_alt.fa", "label": "ALT", "is_reference": False},
            ],
        },
        "snp_detection": {"max_snps": 15},
        "variant_generation": {
            "max_combinations": 1024,
            "sample_mode": False,
            "sample_seed": 42,
            "output_dir": "data/output/variants",
        },
        "rna_folding": {
            "tool": "RNAfold",
            "temperature": 37.0,
            "compute_partfunc": True,
            "compute_mea": True,
            "region": {"start": None, "end": None},
            "output_dir": "data/output/rnafold",
        },
        "interaction_analysis": {
            "tool": "IntaRNA",
            "temperature": 37.0,
            "output_dir": "data/output/intarna",
            "mirnas": [
                {
                    "name": "test-miR",
                    "sequence": "CAAAGUGCUAACAGUGCAGGUAG",
                    "target_region": {"start": 298, "end": 305},
                }
            ],
            "intarna_params": {"seed_bp": 7, "seed_max_up": 0},
        },
        "accessibility": {
            "enabled": True,
            "tool": "RNAplfold",
            "window": 200,
            "max_bp_span": 150,
            "output_dir": "data/output/accessibility",
        },
        "comparison": {
            "reference_label": "REF",
            "metrics": ["MFE", "MEA"],
            "output_file": "data/output/comparison_results.csv",
        },
        "visualization": {
            "output_dir": "data/output/plots",
            "format": "png",
            "dpi": 150,
            "plots": {"mfe_barplot": True},
        },
    }

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config))
    return config_path


# ---------------------------------------------------------------------------
# Happy path tests
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_returns_pipeline_config(self, valid_config_file):
        cfg = load_config(valid_config_file)
        assert isinstance(cfg, PipelineConfig)

    def test_project_name(self, valid_config_file):
        cfg = load_config(valid_config_file)
        assert cfg.project.name == "test_project"

    def test_reference_sequence(self, valid_config_file):
        cfg = load_config(valid_config_file)
        ref = cfg.input.reference
        assert ref.label == "REF"
        assert ref.is_reference is True

    def test_non_reference_sequence(self, valid_config_file):
        cfg = load_config(valid_config_file)
        entries = cfg.input.sequence_entries
        non_refs = [e for e in entries if not e.is_reference]
        assert len(non_refs) == 1
        assert non_refs[0].label == "ALT"

    def test_input_paths_are_absolute(self, valid_config_file):
        cfg = load_config(valid_config_file)
        for entry in cfg.input.sequence_entries:
            assert entry.path.is_absolute()

    def test_mirna_entry(self, valid_config_file):
        cfg = load_config(valid_config_file)
        mirnas = cfg.interaction_analysis.mirna_entries
        assert len(mirnas) == 1
        assert mirnas[0].name == "test-miR"
        assert mirnas[0].target_start == 298
        assert mirnas[0].target_end == 305

    def test_comparison_reference_label(self, valid_config_file):
        cfg = load_config(valid_config_file)
        assert cfg.comparison.reference_label == "REF"

    def test_folding_region_not_defined(self, valid_config_file):
        cfg = load_config(valid_config_file)
        assert cfg.rna_folding.region.is_defined is False

    def test_repr(self, valid_config_file):
        cfg = load_config(valid_config_file)
        assert "test_project" in repr(cfg)


# ---------------------------------------------------------------------------
# Validation failure tests
# ---------------------------------------------------------------------------

class TestValidationFailures:
    def _write_config(self, tmp_path, overrides: dict) -> Path:
        """Helper to build a config with targeted overrides."""
        (tmp_path / "seq_ref.fa").write_text(">ref\nATCG\n")
        (tmp_path / "seq_alt.fa").write_text(">alt\nATGG\n")

        base = {
            "project": {"name": "x", "output_dir": "out", "log_level": "INFO"},
            "input": {
                "aligned": True,
                "sequences": [
                    {"path": "seq_ref.fa", "label": "REF", "is_reference": True},
                    {"path": "seq_alt.fa", "label": "ALT", "is_reference": False},
                ],
            },
            "snp_detection": {"max_snps": 15},
            "variant_generation": {"max_combinations": 1024, "sample_mode": False,
                                   "sample_seed": 42, "output_dir": "out/v"},
            "rna_folding": {"tool": "RNAfold", "temperature": 37.0,
                            "compute_partfunc": True, "compute_mea": True,
                            "region": {"start": None, "end": None}, "output_dir": "out/rf"},
            "interaction_analysis": {
                "tool": "IntaRNA", "temperature": 37.0, "output_dir": "out/ia",
                "mirnas": [{"name": "m", "sequence": "AUGC",
                            "target_region": {"start": 10, "end": 20}}],
                "intarna_params": {},
            },
            "accessibility": {"enabled": True, "tool": "RNAplfold",
                              "window": 200, "max_bp_span": 150, "output_dir": "out/acc"},
            "comparison": {"reference_label": "REF", "metrics": ["MFE"],
                           "output_file": "out/results.csv"},
            "visualization": {"output_dir": "out/plots", "format": "png",
                              "dpi": 150, "plots": {}},
        }

        def deep_update(d, u):
            for k, v in u.items():
                if isinstance(v, dict) and k in d:
                    deep_update(d[k], v)
                else:
                    d[k] = v

        deep_update(base, overrides)
        p = tmp_path / "config.yaml"
        p.write_text(yaml.dump(base))
        return p

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")

    def test_missing_input_file(self, tmp_path):
        p = self._write_config(tmp_path, {
            "input": {"sequences": [
                {"path": "DOES_NOT_EXIST.fa", "label": "X", "is_reference": True}
            ]}
        })
        with pytest.raises(FileNotFoundError):
            load_config(p)

    def test_no_reference_sequence(self, tmp_path):
        (tmp_path / "seq_ref.fa").write_text(">ref\nATCG\n")
        p = self._write_config(tmp_path, {
            "input": {"sequences": [
                {"path": "seq_ref.fa", "label": "REF", "is_reference": False}
            ]}
        })
        with pytest.raises(ValueError, match="Exactly one sequence"):
            load_config(p)

    def test_multiple_references(self, tmp_path):
        (tmp_path / "seq_ref.fa").write_text(">ref\nATCG\n")
        (tmp_path / "seq_alt.fa").write_text(">alt\nATGG\n")
        p = self._write_config(tmp_path, {
            "input": {"sequences": [
                {"path": "seq_ref.fa", "label": "A", "is_reference": True},
                {"path": "seq_alt.fa", "label": "B", "is_reference": True},
            ]}
        })
        with pytest.raises(ValueError, match="Exactly one sequence"):
            load_config(p)

    def test_invalid_mirna_bases(self, tmp_path):
        p = self._write_config(tmp_path, {
            "interaction_analysis": {
                "mirnas": [{"name": "bad", "sequence": "ATGCX123",
                            "target_region": {"start": 1, "end": 5}}],
                "tool": "IntaRNA", "temperature": 37.0,
                "output_dir": "out/ia", "intarna_params": {},
            }
        })
        with pytest.raises(ValueError, match="invalid characters"):
            load_config(p)

    def test_target_region_end_before_start(self, tmp_path):
        p = self._write_config(tmp_path, {
            "interaction_analysis": {
                "mirnas": [{"name": "m", "sequence": "AUGC",
                            "target_region": {"start": 100, "end": 50}}],
                "tool": "IntaRNA", "temperature": 37.0,
                "output_dir": "out/ia", "intarna_params": {},
            }
        })
        with pytest.raises(ValueError, match="end.*>= start"):
            load_config(p)

    def test_reference_label_mismatch(self, tmp_path):
        p = self._write_config(tmp_path, {
            "comparison": {"reference_label": "NONEXISTENT",
                           "metrics": ["MFE"], "output_file": "out/r.csv"}
        })
        with pytest.raises(ValueError, match="reference_label"):
            load_config(p)
