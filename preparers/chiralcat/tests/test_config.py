"""Configuration: path resolution, class validation and the curation defaults."""

from __future__ import annotations

from collections import Counter

import pytest
import yaml
from conftest import CONFIG_PATH, EXPECTED_CORRECTIONS

from chiralcat_dataset.chemistry import canonical_smiles
from chiralcat_dataset.config import PipelineConfig, TypedSource

MINIMAL = {
    "extraction": {
        "data_dir": "data",
        "sources": [
            {"kind": "typed", "path": "typed.pkl"},
            {"kind": "fixed_label", "path": "fixed.pkl", "label": "axial"},
        ],
    }
}


def _load(directory, payload) -> PipelineConfig:
    path = directory / "pipeline.yaml"
    path.write_text(yaml.safe_dump(payload))
    return PipelineConfig.from_yaml(path)


@pytest.mark.parametrize(
    "payload",
    [
        {
            "extraction": {
                "sources": [{"kind": "fixed_label", "path": "x.pkl", "label": "sideways"}]
            }
        },
        {**MINIMAL, "organometallic": {"target_class": "sideways"}},
    ],
)
def test_an_unknown_class_anywhere_in_the_config_is_rejected(tmp_path, payload):
    with pytest.raises(ValueError, match="Unknown chiral class"):
        _load(tmp_path, payload)


def test_paths_resolve_against_the_config_file_not_the_cwd(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    config = _load(nested, MINIMAL)
    assert config.data_dir == (nested / "data").resolve()
    assert config.output_dir == (nested / "output").resolve()
    assert config.corrections_path == (nested / "corrections.yaml").resolve()


def test_defaults_encode_the_curation_policy(tmp_path):
    config = _load(tmp_path, MINIMAL)
    typed_source = config.extraction.sources[0]
    assert isinstance(typed_source, TypedSource)
    assert typed_source.drop_types == ["unknown"]
    assert config.repair.enabled is True
    assert config.organometallic.target_class == "planar"
    assert config.validation.on_uncovered_mislabel == "warn"
    assert config.validation.audit_central_stereo is True


def test_the_shipped_corrections_parse_and_name_distinct_molecules():
    """Checked without the source pickles: the extraction keys every correction
    by its canonical SMILES, so one that does not parse aborts the build and two
    spellings of one molecule would silently override each other."""
    corrections = PipelineConfig.from_yaml(CONFIG_PATH).load_corrections().corrections
    assert Counter(correction.kind for correction in corrections) == EXPECTED_CORRECTIONS
    canonical = [canonical_smiles(correction.smiles) for correction in corrections]
    assert None not in canonical
    assert len(set(canonical)) == len(canonical)
