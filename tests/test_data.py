"""Tests for src/parsec/data.py. Offline: no network, no downloads."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from parsec.data import (  # noqa: E402
    BLIND_COLUMNS,
    LABELED_COLUMNS,
    SMOKE_SEED,
    MatrixCell,
    all_conditions,
    cache_dir,
    load_yaml,
    matrix_cells,
    smoke_cells,
    smoke_rows,
)

REPO = os.path.join(os.path.dirname(__file__), "..")


def _configs():
    return {
        "base": load_yaml(os.path.join(REPO, "configs", "base_corpus.yaml")),
        "attacks": load_yaml(os.path.join(REPO, "configs", "attack_matrix.yaml")),
        "splits": load_yaml(os.path.join(REPO, "configs", "splits.yaml")),
    }


def test_configs_load_and_cross_reference():
    cfg = _configs()
    assert cfg["base"]["dataset"]["hf_id"] == "liamdugan/raid"
    cond_names = [c["name"] for c in all_conditions(cfg["attacks"])]
    assert "none" in cond_names and "paraphrase" in cond_names
    # every attack named anywhere (primary grid + split partitions) must exist
    for atk in cfg["attacks"]["primary_grid"]["attacks"]:
        assert atk in cond_names, atk
    for part in cfg["splits"]["partitions"]:
        for atk in part.get("attacks", []):
            assert atk in cond_names, (part["name"], atk)
    # splits primary grid configs must reference real labeled configs only
    labeled = [
        name
        for name, c in cfg["base"]["configs"].items()
        if len(c.get("columns", [])) == len(LABELED_COLUMNS)
    ]
    assert cfg["splits"]["primary_corpus_config"] in labeled
    assert cfg["splits"]["group_key"] == "source_id"


def test_blind_config_excluded_from_matrix():
    cfg = _configs()
    cells = matrix_cells(cfg["base"], cfg["attacks"], cfg["splits"])
    assert cells, "matrix must be non-empty"
    for cell in cells:
        assert cell.source_config != "raid_test", "blind split in matrix"
        assert cell.source_split in ("train", "extra")
    # tier-1 (unverified order) conditions are all present; nothing fabricated
    tier1 = {c["name"] for c in all_conditions(cfg["attacks"]) if c.get("tier") == 1}
    got = {c.attack for c in cells}
    assert tier1 <= got


def test_matrix_cell_declared_balance_shape():
    cell = MatrixCell(
        source_config="raid", source_split="train", attack="paraphrase",
        generator_models=["human", "chatgpt"],
    )
    d = cell.to_dict()
    assert d["source_config"] == "raid"
    assert d["attack"] == "paraphrase"
    assert d["generator_models"] == ["human", "chatgpt"]
    assert d["class_balance"]["source"] == "declared-unmeasured"


def test_smoke_rows_match_labeled_schema_and_are_deterministic():
    a, b = smoke_rows(), smoke_rows(seed=SMOKE_SEED)
    assert a == b, "smoke slice must be deterministic per seed"
    assert len(a) > 0
    for row in a:
        assert list(row.keys()) == LABELED_COLUMNS
    assert len(BLIND_COLUMNS) == 2  # blind schema guard


def test_smoke_cells_measured_balance():
    cells = smoke_cells(smoke_rows())
    assert cells, "smoke must yield cells"
    for cell in cells:
        d = cell.to_dict()
        bal = d["class_balance"]
        assert bal["source"] == "measured"
        assert bal["total"] == bal["human"] + bal["model"]
        assert 0.0 <= bal["p_model"] <= 1.0
    # human-only 'none' cell exists; paraphrase cell has model rows
    by_attack = {c.attack: c for c in cells}
    assert by_attack["none"].model_rows == 0
    assert by_attack["paraphrase"].model_rows > 0


def test_smoke_fits_download_budget():
    raw = str(smoke_rows()).encode()
    assert len(raw) < 50_000_000


def test_cache_dir_respects_env(monkeypatch=None):
    # stdlib-only env override check (works under pytest or plain runner)
    os.environ["PARSEC_CACHE"] = "/tmp/parsec-test-cache"
    try:
        assert str(cache_dir()) == "/tmp/parsec-test-cache"
    finally:
        del os.environ["PARSEC_CACHE"]
    assert str(cache_dir()).endswith(os.path.join(".cache", "parsec"))
