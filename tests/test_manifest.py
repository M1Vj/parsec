"""Tests for src/parsec/manifest.py. Offline: hashing and round-trips only."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from parsec import manifest as M  # noqa: E402
from parsec.data import smoke_cells, smoke_rows  # noqa: E402


def _cells():
    return [c.to_dict() for c in smoke_cells(smoke_rows())]


def test_manifest_hash_stable_across_input_order():
    cells = _cells()
    m1 = M.emit_manifest(list(cells))
    m2 = M.emit_manifest(list(reversed(cells)))
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["cells"] == m2["cells"]


def test_manifest_covers_source_attack_model_balance_and_hash():
    m = M.emit_manifest(_cells(), corpus={"dataset": "x", "revision": "y"})
    assert m["manifest_version"] == 1
    for cell in m["cells"]:
        assert cell["source_config"] and cell["source_split"]
        assert cell["attack"]
        assert cell["generator_models"]
        assert set(cell["class_balance"]) >= {"human", "model", "total", "source"}
        assert len(cell["content_hash"]) == 64
    assert len(m["manifest_sha256"]) == 64


def test_write_verify_roundtrip_and_byte_stability(tmp_path=None):
    import tempfile

    d = tmp_path or tempfile.mkdtemp()
    p1 = os.path.join(str(d), "a.json")
    p2 = os.path.join(str(d), "b.json")
    m = M.emit_manifest(_cells(), corpus={"dataset": "x"})
    M.write_manifest(m, p1)
    M.write_manifest(m, p2)
    assert M.verify_manifest(p1) is True
    with open(p1, "rb") as fh1, open(p2, "rb") as fh2:
        assert fh1.read() == fh2.read(), "double run must be byte-identical"


def test_verify_rejects_tampering():
    import tempfile

    p = os.path.join(tempfile.mkdtemp(), "m.json")
    M.write_manifest(M.emit_manifest(_cells()), p)
    with open(p, encoding="utf-8") as fh:
        doc = json.load(fh)
    doc["cells"][0]["attack"] = "MUTATED"
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    assert M.verify_manifest(p) is False


def test_emit_accepts_cell_objects_directly():
    # Regression: emit_manifest(matrix_cells(...)) raised TypeError because
    # MatrixCell objects are not JSON serialisable. Coercion must apply.
    objs = smoke_cells(smoke_rows())
    m = M.emit_manifest(objs)
    assert len(m["cells"]) == len(objs)
    assert M.verify_manifest(_write(m)) is True


def _write(m):
    import tempfile

    p = os.path.join(tempfile.mkdtemp(), "m.json")
    M.write_manifest(m, p)
    return p


def test_no_wallclock_inside_digest():
    import time

    m1 = M.emit_manifest(_cells())
    time.sleep(0.01)
    m2 = M.emit_manifest(_cells())
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert M.manifest_text(m1) == M.manifest_text(m2)
