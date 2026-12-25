"""The compact checkout must recover exact archive inputs without clobbering evidence."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "restore_predictions", ROOT / "experiments/phase2/restore_predictions.py"
)
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)


def test_restore_offline_and_refuse_conflicts(tmp_path, monkeypatch):
    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--absolute-git-dir"], text=True, cwd=ROOT
    ).strip()
    monkeypatch.setenv("GIT_DIR", git_dir)
    base = tmp_path / restore.BASE
    base.mkdir(parents=True)
    manifest = base / "manifest_p2.json"
    shutil.copyfile(ROOT / restore.BASE / manifest.name, manifest)
    assert restore.restore(tmp_path) == 23
    files = sorted((base / "predictions").glob("*.npz"))
    assert len(files) == 23
    assert restore.restore(tmp_path) == 0
    files[0].unlink()
    files[-1].write_bytes(b"local change")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        restore.restore(tmp_path)
    assert files[-1].read_bytes() == b"local change"
    assert not files[0].exists()
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unexpected"):
        restore.restore(tmp_path)
