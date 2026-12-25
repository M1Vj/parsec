"""Restore the exact Phase 2 inputs from local Git history, without a network call."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = "7b6f02eb0d1fbce0516f905bc0187d0dc48062e7"
MANIFEST_SHA = "38bbb076b1f2ce0926f4f3270a445c9718362939abc9392d7830880ddc5cc178"
BASE = Path("results/phase2")


def restore(root: Path = ROOT) -> int:
    manifest = (root / BASE / "manifest_p2.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError("Unexpected Phase 2 archive manifest")
    inputs = json.loads(manifest)["inputs"]
    dest = root / BASE / "predictions"
    if dest.is_symlink():
        raise ValueError("Refusing symlinked predictions directory")
    dest.mkdir(exist_ok=True)
    missing = []
    for name, digest in inputs.items():
        target = dest / name
        if target.is_symlink():
            raise ValueError(f"Refusing symlink: {name}")
        if not target.exists():
            missing.append(name)
        elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Existing prediction differs, refusing to overwrite: {name}")

    if missing:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            for name in missing:
                source = f"{ARCHIVE}:results/phase2/predictions/{name}"
                staged = Path(tmp) / name
                with staged.open("xb") as output:
                    subprocess.run(
                        ["git", "cat-file", "blob", source], cwd=root, stdout=output,
                        check=True, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
                    )
                if hashlib.sha256(staged.read_bytes()).hexdigest() != inputs[name]:
                    raise ValueError(f"Git archive digest mismatch: {name}")
            for name in missing:
                # An interrupted restore is resumable. Never replace a concurrent writer.
                os.link(Path(tmp) / name, dest / name)
    return len(missing)


if __name__ == "__main__":
    try:
        count = restore()
    except subprocess.CalledProcessError:
        raise SystemExit(f"Missing archive {ARCHIVE}. Use a full clone or fetch the archive commit.")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print(f"Verified all 23 prediction archives. Restored {count}.")
