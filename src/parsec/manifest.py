"""PARSEC manifests: canonical content hashes + byte-stable emit/verify.

A manifest records, per matrix cell, the source configuration, attack
condition, declared generator models, class balance, and a per-cell content
hash; the top-level manifest_sha256 covers the cell list plus the corpus
revision and split seeds, so runs are reproducible. Wall-clock timestamps are
kept OUTSIDE the hashed payload: identical inputs always hash identically.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_VERSION = 1


def canonical(obj) -> bytes:
    """Canonical JSON encoding: sorted keys, compact separators, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def cell_hash(cell: dict) -> str:
    """Content hash of one manifest cell (its full declared content)."""
    return sha256_of(cell)


def _as_dict(cell):
    """Accept plain dicts or cell objects exposing to_dict() (e.g. MatrixCell)."""
    if isinstance(cell, dict):
        return dict(cell)
    to_dict = getattr(cell, "to_dict", None)
    if callable(to_dict):
        d = to_dict()
        if isinstance(d, dict):
            return d
    raise TypeError(f"manifest cell must be a dict or expose to_dict(): {type(cell)!r}")


def emit_manifest(
    cells: list[dict],
    corpus: dict | None = None,
    splits_ref: dict | None = None,
    smoke: dict | None = None,
) -> dict:
    """Build a manifest. Cells are sorted canonically so order is stable."""
    dicts = [_as_dict(c) for c in cells]
    ordered = sorted(dicts, key=canonical)
    hashed = []
    for cell in ordered:
        entry = dict(cell)
        entry["content_hash"] = cell_hash(cell)
        hashed.append(entry)
    hashed.sort(key=lambda e: (e["source_config"], e["source_split"], e["attack"]))
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "corpus": corpus or {},
        "splits_ref": splits_ref or {},
        "cells": hashed,
    }
    if smoke is not None:
        payload["smoke"] = smoke
    manifest = dict(payload)
    manifest["manifest_sha256"] = sha256_of(payload)
    return manifest


def manifest_text(manifest: dict) -> str:
    """Byte-stable serialisation: canonical JSON + trailing newline."""
    return canonical(manifest).decode("utf-8") + "\n"


def write_manifest(manifest: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Recompute the digest at write time so the file can never carry a stale one.
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    manifest = dict(payload)
    manifest["manifest_sha256"] = sha256_of(payload)
    out.write_text(manifest_text(manifest), encoding="utf-8")
    return out


def verify_manifest(path: str | Path) -> bool:
    """Recompute every digest; True only if all match."""
    raw = Path(path).read_text(encoding="utf-8")
    manifest = json.loads(raw)
    digest = manifest.get("manifest_sha256")
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if not isinstance(digest, str) or digest != sha256_of(payload):
        return False
    for cell in payload.get("cells", []):
        content = {k: v for k, v in cell.items() if k != "content_hash"}
        if cell.get("content_hash") != cell_hash(content):
            return False
    return True
