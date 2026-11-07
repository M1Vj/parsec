"""PARSEC data plane: corpus config, attack matrix, splits, smoke slice.

Reads the three YAMLs under configs/, builds the experiment-matrix manifest
rows, and offers a fully offline smoke mode (synthetic miniature slice, seeded)
so CI and fresh clones verify the plane without any download.

No function in this module downloads the corpus. The only network helper,
`fetch_first_rows`, hits the Hugging Face datasets-server metadata endpoint
(first-rows, kilobytes) and enforces a hard byte cap; it is for schema probes,
never for bulk reads. Bulk reads stream on Colab (P1) under cache_dir().
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.request
from dataclasses import dataclass, field
from operator import index
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
CONFIG_DIR = REPO_ROOT / "configs"

DATASET_ID = "liamdugan/raid"
DATASET_REVISION = "865cac74188466cb0c3b7574a10204007b57a459"  # observed 2026-10-04

# Observed 11-column schema of raid/train + raid/extra (first-rows API).
LABELED_COLUMNS = [
    "id", "adv_source_id", "source_id", "model", "decoding",
    "repetition_penalty", "attack", "domain", "title", "prompt", "generation",
]
# Observed 2-column schema of raid_test/test (blind, unlabeled).
BLIND_COLUMNS = ["id", "generation"]

SMOKE_SEED = 20261004
SMOKE_MODELS = ["human", "chatgpt", "llama-chat"]
SMOKE_ATTACKS = ["none", "synonym", "paraphrase"]
SMOKE_DOMAINS = ["news", "abstracts"]
SMOKE_ROWS_PER_CELL = 4


def cache_dir() -> Path:
    """Documented cache location for streaming corpus reads (created lazily)."""
    base = os.environ.get("PARSEC_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "parsec"
    )
    return Path(base)


def _minimal_yaml_load(text: str) -> dict:
    """Fallback parser for the three simple config files (pyyaml preferred)."""
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        raise RuntimeError(
            "pyyaml is required to read configs/ (pip install pyyaml). "
            "The fallback was removed rather than risk silent mis-parsing."
        )


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = _minimal_yaml_load(fh.read())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def all_conditions(attacks: dict) -> list[dict]:
    """All attack conditions in file order (tiers are per-condition `tier` fields)."""
    return [dict(c) for c in attacks.get("conditions", [])]


@dataclass
class MatrixCell:
    source_config: str
    source_split: str
    attack: str
    generator_models: list[str] = field(default_factory=list)
    human_rows: int = 0
    model_rows: int = 0
    balance_source: str = "declared-unmeasured"  # or "measured"

    def class_balance(self) -> dict:
        total = self.human_rows + self.model_rows
        return {
            "human": self.human_rows,
            "model": self.model_rows,
            "total": total,
            "p_model": (self.model_rows / total) if total else 0.0,
            "source": self.balance_source,
        }

    def to_dict(self) -> dict:
        return {
            "source_config": self.source_config,
            "source_split": self.source_split,
            "attack": self.attack,
            "generator_models": list(self.generator_models),
            "class_balance": self.class_balance(),
        }


def matrix_cells(
    base: dict, attacks: dict, splits: dict, *, primary_only: bool = False
) -> list[MatrixCell]:
    """Cross (labeled config x attack) into manifest cells.

    Only labeled configs (11-col schema) enter the matrix; raid_test/test is
    blind and can never be a fit/calib reporting split.
    """
    wanted = (
        attacks.get("primary_grid", {}).get("attacks", [])
        if primary_only
        else None
    )
    cond_names = [
        c["name"] for c in all_conditions(attacks) if wanted is None or c["name"] in wanted
    ]
    configs = base.get("configs", {})
    items = configs.items() if isinstance(configs, dict) else ()
    labeled = [
        (cfg_name, sname)
        for cfg_name, c in items
        if isinstance(c, dict)
        and len(c.get("columns", [])) == len(LABELED_COLUMNS)
        for sname in (c.get("splits", []) or [])
        if sname in ("train", "extra")
    ]
    models = base.get("models_declared", []) + ["human"]
    cells = [
        MatrixCell(
            source_config=cfg,
            source_split=sp,
            attack=atk,
            generator_models=models,
        )
        for cfg, sp in labeled
        for atk in cond_names
    ]
    return cells


def smoke_rows(seed: int = SMOKE_SEED) -> list[dict]:
    """Deterministic synthetic miniature slice matching the 11-col schema.

    Zero network, zero download. Human rows use attack='none'; model rows cycle
    SMOKE_ATTACKS. UUIDs are fake but well-formed and stable per seed.
    """
    rng = random.Random(seed)
    rows: list[dict] = []
    for domain in SMOKE_DOMAINS:
        for model in SMOKE_MODELS:
            attacks = ["none"] if model == "human" else SMOKE_ATTACKS[1:]
            for attack in attacks:
                for k in range(SMOKE_ROWS_PER_CELL):
                    sid = "src-%s-%s-%d" % (domain, model, k)
                    gid = hashlib.sha256(
                        ("%s|%d" % (sid, seed)).encode()
                    ).hexdigest()[:8]
                    rows.append(
                        {
                            "id": "gen-%s-%s" % (gid, k),
                            "adv_source_id": "gen-%s-%s" % (gid, k),
                            "source_id": sid,
                            "model": model,
                            "decoding": None if model == "human" else rng.choice(["greedy", "sampling"]),
                            "repetition_penalty": None,
                            "attack": attack,
                            "domain": domain,
                            "title": "smoke-title-%d" % k,
                            "prompt": None,
                            "generation": "smoke text %s %s %d seed=%d" % (domain, model, k, seed),
                        }
                    )
    rng.shuffle(rows)
    return rows


def smoke_cells(rows: list[dict]) -> list[MatrixCell]:
    """Aggregate synthetic rows into measured cells (balance_source=measured)."""
    from collections import Counter

    counts: Counter = Counter()
    humans: Counter = Counter()
    key_models: dict[tuple, set] = {}
    for r in rows:
        key = ("raid", "train", r["attack"])
        counts[key] += 1
        if r["model"] == "human":
            humans[key] += 1
        key_models.setdefault(key, set()).add(r["model"])
    cells = []
    for (cfg, sp, atk), total in sorted(counts.items()):
        h = humans.get((cfg, sp, atk), 0)
        cells.append(
            MatrixCell(
                source_config=cfg,
                source_split=sp,
                attack=atk,
                generator_models=sorted(key_models[(cfg, sp, atk)]),
                human_rows=h,
                model_rows=total - h,
                balance_source="measured",
            )
        )
    return cells


def fetch_first_rows(
    dataset: str = DATASET_ID,
    config: str = "raid",
    split: str = "train",
    length: int = 5,
    max_bytes: int = 1_000_000,
) -> dict:
    """Schema probe via datasets-server first-rows (KB-scale). Hard byte cap.

    Raises ValueError if the payload exceeds max_bytes (default 1MB, far below
    the 50MB lane budget). max_bytes must be a nonnegative integer, validated
    before opening a connection. Never used for bulk reads.
    """
    max_bytes = index(max_bytes)
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")

    from urllib.parse import quote

    url = (
        "https://datasets-server.huggingface.co/first-rows?dataset=%s&config=%s&split=%s"
        % (quote(dataset, safe=""), quote(config, safe=""), quote(split, safe=""))
    )
    req = urllib.request.Request(url, headers={"User-Agent": "parsec-schema-probe/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("first-rows payload exceeded %d bytes; refusing" % max_bytes)
    return json.loads(raw.decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="PARSEC data plane smoke test")
    ap.add_argument("--smoke", action="store_true", help="offline synthetic smoke run")
    ap.add_argument("--out", default=None, help="manifest output path")
    args = ap.parse_args(argv)

    if not args.smoke:
        ap.print_help()
        return 2

    from .manifest import emit_manifest, write_manifest, verify_manifest

    base = load_yaml(CONFIG_DIR / "base_corpus.yaml")
    attacks = load_yaml(CONFIG_DIR / "attack_matrix.yaml")
    splits = load_yaml(CONFIG_DIR / "splits.yaml")
    rows = smoke_rows()
    cells = smoke_cells(rows)
    manifest = emit_manifest(
        [c.to_dict() for c in cells],
        corpus={"dataset": base.get("dataset"), "revision": base.get("revision")},
        splits_ref={
            "group_key": splits.get("group_key"),
            "seeds": splits.get("seeds"),
            "operating_points": splits.get("operating_points"),
        },
        smoke={"rows": len(rows), "seed": SMOKE_SEED},
    )
    out = Path(args.out) if args.out else cache_dir() / "smoke-manifest.json"
    write_manifest(manifest, out)
    ok = verify_manifest(out)
    print("smoke rows=%d cells=%d manifest=%s verified=%s" % (len(rows), len(cells), out, ok))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
