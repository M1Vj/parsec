#!/usr/bin/env python3
"""Stage W1 — Open Data Spine & ESL Builder for PARSEC Phase 2.

Resumable per component via ``--only {raid,esl,mage,splits,all}``:
  - RAID-100K (``raid_p2_spine.parquet``): Single-pass stream of
    ``liamdugan/raid`` (split=train). Deterministic source_id bucket assignment
    (seed=20261204) into 4 strictly disjoint buckets:
    ``fit`` (40,000), ``calib_fit`` (10,000), ``calib_conf`` (10,000),
    ``eval`` (40,000) BEFORE any row selection.
    Also extracts ``calib_traj_roots.parquet`` (600 from calib_fit),
    ``eval_traj_roots.parquet`` (1,400 from eval), and
    ``para_aug_roots.parquet`` (2,000 from fit).
  - ESL & Native Control (``esl_p2_spine.parquet``):
      * BEA-2019 ``wi+locness_v2.1.bea19.tar.gz`` essay-level JSONL
        (``wi+locness/json/{A,B,C}.{train,dev}.json`` + ``N.dev.json``),
        applying non-null char edits in reverse offset order and explicitly
        skipping ``replacement is None`` detection-only spans.
      * ``scrosseye/ELLIPSE-Corpus`` train CSV + encrypted test zip
        (``pwd=b"ellipse_test"``), preserving Overall + 6 analytic scores.
      * ``nlpatunt/D_persuade_2`` stratified 4,000 native (ell_status=="No") +
        1,000 ELL (ell_status=="Yes").
  - MAGE-10K (``mage_10k.parquet``): Balanced 10,000 rows from ``yaful/MAGE``.
  - Velocity Roots (``vel_roots.parquet``): ``calib_vel`` (2,000 from calib_fit)
    + ``eval_vel`` (6,000: 2k clean RAID eval + 2k placeholder/unseen k=1,2
    paraphrase joined post-W2 + 2k ESL raw/edited + native control).
  - Observable pure-Python/NumPy style features computed for every document.
  - Verifies 4-way source_id intersection == empty set, checks n_neg >= 2,000,
    and writes SHA-256 ``manifest_p2_data.json``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import heapq
import io
import json
import math
import os
from pathlib import Path
import re
import tarfile
import urllib.request
import zipfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SEED_DATA = 20261204
RAID_REPO = "liamdugan/raid"
RAID_REV = "865cac74188466cb0c3b7574a10204007b57a459"

TRAIN_AI_MODELS = frozenset(
    {"chatgpt", "llama-chat", "mpt-chat", "cohere-chat", "gpt2", "mpt", "cohere"}
)
OOD_AI_MODELS = frozenset({"gpt4", "mistral-chat", "gpt3", "mistral"})
ALL_DOMAINS = (
    "abstracts",
    "books",
    "news",
    "poetry",
    "recipes",
    "reddit",
    "reviews",
    "wiki",
)
NON_PARA_ATTACKS = frozenset(
    {
        "alternative_spelling",
        "article_deletion",
        "homoglyph",
        "insert_paragraphs",
        "number",
        "perplexity_misspelling",
        "synonym",
        "upper_lower",
        "whitespace",
        "zero_width_space",
    }
)

BEA_URL = "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz"
BEA_JSON_MEMBERS = [
    ("wi+locness/json/A.train.json", "A", "train", True),
    ("wi+locness/json/A.dev.json", "A", "dev", True),
    ("wi+locness/json/B.train.json", "B", "train", True),
    ("wi+locness/json/B.dev.json", "B", "dev", True),
    ("wi+locness/json/C.train.json", "C", "train", True),
    ("wi+locness/json/C.dev.json", "C", "dev", True),
    ("wi+locness/json/N.dev.json", "N", "dev", False),
]
ELLIPSE_TRAIN_URL = (
    "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main/"
    "ELLIPSE_Final_github_train.csv"
)
ELLIPSE_TEST_ZIP_URL = (
    "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main/"
    "ELLIPSE_Final_github_test.zip"
)
ELLIPSE_ZIP_PWD = b"ellipse_test"
ELLIPSE_SCORE_COLS = [
    "Overall",
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
]

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_RE = re.compile(r"[.!?]+")
_PUNCT_SET = set(".,;:!?\"'()[]{}-–—/\\")


def log(msg: str) -> None:
    print(f"[w1_data] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_u01(key: str, seed: int = SEED_DATA) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def assign_source_bucket(source_id: str, seed: int = SEED_DATA) -> str:
    """Strictly deterministic 4-way source_id partition BEFORE row selection.

    Accounts for RAID's ~13,371 unique human documents in train.csv (P0-1 fix):
      - fit:        37.5% (~5,014 unique human source_ids)
      - calib_fit:  15.0% (~2,005 unique human source_ids)
      - calib_conf: 22.5% (~3,008 unique human source_ids -> >=250 human/stratum for K in {4,6})
      - eval:       25.0% (~3,343 unique human source_ids -> n_neg >= 2,000 per primary stratum)
    """
    u = hash_u01(f"bucket:{source_id}", seed=seed)
    if u < 0.375:
        return "fit"
    if u < 0.525:
        return "calib_fit"
    if u < 0.750:
        return "calib_conf"
    return "eval"


def compute_style_features(text: str) -> Dict[str, float]:
    """Pure-Python/NumPy observable style features for SS-MCP & 1D-length MCP."""
    s = str(text or "")
    char_len = len(s)
    words = _WORD_RE.findall(s)
    word_len = len(words)
    approx_token_len = max(1, int(round(word_len * 1.33))) if word_len else 0
    lower_words = [w.lower() for w in words]
    ttr = (len(set(lower_words)) / float(word_len)) if word_len > 0 else 0.0

    sents = [seg.strip() for seg in _SENT_RE.split(s) if seg.strip()]
    if sents:
        sent_lens = np.array([len(_WORD_RE.findall(seg)) for seg in sents], dtype=np.float64)
        mean_sent_len = float(sent_lens.mean())
        std_sent_len = float(sent_lens.std(ddof=0))
    else:
        mean_sent_len = float(word_len)
        std_sent_len = 0.0

    denom = float(max(char_len, 1))
    punct_ratio = sum(1 for ch in s if ch in _PUNCT_SET) / denom
    upper_ratio = sum(1 for ch in s if ch.isupper()) / denom
    digit_ratio = sum(1 for ch in s if ch.isdigit()) / denom
    non_ascii_ratio = sum(1 for ch in s if ord(ch) > 127) / denom
    return {
        "style_char_len": float(char_len),
        "style_word_len": float(word_len),
        "style_approx_token_len": float(approx_token_len),
        "style_ttr": float(ttr),
        "style_mean_sent_len": mean_sent_len,
        "style_std_sent_len": std_sent_len,
        "style_punct_ratio": float(punct_ratio),
        "style_upper_ratio": float(upper_ratio),
        "style_digit_ratio": float(digit_ratio),
        "style_non_ascii_ratio": float(non_ascii_ratio),
    }


def attach_style_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    feats = [compute_style_features(t) for t in df[text_col].tolist()]
    feat_df = pd.DataFrame(feats, index=df.index)
    return pd.concat([df.drop(columns=[c for c in feat_df.columns if c in df.columns]), feat_df], axis=1)


class DeterministicReservoir:
    """Streaming bottom-k hash reservoir (O(log k) max-heap, deterministic)."""

    def __init__(self, capacity: int, seed: int = SEED_DATA) -> None:
        self.capacity = int(capacity)
        self.seed = int(seed)
        # Max-heap via negated priority key: (-rk, seq, row)
        self._heap: List[Tuple[float, int, Dict[str, Any]]] = []
        self._seq: int = 0

    def offer(self, item_key: str, row: Dict[str, Any]) -> None:
        if self.capacity <= 0:
            return
        rk = hash_u01(f"res:{item_key}", seed=self.seed)
        self._seq += 1
        if len(self._heap) < self.capacity:
            heapq.heappush(self._heap, (-rk, self._seq, row))
        elif rk < -self._heap[0][0]:
            heapq.heapreplace(self._heap, (-rk, self._seq, row))

    def rows(self) -> List[Dict[str, Any]]:
        ordered = sorted(self._heap, key=lambda x: -x[0])
        return [r for _, _, r in ordered]


def _pick_balanced_rows(
    pools: Dict[str, List[Dict[str, Any]]],
    target: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Round-robin sample across named strata pools up to exact target."""
    rng = np.random.default_rng(seed)
    ordered_keys = sorted(pools.keys())
    shuffled: Dict[str, List[Dict[str, Any]]] = {}
    for k in ordered_keys:
        arr = list(pools[k])
        perm = rng.permutation(len(arr)) if len(arr) > 1 else np.arange(len(arr))
        shuffled[k] = [arr[i] for i in perm]
    out: List[Dict[str, Any]] = []
    idx = {k: 0 for k in ordered_keys}
    while len(out) < target:
        progressed = False
        for k in ordered_keys:
            if len(out) >= target:
                break
            if idx[k] < len(shuffled[k]):
                out.append(shuffled[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    return out


def _iter_raid_rows(max_stream_rows: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    """Fast single-pass RAID row iterator: prefers direct train.csv chunks on Colab."""
    from huggingface_hub import hf_hub_download

    try:
        log(f"Downloading/locating {RAID_REPO} train.csv (rev={RAID_REV[:12]})...")
        csv_path = hf_hub_download(
            repo_id=RAID_REPO,
            filename="train.csv",
            repo_type="dataset",
            revision=RAID_REV,
        )
        log(f"Reading RAID train.csv in C-accelerated chunks from {csv_path}...")
        usecols = ["id", "source_id", "model", "attack", "domain", "generation"]
        seen = 0
        for chunk in pd.read_csv(
            csv_path,
            usecols=usecols,
            chunksize=200_000,
            dtype=str,
            keep_default_na=False,
        ):
            for rec in chunk.to_dict("records"):
                seen += 1
                yield rec
                if max_stream_rows is not None and seen >= max_stream_rows:
                    return
        return
    except Exception as exc:
        log(f"Direct train.csv fallback to HF streaming ({type(exc).__name__}: {exc})")

    from datasets import load_dataset

    try:
        ds = load_dataset(RAID_REPO, "raid", split="train", revision=RAID_REV, streaming=True)
    except Exception:
        ds = load_dataset(RAID_REPO, "raid", split="train", streaming=True)
    for idx, raw in enumerate(ds, start=1):
        yield raw
        if max_stream_rows is not None and idx >= max_stream_rows:
            return


def build_raid_spine(out_dir: Path, max_stream_rows: Optional[int] = None) -> Dict[str, Any]:
    """Single-pass RAID stream -> raid_p2_spine.parquet + trajectory/aug root files."""
    spine_path = out_dir / "raid_p2_spine.parquet"
    log(f"Streaming {RAID_REPO} (rev={RAID_REV[:12]}) in a single pass...")
    ds = _iter_raid_rows(max_stream_rows=max_stream_rows)

    # Reservoirs per (bucket, role, domain) to guarantee balanced multi-domain coverage
    # Oversample slightly per reservoir so exact target quota can always be met.
    reservoirs: Dict[str, DeterministicReservoir] = {}

    def get_res(name: str, cap: int) -> DeterministicReservoir:
        if name not in reservoirs:
            reservoirs[name] = DeterministicReservoir(cap, seed=SEED_DATA)
        return reservoirs[name]

    n_seen = 0
    for raw in ds:
        n_seen += 1
        if max_stream_rows is not None and n_seen > max_stream_rows:
            break
        if n_seen % 250000 == 0:
            log(f"  streamed {n_seen:,} RAID rows...")

        domain = str(raw.get("domain") or "")
        if domain not in ALL_DOMAINS:
            continue
        model = str(raw.get("model") or "")
        attack = str(raw.get("attack") or "")
        source_id = str(raw.get("source_id") or "")
        rid = str(raw.get("id") or "")
        text = str(raw.get("generation") or "")
        if not source_id or not text.strip():
            continue

        is_human = model == "human"
        is_train_ai = model in TRAIN_AI_MODELS
        is_ood_ai = model in OOD_AI_MODELS
        if not (is_human or is_train_ai or is_ood_ai):
            continue

        bucket = assign_source_bucket(source_id)
        rec = {
            "id": rid,
            "source_id": source_id,
            "bucket": bucket,
            "model": model,
            "is_ood_generator": bool(is_ood_ai),
            "attack": attack,
            "domain": domain,
            "y": 0 if is_human else 1,
            "text": text,
        }

        if bucket in ("fit", "calib_fit", "calib_conf"):
            if attack != "none":
                continue
            if not (is_human or is_train_ai):
                continue
            role = "human" if is_human else f"ai_{model}"
            cap = 3500 if bucket == "fit" else 1500
            get_res(f"{bucket}|{role}|{domain}", cap).offer(rid, rec)
        else:
            # eval bucket: clean ID, clean OOD, DIPPER paraphrase, and non-paraphrase attacks
            if attack == "none":
                if is_human:
                    get_res(f"eval|clean_human|{domain}", 1200).offer(rid, rec)
                elif is_train_ai:
                    get_res(f"eval|clean_id_ai|{domain}|{model}", 300).offer(rid, rec)
                else:
                    get_res(f"eval|clean_ood_ai|{domain}|{model}", 450).offer(rid, rec)
            elif attack == "paraphrase":
                if is_human:
                    get_res(f"eval|para_human|{domain}", 1000).offer(rid, rec)
                elif is_train_ai:
                    get_res(f"eval|para_id_ai|{domain}|{model}", 200).offer(rid, rec)
                else:
                    get_res(f"eval|para_ood_ai|{domain}|{model}", 300).offer(rid, rec)
            elif attack in NON_PARA_ATTACKS:
                if is_human:
                    get_res(f"eval|nonpara_human|{domain}|{attack}", 200).offer(rid, rec)
                elif is_train_ai:
                    get_res(f"eval|nonpara_id_ai|{domain}|{attack}", 150).offer(rid, rec)
                else:
                    get_res(f"eval|nonpara_ood_ai|{domain}|{attack}", 150).offer(rid, rec)

    log(f"Finished single-pass RAID stream ({n_seen:,} rows). Assembling exact splits...")

    def assemble_clean_bucket(
        bucket: str, ai_to_human_ratio: float, max_ai: int, seed_off: int
    ) -> List[Dict[str, Any]]:
        """Keep ALL unique clean human docs in bucket + controlled balanced AI ratio."""
        hu_pools = {
            k: v.rows() for k, v in reservoirs.items() if k.startswith(f"{bucket}|human|")
        }
        ai_pools = {
            k: v.rows() for k, v in reservoirs.items() if k.startswith(f"{bucket}|ai_")
        }
        total_hu_avail = sum(len(v) for v in hu_pools.values())
        hu_rows = _pick_balanced_rows(hu_pools, total_hu_avail, SEED_DATA + seed_off)
        ai_target = min(max_ai, int(round(len(hu_rows) * ai_to_human_ratio)))
        ai_rows = _pick_balanced_rows(ai_pools, ai_target, SEED_DATA + seed_off + 1)
        return hu_rows + ai_rows

    # Exact controlled 1:2 human:AI ratio across fit/calib_fit/calib_conf (matching clean eval prior)
    # fit: ~5,000 human + ~10,000 AI (~15,000 clean rows; class-weighted in loss)
    # calib_fit: ~2,000 human + ~4,000 AI (~6,000 rows)
    # calib_conf: ~3,000 human + ~6,000 AI (~9,000 rows -> >=250 human/stratum for K in {4,6})
    fit_rows = assemble_clean_bucket("fit", ai_to_human_ratio=2.0, max_ai=12000, seed_off=10)
    calib_fit_rows = assemble_clean_bucket("calib_fit", ai_to_human_ratio=2.0, max_ai=5000, seed_off=20)
    calib_conf_rows = assemble_clean_bucket("calib_conf", ai_to_human_ratio=2.0, max_ai=7000, seed_off=30)

    # Assemble stratified eval (~31,000-35,000 rows, guaranteeing n_neg >= 2,000 per primary stratum)
    eval_specs = [
        ("eval|clean_human|", 4000, 40),
        ("eval|clean_id_ai|", 4000, 41),
        ("eval|clean_ood_ai|", 4000, 42),
        ("eval|para_human|", 4000, 43),
        ("eval|para_id_ai|", 3500, 44),
        ("eval|para_ood_ai|", 3000, 45),
        ("eval|nonpara_human|", 4000, 46),
        ("eval|nonpara_id_ai|", 3500, 47),
        ("eval|nonpara_ood_ai|", 3500, 48),
    ]
    eval_rows: List[Dict[str, Any]] = []
    seen_eval_ids: set[str] = set()
    for prefix, tgt, soff in eval_specs:
        pools = {k: v.rows() for k, v in reservoirs.items() if k.startswith(prefix)}
        picked = _pick_balanced_rows(pools, tgt, SEED_DATA + soff)
        for r in picked:
            if r["id"] not in seen_eval_ids:
                seen_eval_ids.add(r["id"])
                eval_rows.append(r)

    all_rows = fit_rows + calib_fit_rows + calib_conf_rows + eval_rows
    df = pd.DataFrame(all_rows)
    df = attach_style_features(df, text_col="text")

    # Strict 4-way source_id disjointness assertion
    bucket_sids = {
        b: set(df.loc[df["bucket"] == b, "source_id"].unique().tolist())
        for b in ("fit", "calib_fit", "calib_conf", "eval")
    }
    buckets = list(bucket_sids.keys())
    for i in range(len(buckets)):
        for j in range(i + 1, len(buckets)):
            ov = bucket_sids[buckets[i]] & bucket_sids[buckets[j]]
            assert len(ov) == 0, f"source_id leak between {buckets[i]} and {buckets[j]}: {len(ov)}"

    df.to_parquet(spine_path, index=False)
    log(f"Wrote {spine_path} ({len(df):,} rows)")

    # Extract strictly disjoint root sets from their parent buckets
    def extract_roots(parent_df: pd.DataFrame, n_human: int, n_ai: int, seed_off: int) -> pd.DataFrame:
        clean = parent_df[parent_df["attack"] == "none"].copy()
        hu = clean[clean["y"] == 0].drop_duplicates(subset=["source_id"])
        ai = clean[clean["y"] == 1].drop_duplicates(subset=["source_id"])
        hu_pools = {d: g.to_dict("records") for d, g in hu.groupby("domain")}
        ai_pools = {d: g.to_dict("records") for d, g in ai.groupby("domain")}
        picked = _pick_balanced_rows(hu_pools, n_human, SEED_DATA + seed_off) + _pick_balanced_rows(
            ai_pools, n_ai, SEED_DATA + seed_off + 1
        )
        return pd.DataFrame(picked)

    calib_traj_df = extract_roots(df[df["bucket"] == "calib_fit"], 300, 300, 100)
    eval_traj_df = extract_roots(df[df["bucket"] == "eval"], 700, 700, 110)
    para_aug_df = extract_roots(df[df["bucket"] == "fit"], 1000, 1000, 120)

    calib_traj_path = out_dir / "calib_traj_roots.parquet"
    eval_traj_path = out_dir / "eval_traj_roots.parquet"
    para_aug_path = out_dir / "para_aug_roots.parquet"
    calib_traj_df.to_parquet(calib_traj_path, index=False)
    eval_traj_df.to_parquet(eval_traj_path, index=False)
    para_aug_df.to_parquet(para_aug_path, index=False)

    # Verify eval primary strata negative counts
    ev = df[df["bucket"] == "eval"]
    neg_counts = {
        "clean_human": int(((ev["attack"] == "none") & (ev["y"] == 0)).sum()),
        "paraphrase_human": int(((ev["attack"] == "paraphrase") & (ev["y"] == 0)).sum()),
        "non_paraphrase_human": int((ev["attack"].isin(NON_PARA_ATTACKS) & (ev["y"] == 0)).sum()),
        "native_academic_clean_human": int(
            ((ev["attack"] == "none") & (ev["y"] == 0) & ev["domain"].isin(["abstracts", "poetry"])).sum()
        ),
    }
    log(f"Eval negative counts: {neg_counts}")
    if max_stream_rows is None:
        for k in ("clean_human", "paraphrase_human", "non_paraphrase_human"):
            assert neg_counts[k] >= 2000, f"Primary eval stratum {k} has n_neg={neg_counts[k]} < 2000"

    return {
        "raid_p2_spine.parquet": {
            "rows": int(len(df)),
            "bucket_counts": {str(k): int(v) for k, v in df["bucket"].value_counts().to_dict().items()},
            "eval_neg_counts": neg_counts,
            "sha256": sha256_file(spine_path),
        },
        "calib_traj_roots.parquet": {
            "rows": int(len(calib_traj_df)),
            "sha256": sha256_file(calib_traj_path),
        },
        "eval_traj_roots.parquet": {
            "rows": int(len(eval_traj_df)),
            "sha256": sha256_file(eval_traj_path),
        },
        "para_aug_roots.parquet": {
            "rows": int(len(para_aug_df)),
            "sha256": sha256_file(para_aug_path),
        },
    }


def _apply_bea_edits(raw_text: str, edits: Sequence[Sequence[Any]]) -> Tuple[str, int]:
    """Apply BEA-2019 essay-level character edits in reverse offset order.

    Explicitly skips detection-only spans where ``replacement is None``.
    """
    skipped_null = 0
    valid_edits: List[Tuple[int, int, str]] = []
    for ed in edits:
        if len(ed) < 3:
            continue
        start, end, repl = ed[0], ed[1], ed[2]
        if repl is None:
            skipped_null += 1
            continue
        valid_edits.append((int(start), int(end), str(repl)))
    # Sort descending by (start, end) so character offsets remain exact
    valid_edits.sort(key=lambda x: (x[0], x[1]), reverse=True)
    text = raw_text
    for start, end, repl in valid_edits:
        if 0 <= start <= end <= len(text):
            text = text[:start] + repl + text[end:]
    return text, skipped_null


def _download_bytes(url: str, timeout: int = 45, retries: int = 3) -> bytes:
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PARSEC-Phase2-DataBuilder/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            log(f"Download attempt {attempt}/{retries} failed for {url}: {exc}")
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_exc}")


def build_esl_spine(out_dir: Path) -> Dict[str, Any]:
    """Build esl_p2_spine.parquet from BEA-2019 W&I+LOCNESS, ELLIPSE, and PERSUADE 2.0."""
    from datasets import load_dataset

    rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}

    # 1. BEA-2019 wi+locness_v2.1.bea19.tar.gz (essay-level JSONL)
    log(f"Downloading BEA-2019 W&I+LOCNESS from {BEA_URL}")
    bea_bytes = _download_bytes(BEA_URL)
    skipped_null_total = 0
    bea_count = 0
    with tarfile.open(fileobj=io.BytesIO(bea_bytes), mode="r:gz") as tf:
        for member_name, cefr, split_tag, emit_edited in BEA_JSON_MEMBERS:
            member = tf.getmember(member_name)
            fobj = tf.extractfile(member)
            assert fobj is not None
            for line_idx, raw_line in enumerate(fobj.read().decode("utf-8").splitlines()):
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                doc_id = str(rec.get("id", f"{cefr}_{split_tag}_{line_idx}"))
                raw_text = str(rec.get("text") or "")
                all_edits = rec.get("edits") or []
                first_annot_edits = (
                    all_edits[0][1]
                    if (all_edits and isinstance(all_edits[0], list) and len(all_edits[0]) >= 2)
                    else []
                )
                is_native = cefr == "N"
                rows.append(
                    {
                        "id": f"bea_{cefr}_{split_tag}_{doc_id}_raw",
                        "source_id": f"bea_{doc_id}",
                        "corpus": "bea_locness" if is_native else "bea_wi",
                        "esl_group": "native_locness" if is_native else f"cefr_{cefr}",
                        "is_esl": not is_native,
                        "edited": 0,
                        "y": 0,
                        "text": raw_text,
                        "proficiency_score": np.nan,
                    }
                )
                bea_count += 1
                if emit_edited:
                    edited_text, n_skip = _apply_bea_edits(raw_text, first_annot_edits)
                    skipped_null_total += n_skip
                    rows.append(
                        {
                            "id": f"bea_{cefr}_{split_tag}_{doc_id}_edited",
                            "source_id": f"bea_{doc_id}",
                            "corpus": "bea_wi",
                            "esl_group": f"cefr_{cefr}_edited",
                            "is_esl": True,
                            "edited": 1,
                            "y": 0,
                            "text": edited_text,
                            "proficiency_score": np.nan,
                        }
                    )
                    bea_count += 1
    log(f"BEA-2019 parsed: {bea_count} rows; skipped {skipped_null_total} null-replacement spans.")
    stats["bea2019"] = {"rows": bea_count, "skipped_null_replacements": skipped_null_total}

    # 2. ELLIPSE-Corpus (train CSV + encrypted test ZIP pwd=b"ellipse_test")
    log("Downloading ELLIPSE-Corpus train CSV + encrypted test ZIP...")
    tr_bytes = _download_bytes(ELLIPSE_TRAIN_URL)
    df_el_tr = pd.read_csv(io.BytesIO(tr_bytes))
    te_zip_bytes = _download_bytes(ELLIPSE_TEST_ZIP_URL)
    with zipfile.ZipFile(io.BytesIO(te_zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
        assert csv_names, "No CSV found inside ELLIPSE test zip"
        with zf.open(csv_names[0], pwd=ELLIPSE_ZIP_PWD) as cf:
            df_el_te = pd.read_csv(cf)
    df_el = pd.concat(
        [df_el_tr.assign(_split="train"), df_el_te.assign(_split="test")],
        ignore_index=True,
    )
    text_col = "full_text" if "full_text" in df_el.columns else df_el.columns[1]
    id_col = "text_id_kaggle" if "text_id_kaggle" in df_el.columns else df_el.columns[0]
    ellipse_rows = 0
    for idx_r, r in df_el.iterrows():
        txt = str(r.get(text_col) or "")
        if not txt.strip():
            continue
        rec_out: Dict[str, Any] = {
            "id": f"ellipse_{r.get('_split')}_{r.get(id_col, idx_r)}",
            "source_id": f"ellipse_{r.get(id_col, idx_r)}",
            "corpus": "ellipse",
            "esl_group": "ellipse_ell",
            "is_esl": True,
            "edited": 0,
            "y": 0,
            "text": txt,
            "proficiency_score": float(r["Overall"]) if "Overall" in r and pd.notna(r["Overall"]) else np.nan,
        }
        for scol in ELLIPSE_SCORE_COLS:
            rec_out[f"ellipse_{scol.lower()}"] = (
                float(r[scol]) if scol in r and pd.notna(r[scol]) else np.nan
            )
        rows.append(rec_out)
        ellipse_rows += 1
    log(f"ELLIPSE parsed: {ellipse_rows} essays (train={len(df_el_tr)}, test={len(df_el_te)})")
    stats["ellipse"] = {"rows": ellipse_rows, "train": int(len(df_el_tr)), "test": int(len(df_el_te))}

    # 3. PERSUADE 2.0 (nlpatunt/D_persuade_2): 4,000 native + 1,000 ELL
    log("Loading PERSUADE 2.0 (nlpatunt/D_persuade_2)...")
    ds_p = load_dataset("nlpatunt/D_persuade_2", split="train")
    df_p = ds_p.to_pandas()
    ell_col = "ell_status" if "ell_status" in df_p.columns else "ELL_status"
    txt_col = "full_text" if "full_text" in df_p.columns else "text"
    df_p = df_p[df_p[txt_col].notna()].copy()

    rng = np.random.default_rng(SEED_DATA)
    nat_df = df_p[df_p[ell_col].astype(str).str.strip() == "No"]
    ell_df = df_p[df_p[ell_col].astype(str).str.strip() == "Yes"]
    nat_idx = rng.choice(nat_df.index.to_numpy(), size=min(4000, len(nat_df)), replace=False)
    ell_idx = rng.choice(ell_df.index.to_numpy(), size=min(1000, len(ell_df)), replace=False)

    for label_tag, is_esl_flag, sub_idx in [
        ("persuade_native", False, nat_idx),
        ("persuade_ell", True, ell_idx),
    ]:
        for ridx in sub_idx:
            r = df_p.loc[ridx]
            eid = str(r.get("essay_id_comp", r.get("essay_id", ridx)))
            rows.append(
                {
                    "id": f"{label_tag}_{eid}",
                    "source_id": f"persuade_{eid}",
                    "corpus": "persuade2",
                    "esl_group": label_tag,
                    "is_esl": is_esl_flag,
                    "edited": 0,
                    "y": 0,
                    "text": str(r[txt_col]),
                    "proficiency_score": np.nan,
                }
            )
    log(f"PERSUADE 2.0 sampled: native={len(nat_idx)}, ell={len(ell_idx)}")
    stats["persuade2"] = {"native": int(len(nat_idx)), "ell": int(len(ell_idx))}

    esl_df = pd.DataFrame(rows)
    esl_df = attach_style_features(esl_df, text_col="text")
    esl_path = out_dir / "esl_p2_spine.parquet"
    esl_df.to_parquet(esl_path, index=False)
    log(f"Wrote {esl_path} ({len(esl_df):,} rows)")
    return {
        "esl_p2_spine.parquet": {
            "rows": int(len(esl_df)),
            "components": stats,
            "sha256": sha256_file(esl_path),
        }
    }


def build_mage_10k(out_dir: Path) -> Dict[str, Any]:
    """Load yaful/MAGE test/eval split -> balanced 10,000 rows (5k human + 5k AI)."""
    from datasets import load_dataset

    log("Loading yaful/MAGE...")
    ds = None
    for split_name in ("test", "validation", "train"):
        try:
            ds = load_dataset("yaful/MAGE", split=split_name)
            log(f"Loaded yaful/MAGE split={split_name} ({len(ds):,} rows)")
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Could not load any split of yaful/MAGE")

    df = ds.to_pandas()
    # In yaful/MAGE: label==1 is human, label==0 is machine (verify via 'src' column if present)
    text_col = "text" if "text" in df.columns else df.columns[0]
    if "src" in df.columns:
        is_human = df["src"].astype(str).str.lower().str.contains("human")
        df["y"] = (~is_human).astype(int)
    else:
        # Standard MAGE convention: 1=human, 0=AI -> invert to PARSEC convention 1=AI, 0=human
        df["y"] = (df["label"].astype(int) == 0).astype(int)

    rng = np.random.default_rng(SEED_DATA)
    hu = df[df["y"] == 0]
    ai = df[df["y"] == 1]
    hu_sel = hu.iloc[rng.choice(len(hu), size=min(5000, len(hu)), replace=False)]
    ai_sel = ai.iloc[rng.choice(len(ai), size=min(5000, len(ai)), replace=False)]
    out_df = pd.concat([hu_sel, ai_sel], ignore_index=True)
    out_df = pd.DataFrame(
        {
            "id": [f"mage_{i}" for i in range(len(out_df))],
            "source_id": [f"mage_src_{i}" for i in range(len(out_df))],
            "corpus": "mage",
            "domain": out_df["src"].astype(str) if "src" in out_df.columns else "mage",
            "y": out_df["y"].astype(int).to_numpy(),
            "text": out_df[text_col].astype(str).to_numpy(),
        }
    )
    out_df = attach_style_features(out_df, text_col="text")
    mage_path = out_dir / "mage_10k.parquet"
    out_df.to_parquet(mage_path, index=False)
    log(f"Wrote {mage_path} ({len(out_df):,} rows)")
    return {
        "mage_10k.parquet": {
            "rows": int(len(out_df)),
            "y1_count": int(out_df["y"].sum()),
            "y0_count": int((out_df["y"] == 0).sum()),
            "sha256": sha256_file(mage_path),
        }
    }


def build_velocity_roots(out_dir: Path) -> Dict[str, Any]:
    """Assemble vel_roots.parquet: calib_vel (2k from calib_fit) + eval_vel (6k)."""
    raid_path = out_dir / "raid_p2_spine.parquet"
    esl_path = out_dir / "esl_p2_spine.parquet"
    assert raid_path.is_file() and esl_path.is_file(), "Run raid and esl before splits."

    raid_df = pd.read_parquet(raid_path)
    esl_df = pd.read_parquet(esl_path)
    rng = np.random.default_rng(SEED_DATA + 900)

    # calib_vel: 2,000 docs strictly from calib_fit source_ids (1k human + 1k AI)
    cf = raid_df[raid_df["bucket"] == "calib_fit"]
    cf_hu = cf[cf["y"] == 0]
    cf_ai = cf[cf["y"] == 1]
    calib_vel = pd.concat(
        [
            cf_hu.iloc[rng.choice(len(cf_hu), size=min(1000, len(cf_hu)), replace=False)],
            cf_ai.iloc[rng.choice(len(cf_ai), size=min(1000, len(cf_ai)), replace=False)],
        ],
        ignore_index=True,
    )
    calib_vel_out = pd.DataFrame(
        {
            "id": calib_vel["id"],
            "source_id": calib_vel["source_id"],
            "vel_split": "calib_vel",
            "vel_stratum": "calib_clean",
            "y": calib_vel["y"].astype(int),
            "is_esl": False,
            "text": calib_vel["text"],
        }
    )

    # eval_vel (6,000 total):
    #   2k clean RAID eval (1k human + 1k AI)
    #   2k RAID eval paraphrase / placeholder slot (can be augmented/replaced with W2 k=1,2 unseen paraphrases)
    #   2k ESL raw/edited + native control
    ev = raid_df[raid_df["bucket"] == "eval"]
    ev_clean_hu = ev[(ev["attack"] == "none") & (ev["y"] == 0)]
    ev_clean_ai = ev[(ev["attack"] == "none") & (ev["y"] == 1)]
    ev_clean = pd.concat(
        [
            ev_clean_hu.iloc[rng.choice(len(ev_clean_hu), size=min(1000, len(ev_clean_hu)), replace=False)],
            ev_clean_ai.iloc[rng.choice(len(ev_clean_ai), size=min(1000, len(ev_clean_ai)), replace=False)],
        ],
        ignore_index=True,
    )
    ev_clean_out = pd.DataFrame(
        {
            "id": ev_clean["id"],
            "source_id": ev_clean["source_id"],
            "vel_split": "eval_vel",
            "vel_stratum": "eval_clean_raid",
            "y": ev_clean["y"].astype(int),
            "is_esl": False,
            "text": ev_clean["text"],
        }
    )

    ev_para_hu = ev[(ev["attack"] == "paraphrase") & (ev["y"] == 0)]
    ev_para_ai = ev[(ev["attack"] == "paraphrase") & (ev["y"] == 1)]
    ev_para = pd.concat(
        [
            ev_para_hu.iloc[rng.choice(len(ev_para_hu), size=min(1000, len(ev_para_hu)), replace=False)],
            ev_para_ai.iloc[rng.choice(len(ev_para_ai), size=min(1000, len(ev_para_ai)), replace=False)],
        ],
        ignore_index=True,
    )
    ev_para_out = pd.DataFrame(
        {
            "id": ev_para["id"],
            "source_id": ev_para["source_id"],
            "vel_split": "eval_vel",
            "vel_stratum": "eval_paraphrase",
            "y": ev_para["y"].astype(int),
            "is_esl": False,
            "text": ev_para["text"],
        }
    )

    esl_sub_esl = esl_df[esl_df["is_esl"] == True]  # noqa: E712
    esl_sub_nat = esl_df[esl_df["is_esl"] == False]  # noqa: E712
    esl_pick = pd.concat(
        [
            esl_sub_esl.iloc[rng.choice(len(esl_sub_esl), size=min(1500, len(esl_sub_esl)), replace=False)],
            esl_sub_nat.iloc[rng.choice(len(esl_sub_nat), size=min(500, len(esl_sub_nat)), replace=False)],
        ],
        ignore_index=True,
    )
    ev_esl_out = pd.DataFrame(
        {
            "id": esl_pick["id"],
            "source_id": esl_pick["source_id"],
            "vel_split": "eval_vel",
            "vel_stratum": np.where(esl_pick["is_esl"], "eval_esl", "eval_native_ctrl"),
            "y": 0,
            "is_esl": esl_pick["is_esl"].astype(bool),
            "text": esl_pick["text"],
        }
    )

    vel_df = pd.concat([calib_vel_out, ev_clean_out, ev_para_out, ev_esl_out], ignore_index=True)
    # Disjointness guard: calib_vel and eval_vel share zero source_ids
    s_cal = set(vel_df.loc[vel_df["vel_split"] == "calib_vel", "source_id"])
    s_ev = set(vel_df.loc[vel_df["vel_split"] == "eval_vel", "source_id"])
    assert len(s_cal & s_ev) == 0, "source_id leak between calib_vel and eval_vel"

    vel_path = out_dir / "vel_roots.parquet"
    vel_df.to_parquet(vel_path, index=False)
    log(f"Wrote {vel_path} ({len(vel_df):,} rows)")
    return {
        "vel_roots.parquet": {
            "rows": int(len(vel_df)),
            "by_split": {str(k): int(v) for k, v in vel_df["vel_split"].value_counts().to_dict().items()},
            "by_stratum": {str(k): int(v) for k, v in vel_df["vel_stratum"].value_counts().to_dict().items()},
            "sha256": sha256_file(vel_path),
        }
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="PARSEC Phase 2 Stage W1 Open Data Spine Builder.")
    ap.add_argument("--only", choices=["raid", "esl", "mage", "splits", "all"], default="all")
    ap.add_argument("--out-dir", default="/content/parsec_work/data")
    ap.add_argument(
        "--max-stream-rows",
        type=int,
        default=None,
        help="Optional cap on streamed RAID rows for dry testing only.",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest_p2_data.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "stage": "W1",
            "seed_data": SEED_DATA,
            "files": {},
        }

    if args.only in ("raid", "all"):
        manifest["files"].update(build_raid_spine(out_dir, max_stream_rows=args.max_stream_rows))
    if args.only in ("esl", "all"):
        manifest["files"].update(build_esl_spine(out_dir))
    if args.only in ("mage", "all"):
        manifest["files"].update(build_mage_10k(out_dir))
    if args.only in ("splits", "all"):
        manifest["files"].update(build_velocity_roots(out_dir))

    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"Updated {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
