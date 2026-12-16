#!/usr/bin/env python3
"""Strict automated verifier for PARSEC Phase 2 rendered manuscripts & README.

Checks every supplied markdown document against ``summary_p2.json`` and
publication-hygiene invariants:

  1. Zero unresolved ``{{...}}`` template tokens or ``TBD``/``TODO``/``FIXME``
     placeholders, and zero ``NaN``/``Infinity`` leaks in tables.
  2. Every reported numeric metric and Holm-Bonferroni gate verdict
     (``P2-F1``..``P2-F7``) in Phase 2 docs matches ``summary_p2.json`` within
     rounding tolerance (independent GFM table parsing + inline prose checks +
     SHA-256 provenance verification).
  3. Zero private emails, personal filesystem paths, PII, secrets/tokens, or
     proprietary telemetry strings.
  4. Zero broken GFM tables, zero unescaped ``|`` inside table cells (including
     inside inline code spans), zero corrupted ``$$`` display math blocks, and
     zero malformed inline ``$...$`` math spans.
  5. Every referenced figure, table, and relative local Markdown link exists on
     disk (and image links are non-empty files).
  6. Optional live GitHub GFM HTML verification (``--gh-markdown``): posts each
     verified Markdown doc to ``gh api /markdown -F mode=gfm --input -`` and
     audits the rendered HTML for broken tables, unrendered ``$$`` / inline math,
     or broken link/image syntax. Default runs (without ``--gh-markdown``) stay
     100% offline.

Pure Python stdlib (zero heavy ML/external dependencies). Exits 0 on 100% pass,
1 on any verification failure, and 2 on invalid CLI inputs.
"""

from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMMARY = REPO_ROOT / "results" / "phase2" / "summary_p2.json"

DEFAULT_TOL = 6e-4
MAX_MATH_RENDERERS = 600

# Phase 1 frozen headline markers that README.md must preserve verbatim
PHASE1_README_REQUIRED_SUBSTRINGS: Tuple[str, ...] = (
    "865cac74188466cb0c3b7574a10204007b57a459",
    "0.0255/0.0681/0.0043",
    "0.0140/0.0321/0.0009",
    "0.0051",
    "0.40–0.49",
    "PREREGISTRATION.md",
    "docs/RESULTS.md",
)

# Strict PII / secrets / proprietary telemetry patterns
FORBIDDEN_PRIVACY_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("email_address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("local_macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("local_linux_user_path", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("local_windows_user_path", re.compile(r"C:\\Users\\[A-Za-z0-9._-]+")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_or_api_sk_token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("colab_private_drive_url", re.compile(r"colab\.research\.google\.com/drive/[A-Za-z0-9_-]+")),
    ("gdrive_file_id_url", re.compile(r"drive\.google\.com/file/d/[A-Za-z0-9_-]+")),
    ("auth_bearer_header", re.compile(r"Authorization:\s*Bearer\s+\S+", re.IGNORECASE)),
    (
        "internal_harness_or_session_telemetry",
        re.compile(
            r"(?:/\.(?:codex|claude|gemini|t3)/|task-context/|delegated-task:|colab_lease\.py|\.omc/|\.playwright-mcp/|session_id=[A-Za-z0-9_-]{12,})",
            re.IGNORECASE,
        ),
    ),
)

PLACEHOLDER_TOKEN_RE = re.compile(r"\{\{[^{}]+\}\}")
PLACEHOLDER_WORD_RE = re.compile(r"\b(?:TBD|TODO|FIXME|XXX)\b", re.IGNORECASE)
LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
GFM_DELIM_CELL_RE = re.compile(r"^:?-{3,}:?$")
_RUN_SEED_RE = re.compile(r"^(?P<model_key>.+)_(?P<regime>clean_fit|para_aug)_s(?P<seed>\d+)$")
RAID_OOD_STRATA: Tuple[str, ...] = ("eval_clean_ood", "eval_dipper_paraphrase", "eval_non_paraphrase")
_MEAN_STD_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)\s*±\s*([+-]?[0-9]+(?:\.[0-9]+)?)$")
_LATEX_LEAK_RE = re.compile(
    r"\\(?:hat|text|alpha|beta|gamma|sigma|sum|le|ge|mid|infty|mathcal|boldsymbol|ell|rho|Delta|dots|cup|in|to|ll|Rightarrow|equiv)\b"
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _get_nested(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _strip_code_fences_with_lines(text: str) -> List[Tuple[int, str, bool]]:
    """Return list of (1-based line_no, line_text, in_fence)."""
    out: List[Tuple[int, str, bool]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        m = re.match(r"^(`{3,}|~{3,})", stripped)
        if m:
            tok = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                out.append((idx, line, True))
                continue
            elif tok[0] == fence_char and len(tok) >= fence_len and stripped[len(tok):].strip() == "":
                in_fence = False
                fence_char = ""
                fence_len = 0
                out.append((idx, line, True))
                continue
        out.append((idx, line, in_fence))
    return out


# ---------------------------------------------------------------------------
# Check 1: Placeholders
# ---------------------------------------------------------------------------

def check_placeholders(doc_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    for lineno, line, _ in _strip_code_fences_with_lines(text):
        for m in PLACEHOLDER_TOKEN_RE.finditer(line):
            errors.append(f"{doc_path.name}:{lineno}: unresolved template token {m.group(0)!r}")
        for m in PLACEHOLDER_WORD_RE.finditer(line):
            errors.append(f"{doc_path.name}:{lineno}: unresolved placeholder word {m.group(0)!r}")
    return errors


# ---------------------------------------------------------------------------
# Check 3: Privacy / PII / Secrets / Telemetry
# ---------------------------------------------------------------------------

def check_privacy_and_secrets(doc_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pat in FORBIDDEN_PRIVACY_PATTERNS:
            if pat.search(line):
                errors.append(f"{doc_path.name}:{lineno}: forbidden {label} detected")
    return errors


# ---------------------------------------------------------------------------
# Check 4: GFM Tables & Math Integrity
# ---------------------------------------------------------------------------

def _split_gfm_row(line: str) -> List[str]:
    """Split a GFM table row on unescaped ``|`` characters (outside leading/trailing pipes)."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: List[str] = []
    buf: List[str] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_and_validate_gfm_tables(doc_path: Path, text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Parse every GFM table outside code fences and return (tables, errors)."""
    errors: List[str] = []
    tables: List[Dict[str, Any]] = []
    annotated = _strip_code_fences_with_lines(text)

    i = 0
    n = len(annotated)
    while i < n:
        lineno, line, in_fence = annotated[i]
        if in_fence or not line.lstrip().startswith("|"):
            i += 1
            continue

        block: List[Tuple[int, str]] = []
        while i < n and (not annotated[i][2]) and annotated[i][1].lstrip().startswith("|"):
            block.append((annotated[i][0], annotated[i][1]))
            i += 1

        if len(block) < 2:
            errors.append(f"{doc_path.name}:{lineno}: malformed GFM table with fewer than 2 rows")
            continue

        # Check every line starts & ends with | and has no unescaped | inside inline code spans
        for rno, rline in block:
            s = rline.strip()
            if not s.endswith("|") or s.endswith(r"\|"):
                errors.append(f"{doc_path.name}:{rno}: GFM table row missing closing '|'")
            for cm in re.finditer(r"`([^`]+)`", s):
                if re.search(r"(?<!\\)\|", cm.group(1)):
                    errors.append(
                        f"{doc_path.name}:{rno}: unescaped '|' inside inline code span within GFM table cell"
                    )

        headers = _split_gfm_row(block[0][1])
        delims = _split_gfm_row(block[1][1])
        if len(delims) != len(headers):
            errors.append(
                f"{doc_path.name}:{block[1][0]}: GFM delimiter row has {len(delims)} columns, "
                f"expected {len(headers)}"
            )
            continue
        for cidx, dcell in enumerate(delims):
            if not GFM_DELIM_CELL_RE.match(dcell):
                errors.append(
                    f"{doc_path.name}:{block[1][0]}: invalid GFM delimiter cell {dcell!r} at col {cidx + 1}"
                )

        parsed_rows: List[Tuple[int, List[str]]] = []
        for rno, rline in block[2:]:
            cells = _split_gfm_row(rline)
            if len(cells) != len(headers):
                errors.append(
                    f"{doc_path.name}:{rno}: GFM row has {len(cells)} columns, expected {len(headers)} "
                    f"(likely unescaped '|' inside cell)"
                )
                continue
            for cidx, cell in enumerate(cells):
                low = cell.strip("` ").lower()
                if low in ("nan", "inf", "-inf", "infinity", "-infinity"):
                    errors.append(
                        f"{doc_path.name}:{rno}: non-finite value {cell!r} in GFM table col {cidx + 1}"
                    )
            parsed_rows.append((rno, cells))

        tables.append({
            "start_line": block[0][0],
            "headers": headers,
            "rows": parsed_rows,
        })

    return tables, errors


def check_math_blocks(doc_path: Path, text: str) -> List[str]:
    """Validate GitHub Chromium MathJax P0 rules: fenced ``math`` blocks only (no ``$$``),
    zero ``\\operatorname``, valid inline ``$...$`` / ``$`...`$``, and ``<= 600`` total math spans.
    """
    errors: List[str] = []
    lines = text.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    in_math_fence = False
    math_fence_start = -1
    math_fence_body: List[str] = []
    in_display = False
    display_start_line = -1
    math_span_count = 0

    for lineno, line in enumerate(lines, start=1):
        stripped_l = line.lstrip()
        fm = re.match(r"^(`{3,}|~{3,})(.*)$", stripped_l)
        if fm:
            tok = fm.group(1)
            info = fm.group(2).strip().lower()
            if not in_fence:
                in_fence = True
                fence_char = tok[0]
                fence_len = len(tok)
                if info == "math" or info.startswith("math "):
                    in_math_fence = True
                    math_fence_start = lineno
                    math_fence_body = []
                    if line != stripped_l:
                        errors.append(
                            f"{doc_path.name}:{lineno}: list-indented ```math fence "
                            f"(GitHub MathJax requires column-0 top-level ```math blocks)"
                        )
                continue
            elif tok[0] == fence_char and len(tok) >= fence_len and info == "":
                if in_math_fence:
                    body = "\n".join(math_fence_body).strip()
                    if not body:
                        errors.append(f"{doc_path.name}:{math_fence_start}: empty fenced ```math block")
                    else:
                        math_span_count += 1
                    in_math_fence = False
                    math_fence_start = -1
                    math_fence_body = []
                in_fence = False
                fence_char = ""
                fence_len = 0
                continue

        if in_fence:
            if in_math_fence:
                math_fence_body.append(line)
                if re.search(r"\\operatorname\b", line):
                    errors.append(
                        f"{doc_path.name}:{lineno}: forbidden '\\operatorname' macro in ```math block "
                        f"(use '\\mathrm{{...}}' for GitHub MathJax)"
                    )
            continue

        # Validate and strip GitHub GFM code-protected inline math ($`...`$) BEFORE
        # stripping regular inline code spans (`...`), so $`...`$ is never misread as $$.
        for gm in re.finditer(r"(?<!\\)\$`([^`\n]*)`\$", line):
            body = gm.group(1)
            if body.strip() == "":
                errors.append(f"{doc_path.name}:{lineno}: empty GFM inline math '$`...`$'")
            else:
                math_span_count += 1
                if re.search(r"\\operatorname\b", body):
                    errors.append(
                        f"{doc_path.name}:{lineno}: forbidden '\\operatorname' macro in inline math "
                        f"(use '\\mathrm{{...}}' for GitHub MathJax)"
                    )
        line_no_gfm_math = re.sub(r"(?<!\\)\$`[^`\n]*`\$", "", line)

        # Strip inline code spans (`...`) so code examples containing $ aren't misread
        no_code = re.sub(r"`[^`]*`", "", line_no_gfm_math)

        # Reject triple-dollar or malformed $$$ sequences
        if "$$$" in no_code:
            errors.append(f"{doc_path.name}:{lineno}: corrupted '$$$' math delimiter")
            continue

        stripped = no_code.strip()
        if stripped == "$$":
            if not in_display:
                in_display = True
                display_start_line = lineno
                errors.append(
                    f"{doc_path.name}:{lineno}: forbidden '$$' display math block "
                    f"(use fenced ```math ... ``` for GitHub Chromium MathJax)"
                )
            else:
                in_display = False
                display_start_line = -1
                math_span_count += 1
            continue

        if "$$" in no_code:
            errors.append(
                f"{doc_path.name}:{lineno}: forbidden '$$' display math delimiter "
                f"(use fenced ```math ... ``` for GitHub Chromium MathJax)"
            )
            cnt = no_code.count("$$")
            if cnt % 2 != 0:
                errors.append(f"{doc_path.name}:{lineno}: unbalanced '$$' math delimiter on line")
                continue
            if re.search(r"\$\$\s*\$\$", no_code):
                errors.append(f"{doc_path.name}:{lineno}: empty '$$$$' display math block")
                continue
            math_span_count += cnt // 2
            no_code = re.sub(r"\$\$[^$]+\$\$", "", no_code)

        if in_display:
            if re.search(r"\\operatorname\b", no_code):
                errors.append(
                    f"{doc_path.name}:{lineno}: forbidden '\\operatorname' macro "
                    f"(use '\\mathrm{{...}}' for GitHub MathJax)"
                )
            continue

        # Scan unescaped single $ delimiters
        positions = [m.start() for m in re.finditer(r"(?<!\\)\$", no_code)]
        if len(positions) % 2 != 0:
            errors.append(f"{doc_path.name}:{lineno}: unbalanced inline '$' math delimiter")
            continue
        for idx in range(0, len(positions), 2):
            start, end = positions[idx], positions[idx + 1]
            inner = no_code[start + 1 : end]
            if inner == "":
                errors.append(f"{doc_path.name}:{lineno}: empty inline math '$$' span")
            elif inner[0].isspace() or inner[-1].isspace():
                errors.append(
                    f"{doc_path.name}:{lineno}: broken GFM inline math spacing (${inner}$)"
                )
            else:
                math_span_count += 1
                if re.search(r"\\operatorname\b", inner):
                    errors.append(
                        f"{doc_path.name}:{lineno}: forbidden '\\operatorname' macro in inline math "
                        f"(use '\\mathrm{{...}}' for GitHub MathJax)"
                    )

    if in_display:
        errors.append(f"{doc_path.name}:{display_start_line}: unclosed '$$' display math block")
    if in_math_fence:
        errors.append(f"{doc_path.name}:{math_fence_start}: unclosed fenced ```math block")
    if math_span_count > MAX_MATH_RENDERERS:
        errors.append(
            f"{doc_path.name}: math_renderer budget exceeded ({math_span_count} > {MAX_MATH_RENDERERS}; "
            f"GitHub Chromium MathJax crashes above ~800 spans)"
        )

    return errors


# ---------------------------------------------------------------------------
# Check 5: Referenced Figures, Tables & Local Relative Links
# ---------------------------------------------------------------------------

def check_links_and_figures(doc_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    doc_dir = doc_path.parent
    for lineno, line, in_fence in _strip_code_fences_with_lines(text):
        if in_fence:
            continue
        no_code = re.sub(r"`[^`]*`", "", line)
        for m in LINK_RE.finditer(no_code):
            is_img = bool(m.group(1))
            raw_target = m.group(3).strip()
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            resolved = (doc_dir / path_part).resolve()
            if not resolved.exists():
                kind = "figure" if is_img else "referenced path"
                errors.append(f"{doc_path.name}:{lineno}: missing {kind} {raw_target!r} (resolved: {resolved})")
            elif is_img and resolved.is_file() and resolved.stat().st_size == 0:
                errors.append(f"{doc_path.name}:{lineno}: empty image file {raw_target!r}")
    return errors


# ---------------------------------------------------------------------------
# Check 6 (Optional): Live GitHub GFM Markdown API HTML Audit (--gh-markdown)
# ---------------------------------------------------------------------------

class _GHMarkdownHTMLParser(HTMLParser):
    """Lightweight HTML structure collector for GitHub ``/markdown`` output."""

    _TRACKED_CONTAINERS = ("table", "thead", "tbody", "math-renderer")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tables = 0
        self.inline_math = 0
        self.display_math = 0
        self.images: List[Dict[str, Optional[str]]] = []
        self.links: List[Dict[str, Optional[str]]] = []
        self.stack: List[str] = []
        self.unbalanced: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        ad = {k.lower(): v for k, v in attrs}
        if t == "table":
            self.tables += 1
        elif t == "img":
            self.images.append(ad)
        elif t == "a":
            self.links.append(ad)
        elif t == "math-renderer":
            cls = ad.get("class") or ""
            if "js-display-math" in cls:
                self.display_math += 1
            elif "js-inline-math" in cls:
                self.inline_math += 1
        if t in self._TRACKED_CONTAINERS:
            self.stack.append(t)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._TRACKED_CONTAINERS:
            if self.stack and self.stack[-1] == t:
                self.stack.pop()
            else:
                self.unbalanced.append(f"unexpected </{t}>")


def inspect_gh_markdown_html(
    doc_path: Path,
    html: str,
    expected_table_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Audit rendered GitHub GFM HTML for broken tables, math, links/images, or structure."""
    errors: List[str] = []
    if not html or not html.strip():
        errors.append(f"{doc_path.name}: [gh-markdown] empty HTML returned by GitHub /markdown API")
        return {
            "ok": False,
            "tables_rendered": 0,
            "inline_math_rendered": 0,
            "display_math_rendered": 0,
            "images_rendered": 0,
            "links_rendered": 0,
            "errors": errors,
        }

    # Remove <pre>...</pre>, <code>...</code>, and <math-renderer>...</math-renderer>
    # before scanning for leaked raw Markdown or LaTeX syntax.
    no_pre = re.sub(r"<pre\b[^>]*>.*?</pre>", "", html, flags=re.S | re.I)
    no_code = re.sub(r"<code\b[^>]*>.*?</code>", "", no_pre, flags=re.S | re.I)
    no_math = re.sub(r"<math-renderer\b[^>]*>.*?</math-renderer>", "", no_code, flags=re.S | re.I)

    # 1. Broken / unrendered pipe-table lines leaking into HTML prose
    for m in re.finditer(r"<p\b[^>]*>\s*\|[^\n<]*", no_math, flags=re.I):
        errors.append(f"{doc_path.name}: [gh-markdown] unrendered pipe-table line in <p>: {m.group(0)[:100]!r}")
    for m in re.finditer(r"<br\s*/?>\s*\|[^\n<]*", no_math, flags=re.I):
        errors.append(f"{doc_path.name}: [gh-markdown] unrendered pipe-table continuation after <br>: {m.group(0)[:100]!r}")
    for m in re.finditer(r"\|\s*:?-{3,}:?\s*\|", no_math):
        errors.append(f"{doc_path.name}: [gh-markdown] leaked GFM table delimiter {m.group(0)!r} in rendered HTML")

    # 2. Rendered <table> column consistency & broken cell backticks (unescaped '|' symptom)
    rendered_tables = re.findall(r"<table\b[^>]*>.*?</table>", html, flags=re.S | re.I)
    if expected_table_count is not None and len(rendered_tables) < expected_table_count:
        errors.append(
            f"{doc_path.name}: [gh-markdown] rendered {len(rendered_tables)} <table> element(s), "
            f"expected at least {expected_table_count} (check broken GFM table)"
        )
    for tidx, tbl in enumerate(rendered_tables, start=1):
        ths = re.findall(r"<th\b[^>]*>.*?</th>", tbl, flags=re.S | re.I)
        ncols = len(ths)
        tbody_m = re.search(r"<tbody\b[^>]*>(.*?)</tbody>", tbl, flags=re.S | re.I)
        if tbody_m:
            trs = re.findall(r"<tr\b[^>]*>(.*?)</tr>", tbody_m.group(1), flags=re.S | re.I)
            for ridx, tr in enumerate(trs, start=1):
                tds = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, flags=re.S | re.I)
                if ncols and len(tds) != ncols:
                    errors.append(
                        f"{doc_path.name}: [gh-markdown] table {tidx} row {ridx} has {len(tds)} <td> cells, expected {ncols}"
                    )
                for cidx, td in enumerate(tds, start=1):
                    td_nocode = re.sub(r"<code\b[^>]*>.*?</code>", "", td, flags=re.S | re.I)
                    if "`" in td_nocode:
                        errors.append(
                            f"{doc_path.name}: [gh-markdown] table {tidx} row {ridx} col {cidx} has stray backtick "
                            f"(likely unescaped '|' splitting inline code): {td[:80]!r}"
                        )

    # 3. Broken / unrendered $$ display math & corrupted inline math
    for m in re.finditer(r"\$\$", no_math):
        snippet = no_math[max(0, m.start() - 30) : m.end() + 30].strip()
        errors.append(f"{doc_path.name}: [gh-markdown] unrendered '$$' outside <math-renderer>: {snippet!r}")
    for m in re.finditer(r"<math-renderer\b[^>]*>(.*?)</math-renderer>", no_code, flags=re.S | re.I):
        inner_math = m.group(1)
        if "$$$" in inner_math:
            errors.append(f"{doc_path.name}: [gh-markdown] corrupted '$$$' inside <math-renderer>: {inner_math[:80]!r}")
        if re.search(r"\\operatorname\b", inner_math):
            errors.append(
                f"{doc_path.name}: [gh-markdown] forbidden '\\operatorname' inside <math-renderer> "
                f"(blocked by GitHub MathJax): {inner_math[:80]!r}"
            )
    for m in re.finditer(r"<em\b[^>]*>(.*?)</em>", no_math, flags=re.S | re.I):
        inner = m.group(1)
        if "\\" in inner or "{" in inner or "}" in inner or "$" in inner:
            errors.append(
                f"{doc_path.name}: [gh-markdown] emphasis <em> corrupted inline math: {m.group(0)[:100]!r}"
            )
    if _LATEX_LEAK_RE.search(no_math):
        leaks = sorted(set(_LATEX_LEAK_RE.findall(no_math)))[:6]
        errors.append(f"{doc_path.name}: [gh-markdown] raw LaTeX leaked outside <math-renderer>: {leaks}")
    # Detect stray $ from failed inline math (skip lone currency like "$50")
    for bm in re.finditer(r"<(?:p|li|td|th|blockquote)\b[^>]*>(.*?)</(?:p|li|td|th|blockquote)>", no_math, flags=re.S | re.I):
        body = bm.group(1)
        dollar_count = body.count("$")
        if dollar_count >= 2 or re.search(r"(?<![0-9])\$(?=[A-Za-z\\{(])", body):
            snippet = re.sub(r"\s+", " ", body).strip()[:100]
            errors.append(f"{doc_path.name}: [gh-markdown] unrendered inline math '$' in HTML block: {snippet!r}")

    # 4. Broken / unrendered Markdown link or image syntax
    for m in re.finditer(r"!?\[[^\]\n]+\]\([^)\n]+\)", no_math):
        errors.append(f"{doc_path.name}: [gh-markdown] unrendered Markdown link/image syntax: {m.group(0)[:100]!r}")
    for m in re.finditer(r"!\[[^\]\n]*\]\([^)\n<]*", no_math):
        if not re.match(r"!\[[^\]\n]+\]\([^)\n]+\)", m.group(0)):
            errors.append(f"{doc_path.name}: [gh-markdown] malformed image syntax in HTML: {m.group(0)[:100]!r}")

    # 5. HTML structure, <img> src, and <a> href checks
    parser = _GHMarkdownHTMLParser()
    parser.feed(html)
    parser.close()
    for unb in parser.unbalanced:
        errors.append(f"{doc_path.name}: [gh-markdown] malformed HTML structure ({unb})")
    for leftover_tag in parser.stack:
        errors.append(f"{doc_path.name}: [gh-markdown] unclosed <{leftover_tag}> element in rendered HTML")
    for img in parser.images:
        src = (img.get("src") or "").strip()
        if not src:
            errors.append(f"{doc_path.name}: [gh-markdown] rendered <img> missing src attribute")
        elif "{{" in src or " " in src:
            errors.append(f"{doc_path.name}: [gh-markdown] rendered <img> has invalid src {src!r}")
    for lnk in parser.links:
        href = (lnk.get("href") or "").strip()
        if not href:
            errors.append(f"{doc_path.name}: [gh-markdown] rendered <a> missing href attribute")

    total_math_renderers = parser.inline_math + parser.display_math
    if total_math_renderers > MAX_MATH_RENDERERS:
        errors.append(
            f"{doc_path.name}: [gh-markdown] rendered {total_math_renderers} <math-renderer> spans "
            f"(exceeds cap {MAX_MATH_RENDERERS})"
        )

    return {
        "ok": len(errors) == 0,
        "tables_rendered": parser.tables,
        "inline_math_rendered": parser.inline_math,
        "display_math_rendered": parser.display_math,
        "total_math_renderers": total_math_renderers,
        "images_rendered": len(parser.images),
        "links_rendered": len(parser.links),
        "errors": errors,
    }


def check_gh_markdown(
    doc_path: Path,
    text: str,
    expected_table_count: Optional[int] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Post Markdown to live GitHub GFM API via ``gh api /markdown -F mode=gfm --input -``."""
    payload = json.dumps({"text": text, "mode": "gfm"})
    cmd = ["gh", "api", "/markdown", "-F", "mode=gfm", "--input", "-"]
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        err = f"{doc_path.name}: [gh-markdown] 'gh' CLI not found on PATH"
        return {
            "ok": False,
            "tables_rendered": 0,
            "inline_math_rendered": 0,
            "display_math_rendered": 0,
            "images_rendered": 0,
            "links_rendered": 0,
            "errors": [err],
        }
    except subprocess.TimeoutExpired:
        err = f"{doc_path.name}: [gh-markdown] gh api /markdown timed out after {timeout:.0f}s"
        return {
            "ok": False,
            "tables_rendered": 0,
            "inline_math_rendered": 0,
            "display_math_rendered": 0,
            "images_rendered": 0,
            "links_rendered": 0,
            "errors": [err],
        }
    except OSError as exc:
        err = f"{doc_path.name}: [gh-markdown] failed to invoke gh CLI: {exc}"
        return {
            "ok": False,
            "tables_rendered": 0,
            "inline_math_rendered": 0,
            "display_math_rendered": 0,
            "images_rendered": 0,
            "links_rendered": 0,
            "errors": [err],
        }

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = detail[0][:200] if detail else f"exit code {proc.returncode}"
        err = f"{doc_path.name}: [gh-markdown] gh api /markdown failed (rc={proc.returncode}): {msg}"
        return {
            "ok": False,
            "tables_rendered": 0,
            "inline_math_rendered": 0,
            "display_math_rendered": 0,
            "images_rendered": 0,
            "links_rendered": 0,
            "errors": [err],
        }

    return inspect_gh_markdown_html(doc_path, proc.stdout, expected_table_count=expected_table_count)


# ---------------------------------------------------------------------------
# Check 2: Strict Numeric & Gate Verdict Verification against summary_p2.json
# ---------------------------------------------------------------------------

def _is_barred_run(run_id: str, rdata: Optional[Dict[str, Any]] = None) -> bool:
    rd = rdata or {}
    if bool(rd.get("barred_from_raid_ood_claims", False)):
        return True
    meta = rd.get("meta") or {}
    if bool(meta.get("barred_from_raid_ood_claims", False)):
        return True
    rid_l = str(run_id).lower()
    repo_l = str(meta.get("hf_repo", "")).lower()
    return ("desklib" in rid_l) or ("desklib" in repo_l)


def _classify_h4_pilot_verdict(h4: Dict[str, Any], p2_f6: Optional[Dict[str, Any]] = None) -> str:
    for src in (h4, p2_f6 or {}):
        explicit = src.get("pilot_verdict")
        if isinstance(explicit, str) and explicit.strip():
            up = explicit.strip().upper()
            if up in ("PILOT_PASS", "PILOT_KILL", "NOT_RUN"):
                return up
            if up == "KILL":
                return "PILOT_KILL"
            if up == "PASS":
                return "PILOT_PASS"
    pilot_auc = h4.get("pilot_auroc")
    if _is_finite_number(pilot_auc):
        return "PILOT_KILL" if float(pilot_auc) < 0.60 else "PILOT_PASS"
    if bool(h4.get("available", False)):
        return "PILOT_PASS"
    return "NOT_RUN"


def _parse_run_group(run_id: str, meta: Dict[str, Any]) -> Tuple[str, str, str, Optional[int]]:
    mk = str(meta.get("model_key") or "").strip()
    reg = str(meta.get("regime") or "").strip()
    seed_raw = meta.get("seed")
    seed: Optional[int] = int(seed_raw) if isinstance(seed_raw, int) and not isinstance(seed_raw, bool) else None

    m = _RUN_SEED_RE.match(run_id)
    if m:
        mk = mk or m.group("model_key")
        reg = reg or m.group("regime")
        if seed is None:
            seed = int(m.group("seed"))
    else:
        mk = mk or run_id
        reg = reg or "reference"

    group_key = f"{mk}_{reg}" if reg in ("clean_fit", "para_aug") else mk
    return group_key, mk, reg, seed


def _agg_scalar(values: Sequence[Any]) -> Optional[Dict[str, Any]]:
    finite = [float(v) for v in values if _is_finite_number(v)]
    if not finite:
        return None
    n = len(finite)
    mean_v = sum(finite) / n
    if n >= 2:
        var_v = sum((x - mean_v) ** 2 for x in finite) / (n - 1)
        std_v = math.sqrt(max(0.0, var_v))
    else:
        std_v = 0.0
    return {"n": n, "mean": mean_v, "std": std_v, "min": min(finite), "max": max(finite)}


def _compute_seed_aggregates(summary: Dict[str, Any]) -> Dict[str, Any]:
    existing = summary.get("seed_aggregates")
    if isinstance(existing, dict) and existing:
        return existing

    runs = summary.get("runs") or {}
    grouped: Dict[str, List[Tuple[str, Dict[str, Any], str, str, Optional[int]]]] = {}
    for rid, rdata in sorted(runs.items()):
        gkey, mk, reg, seed = _parse_run_group(rid, rdata.get("meta") or {})
        grouped.setdefault(gkey, []).append((rid, rdata, mk, reg, seed))

    aggregates: Dict[str, Any] = {}
    for gkey in sorted(grouped.keys()):
        members = grouped[gkey]
        mk = members[0][2]
        reg = members[0][3]
        barred = any(_is_barred_run(m[0], m[1]) for m in members)
        seeds = sorted({int(m[4]) for m in members if m[4] is not None})
        run_ids = sorted(m[0] for m in members)

        h1_agg: Dict[str, Any] = {}
        all_strata = sorted({s for _, r, _, _, _ in members for s in (r.get("h1_strata") or {}).keys()})
        for sname in all_strata:
            if barred and sname in RAID_OOD_STRATA:
                h1_agg[sname] = {"excluded_from_raid_ood_claims": True}
                continue
            entries = [r["h1_strata"][sname] for _, r, _, _, _ in members if sname in (r.get("h1_strata") or {})]
            if not entries:
                continue
            h1_agg[sname] = {
                "ece_db": _agg_scalar([e.get("ece_db") for e in entries]),
            }

        h2_entries = [r["h2_survival"] for _, r, _, _, _ in members if (r.get("h2_survival") or {}).get("available")]
        h2_agg: Optional[Dict[str, Any]] = None
        if h2_entries:
            h2_agg = {
                "dqats_ood_ece_db": _agg_scalar(
                    [_get_nested(e, "by_calibrator", "dqats", "overall_ood_traj", "ece_db") for e in h2_entries]
                ),
            }

        h3a_entries = [
            _get_nested(r, "h3_conformal", "h3a_esl_fairness")
            for _, r, _, _, _ in members
            if _get_nested(r, "h3_conformal", "h3a_esl_fairness")
        ]
        h3a_agg: Optional[Dict[str, Any]] = None
        if h3a_entries:
            ss_list = [(e.get("variants") or {}).get("ss_mcp_h3a") or {} for e in h3a_entries]
            h3a_agg = {
                "ss_mcp_worst_esl_fpr": _agg_scalar([v.get("worst_esl_fpr") for v in ss_list]),
            }

        h3b_entries = [
            _get_nested(r, "h3_conformal", "h3b_shift_coverage", "rate_100pct")
            for _, r, _, _, _ in members
            if _get_nested(r, "h3_conformal", "h3b_shift_coverage", "rate_100pct")
        ]
        h3b_agg: Optional[Dict[str, Any]] = None
        if h3b_entries:
            v100_list = [(e.get("variants") or {}).get("ss_wcp_full") or {} for e in h3b_entries]
            h3b_agg = {
                "ss_wcp_coverage_100pct": _agg_scalar([v.get("coverage") for v in v100_list]),
            }

        aggregates[gkey] = {
            "group_key": gkey,
            "model_key": mk,
            "regime": reg,
            "seeds": seeds,
            "n_seeds": len(run_ids),
            "run_ids": run_ids,
            "barred_from_raid_ood_claims": barred,
            "h1_strata": h1_agg,
            "h2_dqats": h2_agg,
            "h3a_ss_mcp": h3a_agg,
            "h3b_ss_wcp_100pct": h3b_agg,
        }
    return aggregates


def _check_mean_std_match(
    errors: List[str],
    ctx_label: str,
    cell_str: str,
    expected_rec: Any,
    tol: float,
) -> None:
    s = cell_str.strip("` ")
    if not isinstance(expected_rec, dict) or not _is_finite_number(expected_rec.get("mean")):
        if s.lower() not in ("n/a", "—", "-", "none"):
            errors.append(f"{ctx_label}: expected 'n/a' (JSON aggregate absent), got {cell_str!r}")
        return
    m = _MEAN_STD_RE.match(s)
    if not m:
        errors.append(f"{ctx_label}: expected 'mean ± std' numeric format, got {cell_str!r}")
        return
    got_mean, got_std = float(m.group(1)), float(m.group(2))
    exp_mean = float(expected_rec["mean"])
    exp_std = float(expected_rec.get("std", 0.0)) if _is_finite_number(expected_rec.get("std", 0.0)) else 0.0
    if abs(got_mean - exp_mean) > tol:
        errors.append(f"{ctx_label}.mean: value mismatch doc={got_mean:.6f} vs summary={exp_mean:.6f} (tol={tol})")
    if abs(got_std - exp_std) > tol:
        errors.append(f"{ctx_label}.std: value mismatch doc={got_std:.6f} vs summary={exp_std:.6f} (tol={tol})")

def _check_num_match(
    errors: List[str],
    ctx_label: str,
    cell_str: str,
    expected: Any,
    tol: float,
) -> None:
    s = cell_str.strip("` ")
    if not _is_finite_number(expected):
        if s.lower() not in ("n/a", "—", "-", "none"):
            errors.append(f"{ctx_label}: expected 'n/a' (JSON is null/absent), got {cell_str!r}")
        return
    try:
        actual = float(s)
    except ValueError:
        errors.append(f"{ctx_label}: expected numeric {float(expected):.4f}, got non-numeric {cell_str!r}")
        return
    exp_f = float(expected)
    if abs(actual - exp_f) > tol:
        errors.append(
            f"{ctx_label}: value mismatch doc={actual:.6f} vs summary={exp_f:.6f} (tol={tol})"
        )


def _select_primary_run(runs: Dict[str, Any], prefix: str) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    cands = [
        (rid, r)
        for rid, r in sorted(runs.items())
        if (not _is_barred_run(rid, r)) and rid.startswith(prefix)
    ]
    if not cands:
        return None, None
    clean_cands = [
        (rid, r)
        for rid, r in cands
        if str(r.get("meta", {}).get("regime", "")) == "clean_fit" or "clean_fit" in rid
    ]
    pool = clean_cands or cands
    for rid, r in pool:
        if rid.endswith("_s42") or r.get("meta", {}).get("seed") == 42:
            return rid, r
    return pool[0]


def verify_phase2_doc_numbers(
    doc_path: Path,
    text: str,
    tables: List[Dict[str, Any]],
    summary: Dict[str, Any],
    summary_sha256: str,
    tol: float,
) -> List[str]:
    errors: List[str] = []
    runs = summary.get("runs") or {}
    gates = summary.get("gates") or {}

    # 1. Verify summary SHA-256 provenance if cited
    sha_full_matches = re.findall(r"Summary SHA-256\s*\|\s*`([0-9a-f]{64})`", text)
    for found in sha_full_matches:
        if found != summary_sha256:
            errors.append(f"{doc_path.name}: Summary SHA-256 mismatch doc={found} vs file={summary_sha256}")
    sha_short_matches = re.findall(r"`sha256=([0-9a-f]{16})`", text)
    for found in sha_short_matches:
        if found != summary_sha256[:16]:
            errors.append(f"{doc_path.name}: short SHA-256 mismatch doc={found} vs file={summary_sha256[:16]}")

    # 2. Verify every parsed Phase 2 table against summary_p2.json
    found_gate_table = False
    for tbl in tables:
        hdrs = tbl["headers"]
        rows = tbl["rows"]

        # 2a. Falsification Gate Table (P2-F1 .. P2-F7)
        if hdrs[:3] == ["Gate", "Hypothesis", "Status"] and "p_raw" in hdrs and "p_holm" in hdrs:
            found_gate_table = True
            idx_gate = hdrs.index("Gate")
            idx_status = hdrs.index("Status")
            idx_praw = hdrs.index("p_raw")
            idx_pholm = hdrs.index("p_holm")
            seen_gates = set()
            for rno, cells in rows:
                gkey = cells[idx_gate].strip("*` ")
                seen_gates.add(gkey)
                if gkey not in gates:
                    errors.append(f"{doc_path.name}:{rno}: unknown gate {gkey!r} not in summary_p2.json")
                    continue
                g = gates[gkey]
                exp_status = str(g.get("status", "not_yet_run"))
                got_status = cells[idx_status].strip("*` ")
                if got_status != exp_status:
                    errors.append(
                        f"{doc_path.name}:{rno}: gate {gkey} status mismatch doc={got_status!r} vs summary={exp_status!r}"
                    )
                _check_num_match(errors, f"{doc_path.name}:{rno} {gkey}.p_raw", cells[idx_praw], g.get("p_raw"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {gkey}.p_holm", cells[idx_pholm], g.get("p_holm"), tol)
            expected_gates = {f"P2-F{i}" for i in range(1, 8)}
            missing_gates = sorted(expected_gates - seen_gates)
            if missing_gates:
                errors.append(f"{doc_path.name}:{tbl['start_line']}: gate table missing {missing_gates}")

        # 2b. Holm-Bonferroni full confirmatory table
        elif hdrs == ["Confirmatory Test", "Raw p", "Adjusted p (Holm)", "Reject"]:
            holm = summary.get("holm_bonferroni") or {}
            all_tests = _get_nested(holm, "all_confirmatory", "tests") or {}
            gf = holm.get("gate_family", holm)
            for rno, cells in rows:
                tname = cells[0].strip("` ")
                if tname in all_tests:
                    rec = all_tests[tname]
                    exp_raw, exp_adj, exp_rej = rec.get("raw_p"), rec.get("adjusted_p"), rec.get("reject")
                elif isinstance(gf, dict) and isinstance(gf.get("raw_p"), dict) and tname in gf["raw_p"]:
                    exp_raw = gf["raw_p"].get(tname)
                    exp_adj = (gf.get("adjusted_p") or {}).get(tname)
                    exp_rej = (gf.get("reject") or {}).get(tname)
                else:
                    errors.append(f"{doc_path.name}:{rno}: confirmatory test {tname!r} not found in summary_p2.json")
                    continue
                _check_num_match(errors, f"{doc_path.name}:{rno} {tname}.raw_p", cells[1], exp_raw, tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {tname}.adjusted_p", cells[2], exp_adj, tol)
                exp_rej_str = "true" if bool(exp_rej) else "false"
                if cells[3].strip("` ").lower() != exp_rej_str:
                    errors.append(
                        f"{doc_path.name}:{rno}: {tname}.reject mismatch doc={cells[3]!r} vs summary={exp_rej_str!r}"
                    )

        # 2b2. Multi-Seed Aggregated Summary Table
        elif "Model Group" in hdrs and "Clean ID ECE_db (mean ± std)" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            seed_aggs = _compute_seed_aggregates(summary)
            for rno, cells in rows:
                gkey = cells[col["Model Group"]].strip("` ")
                if gkey not in seed_aggs:
                    errors.append(f"{doc_path.name}:{rno}: unknown Model Group {gkey!r} in multi-seed table")
                    continue
                gdata = seed_aggs[gkey]
                barred = bool(gdata.get("barred_from_raid_ood_claims", False)) or ("desklib" in gkey.lower())
                h1_agg = gdata.get("h1_strata") or {}

                def _check_agg(colname: str, sname: Optional[str] = None, rec: Any = None, raid_ood: bool = False) -> None:
                    if colname not in col:
                        return
                    got = cells[col[colname]].strip("` ")
                    if barred and raid_ood:
                        if got != "BARRED":
                            errors.append(
                                f"{doc_path.name}:{rno}: barred group {gkey!r} must show 'BARRED' in {colname!r}, got {got!r}"
                            )
                        return
                    if sname is not None:
                        st_rec = h1_agg.get(sname)
                        if isinstance(st_rec, dict) and st_rec.get("excluded_from_raid_ood_claims"):
                            if got != "BARRED":
                                errors.append(
                                    f"{doc_path.name}:{rno}: barred group {gkey!r} must show 'BARRED' in {colname!r}, got {got!r}"
                                )
                            return
                        rec = st_rec.get("ece_db") if isinstance(st_rec, dict) else None
                    _check_mean_std_match(errors, f"{doc_path.name}:{rno} {gkey}.{colname}", got, rec, tol)

                _check_agg("Clean ID ECE_db (mean ± std)", sname="eval_clean_id")
                _check_agg("Clean OOD ECE_db (mean ± std)", sname="eval_clean_ood", raid_ood=True)
                _check_agg("DIPPER ECE_db (mean ± std)", sname="eval_dipper_paraphrase", raid_ood=True)
                _check_agg("MAGE ECE_db (mean ± std)", sname="mage_ood")
                _check_agg("D-QATS OOD ECE (mean ± std)", rec=_get_nested(gdata, "h2_dqats", "dqats_ood_ece_db"))
                _check_agg("SS-MCP Worst ESL FPR (mean ± std)", rec=_get_nested(gdata, "h3a_ss_mcp", "ss_mcp_worst_esl_fpr"))
                _check_agg("SS-WCP Cov 100% (mean ± std)", rec=_get_nested(gdata, "h3b_ss_wcp_100pct", "ss_wcp_coverage_100pct"))

        # 2c. Main Backbone & Calibration Table
        elif "Run ID" in hdrs and "Clean ID ECE_db" in hdrs and "DIPPER ECE_db" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            for rno, cells in rows:
                rid = cells[col["Run ID"]].strip("` ")
                if rid not in runs:
                    errors.append(f"{doc_path.name}:{rno}: unknown Run ID {rid!r} in main table")
                    continue
                rdata = runs[rid]
                barred = _is_barred_run(rid, rdata)
                st = rdata.get("h1_strata") or {}

                def _check_main(colname: str, sname: str, field: str, sub: Optional[str] = None, raid_ood: bool = False) -> None:
                    if colname not in col:
                        return
                    got = cells[col[colname]].strip("` ")
                    if barred and raid_ood:
                        if got != "BARRED":
                            errors.append(
                                f"{doc_path.name}:{rno}: barred run {rid!r} must show 'BARRED' in {colname!r}, got {got!r}"
                            )
                        return
                    exp = _get_nested(st, sname, field, sub) if sub else _get_nested(st, sname, field)
                    _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{colname}", got, exp, tol)

                _check_main("Clean ID ECE_db", "eval_clean_id", "ece_db")
                _check_main("Clean OOD ECE_db", "eval_clean_ood", "ece_db", raid_ood=True)
                _check_main("DIPPER ECE_db", "eval_dipper_paraphrase", "ece_db", raid_ood=True)
                _check_main("MAGE ECE_db", "mage_ood", "ece_db")
                _check_main("Clean ID TPR@1%", "eval_clean_id", "transferred_1pct", "tpr")
                _check_main("DIPPER TPR@1%", "eval_dipper_paraphrase", "transferred_1pct", "tpr", raid_ood=True)
                _check_main("MAGE TPR@1%", "mage_ood", "transferred_1pct", "tpr")

        # 2d. Dual Raw vs. Inference-NFKC Unicode Audit Table
        elif "Run ID" in hdrs and "Attack" in hdrs and "Raw ECE_db" in hdrs and "NFKC ECE_db" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            for rno, cells in rows:
                rid = cells[col["Run ID"]].strip("` ")
                att = cells[col["Attack"]].strip("` ")
                rec = _get_nested(runs, rid, "unicode_norm_audit", "by_attack", att)
                if not rec:
                    errors.append(f"{doc_path.name}:{rno}: unicode audit entry ({rid!r}, {att!r}) not in summary_p2.json")
                    continue
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.raw_ece", cells[col["Raw ECE_db"]], _get_nested(rec, "raw", "ece_db"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.nfkc_ece", cells[col["NFKC ECE_db"]], _get_nested(rec, "nfkc", "ece_db"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.delta_ece", cells[col["Delta ECE_db"]], _get_nested(rec, "delta_nfkc_minus_raw", "ece_db"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.raw_tpr", cells[col["Raw TPR@1%"]], _get_nested(rec, "raw", "transferred_1pct", "tpr"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.nfkc_tpr", cells[col["NFKC TPR@1%"]], _get_nested(rec, "nfkc", "transferred_1pct", "tpr"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{att}.delta_tpr", cells[col["Delta TPR@1%"]], _get_nested(rec, "delta_nfkc_minus_raw", "tpr_1pct"), tol)

        # 2e. H2 Bidirectional Multi-Dose Survival Table
        elif "Run ID" in hdrs and "Calibrator" in hdrs and "OOD ECE_db" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            for rno, cells in rows:
                rid = cells[col["Run ID"]].strip("` ")
                cname = cells[col["Calibrator"]].strip("` ")
                h2 = _get_nested(runs, rid, "h2_survival") or {}
                cd = _get_nested(h2, "by_calibrator", cname)
                if not cd:
                    errors.append(f"{doc_path.name}:{rno}: survival entry ({rid!r}, {cname!r}) not in summary_p2.json")
                    continue
                ov = cd.get("overall_ood_traj") or {}
                bk = cd.get("by_dose_k") or {}
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.ood_ece", cells[col["OOD ECE_db"]], ov.get("ece_db"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.ood_brier", cells[col["OOD Brier"]], ov.get("brier"), tol)
                for k in range(5):
                    ck = f"k{k} ECE"
                    if ck in col:
                        _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.k{k}_ece", cells[col[ck]], _get_nested(bk, f"k{k}", "ece_db"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.risk10", cells[col["Risk@1.0"]], _get_nested(ov, "transferred_1pct", "risk"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.risk08", cells[col["Risk@0.8"]], _get_nested(ov, "transferred_1pct_cov80", "risk"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.clean_ece", cells[col["Clean ECE"]], cd.get("clean_id_ece_db"), tol)
                if cname == "dqats":
                    _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{cname}.dose_rho", cells[col["Dose rho"]], h2.get("dose_transfer_spearman_rho"), tol)

        # 2f. H3a ESL Fairness Table
        elif "Run ID" in hdrs and "Variant" in hdrs and "Worst ESL FPR" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            for rno, cells in rows:
                rid = cells[col["Run ID"]].strip("` ")
                vname = cells[col["Variant"]].strip("` ")
                v = _get_nested(runs, rid, "h3_conformal", "h3a_esl_fairness", "variants", vname)
                if not v:
                    errors.append(f"{doc_path.name}:{rno}: ESL entry ({rid!r}, {vname!r}) not in summary_p2.json")
                    continue
                disp = v.get("esl_disparity") or {}
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.worst_esl_fpr", cells[col["Worst ESL FPR"]], v.get("worst_esl_fpr"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.max_min_gap", cells[col["Max-Min Gap"]], disp.get("max_min_gap"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.ref_gap", cells[col["Ref Gap"]], disp.get("ref_gap"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.esl_abstain", cells[col["ESL Abstain"]], v.get("esl_abstain_rate"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.neg_abstain", cells[col["NegCtrl Abstain"]], v.get("neg_ctrl_abstain_rate"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.neg_fpr", cells[col["NegCtrl FPR"]], v.get("neg_ctrl_fpr"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{vname}.clean_ai_tpr", cells[col["Clean AI TPR"]], v.get("clean_ai_tpr"), tol)

        # 2g. H3b Mixed-Stream Defenses Table
        elif "Run ID" in hdrs and "Stream" in hdrs and "Variant" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            missing = {"Coverage", "Abstain", "Set Size", "n_eff/n", "Weight TV Diag",
                       "Unbounded", "AURC", "Mahal AURC", "Rel AURC Gain"} - col.keys()
            if missing:
                errors.append(f"{doc_path.name}: missing H3b columns {sorted(missing)}")
                continue
            for rno, cells in rows:
                rid = cells[col["Run ID"]].strip("` ")
                skey = cells[col["Stream"]].strip("` ")
                vname = cells[col["Variant"]].strip("` ")
                sd = _get_nested(runs, rid, "h3_conformal", "h3b_shift_coverage", skey)
                v = _get_nested(sd or {}, "variants", vname)
                if not v:
                    errors.append(f"{doc_path.name}:{rno}: H3b entry ({rid!r}, {skey!r}, {vname!r}) not in summary_p2.json")
                    continue
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.cov", cells[col["Coverage"]], v.get("coverage"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.abstain", cells[col["Abstain"]], v.get("abstain_rate"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.set_size", cells[col["Set Size"]], v.get("mean_set_size"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.n_eff", cells[col["n_eff/n"]], v.get("n_eff_ratio"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.tv_bound", cells[col["Weight TV Diag"]], v.get("tv_bound"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.unbounded", cells[col["Unbounded"]], v.get("unbounded_frac"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.aurc", cells[col["AURC"]], v.get("aurc"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.mahal_aurc", cells[col["Mahal AURC"]], sd.get("mahalanobis_ood_aurc"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} {rid}.{skey}.{vname}.rel_aurc", cells[col["Rel AURC Gain"]], v.get("rel_aurc_vs_mahalanobis"), tol)

        # 2h. H4 Velocity Table
        elif "Pilot AUROC" in hdrs or "Pilot Verdict" in hdrs:
            col = {h: idx for idx, h in enumerate(hdrs)}
            missing = {"Pilot AUROC", "Pilot Verdict", "ESL FPR Base", "ESL FPR Vel",
                       "Rel ESL Cut", "Para ECE Base", "Para ECE Vel",
                       "Rel 1-Pass RAID ECE Cut", "Abs 1-Pass RAID ECE Gain"} - col.keys()
            if missing:
                errors.append(f"{doc_path.name}: missing H4 columns {sorted(missing)}")
                continue
            h4 = summary.get("h4_velocity") or {}
            exp_verdict = _classify_h4_pilot_verdict(h4, gates.get("P2-F6"))
            for rno, cells in rows:
                if "Pilot Verdict" in col:
                    got_v = cells[col["Pilot Verdict"]].strip("` ")
                    if got_v != exp_verdict:
                        errors.append(
                            f"{doc_path.name}:{rno}: h4.pilot_verdict mismatch doc={got_v!r} vs summary={exp_verdict!r}"
                        )
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.pilot_auroc", cells[col["Pilot AUROC"]], h4.get("pilot_auroc"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.esl_fpr_base", cells[col["ESL FPR Base"]], h4.get("esl_fpr_base"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.esl_fpr_vel", cells[col["ESL FPR Vel"]], h4.get("esl_fpr_vel"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.rel_esl", cells[col["Rel ESL Cut"]], h4.get("rel_esl_fpr_reduction"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.para_ece_base", cells[col["Para ECE Base"]], h4.get("para_ece_base"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.para_ece_vel", cells[col["Para ECE Vel"]], h4.get("para_ece_vel"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.rel_k2", cells[col["Rel 1-Pass RAID ECE Cut"]], h4.get("rel_k2_ece_reduction"), tol)
                _check_num_match(errors, f"{doc_path.name}:{rno} h4.abs_k2", cells[col["Abs 1-Pass RAID ECE Gain"]], h4.get("abs_k2_ece_gain"), tol)

    if not found_gate_table:
        errors.append(f"{doc_path.name}: missing required Phase 2 falsification gate table (P2-F1..P2-F7)")

    # 3. Verify inline prose gate statuses (`P2-F<k>`: `status` or `Gate P2-F<k> ... status `status``)
    for i in range(1, 8):
        gkey = f"P2-F{i}"
        if gkey not in gates:
            continue
        exp_status = str(gates[gkey].get("status", "not_yet_run"))
        for pat in (
            re.compile(rf"`{gkey}`\s*:\s*`([a-z_]+)`"),
            re.compile(rf"\*\*Gate `{gkey}`\*\*\s*\(`([a-z_]+)`"),
            re.compile(rf"\*\*Gate `{gkey}`[^:\n]*:\*\*\s*status\s+`([a-z_]+)`"),
        ):
            for m in pat.finditer(text):
                got_st = m.group(1)
                if got_st != exp_status:
                    errors.append(
                        f"{doc_path.name}: inline {gkey} status mismatch doc={got_st!r} vs summary={exp_status!r}"
                    )

    exp_h4_verdict = _classify_h4_pilot_verdict(summary.get("h4_velocity") or {}, gates.get("P2-F6"))
    for m in re.finditer(r"`pilot_verdict=([A-Z_]+)`", text):
        got_v = m.group(1)
        if got_v != exp_h4_verdict:
            errors.append(
                f"{doc_path.name}: inline h4.pilot_verdict mismatch doc={got_v!r} vs summary={exp_h4_verdict!r}"
            )

    # 4. Verify key inline prose metrics for primary ModernBERT run (catches hand-edited prose)
    _, primary_mbert = _select_primary_run(runs, "mbert_large")
    if primary_mbert is not None:
        m_st = primary_mbert.get("h1_strata") or {}
        h2 = primary_mbert.get("h2_survival") or {}
        h3a_v = _get_nested(primary_mbert, "h3_conformal", "h3a_esl_fairness", "variants") or {}
        h3b = _get_nested(primary_mbert, "h3_conformal", "h3b_shift_coverage") or {}

        inline_checks: List[Tuple[str, re.Pattern[str], Any]] = [
            (
                "primary.h2.dqats_ood_ece",
                re.compile(r"D-QATS (?:achieves (?:cross-paraphraser |overall )?OOD )?`ECE_db=([0-9.]+|n/a)`"),
                _get_nested(h2, "by_calibrator", "dqats", "overall_ood_traj", "ece_db"),
            ),
            (
                "primary.h2.rel_ece_vs_temp",
                re.compile(r"`rel_ece=([0-9.-]+|n/a)`"),
                _get_nested(gates, "P2-F3", "evidence", "rel_ece_vs_temp")
                if _get_nested(gates, "P2-F3", "evidence")
                else h2.get("rel_ece_vs_temp"),
            ),
            (
                "primary.h3b.ss_wcp_aurc_100",
                re.compile(r"`ss_wcp_full=([0-9.]+|n/a)`"),
                _get_nested(h3b, "rate_100pct", "variants", "ss_wcp_full", "aurc"),
            ),
            (
                "primary.h1.clean_id_ece",
                re.compile(r"clean ID debiased ECE is `([0-9.]+|n/a)`"),
                _get_nested(m_st, "eval_clean_id", "ece_db"),
            ),
            (
                "primary.h3a.ss_mcp_worst_esl_fpr",
                re.compile(r"`SS-MCP` yields worst-group ESL FPR `([0-9.]+|n/a)`"),
                _get_nested(h3a_v, "ss_mcp_h3a", "worst_esl_fpr"),
            ),
            (
                "primary.h3a.neg_ctrl_abstention",
                re.compile(r"negative-control abstention at `([0-9.]+|n/a)`"),
                _get_nested(h3a_v, "ss_mcp_h3a", "neg_ctrl_abstain_rate"),
            ),
        ]
        for label, pat, expected in inline_checks:
            for m in pat.finditer(text):
                _check_num_match(errors, f"{doc_path.name} inline {label}", m.group(1), expected, tol)

    return errors


def verify_readme_phase1_preservation(doc_path: Path, text: str) -> List[str]:
    errors: List[str] = []
    for needle in PHASE1_README_REQUIRED_SUBSTRINGS:
        if needle not in text:
            errors.append(f"{doc_path.name}: missing preserved Phase 1 reference/number {needle!r}")
    return errors


def _is_phase2_rendered_doc(doc_path: Path, text: str) -> bool:
    name_low = doc_path.name.lower()
    if "results_p2" in name_low or "paper_v2" in name_low:
        return True
    return "| Gate" in text and "P2-F1" in text and "summary_p2.json" in text


def verify_documents(
    summary_path: Path,
    doc_paths: Sequence[Path],
    tol: float = DEFAULT_TOL,
    gh_markdown: bool = False,
    gh_timeout: float = 30.0,
) -> Dict[str, Any]:
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary JSON not found: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"{summary_path}: top-level JSON must be an object")
    summary_sha = _file_sha256(summary_path)

    all_errors: List[str] = []
    per_doc: Dict[str, Dict[str, Any]] = {}

    for dp in doc_paths:
        if not dp.is_file():
            err = f"{dp}: document not found"
            all_errors.append(err)
            per_doc[str(dp)] = {"ok": False, "errors": [err]}
            continue

        text = dp.read_text(encoding="utf-8")
        doc_errors: List[str] = []

        doc_errors.extend(check_placeholders(dp, text))
        doc_errors.extend(check_privacy_and_secrets(dp, text))
        tables, tbl_errors = parse_and_validate_gfm_tables(dp, text)
        doc_errors.extend(tbl_errors)
        doc_errors.extend(check_math_blocks(dp, text))
        doc_errors.extend(check_links_and_figures(dp, text))

        if _is_phase2_rendered_doc(dp, text):
            doc_errors.extend(
                verify_phase2_doc_numbers(dp, text, tables, summary, summary_sha, tol=tol)
            )
        elif dp.name.lower() == "readme.md":
            doc_errors.extend(verify_readme_phase1_preservation(dp, text))

        gh_res: Optional[Dict[str, Any]] = None
        if gh_markdown:
            gh_res = check_gh_markdown(
                dp,
                text,
                expected_table_count=len(tables),
                timeout=gh_timeout,
            )
            doc_errors.extend(gh_res["errors"])

        all_errors.extend(doc_errors)
        doc_entry: Dict[str, Any] = {
            "ok": len(doc_errors) == 0,
            "tables_checked": len(tables),
            "errors": doc_errors,
        }
        if gh_res is not None:
            doc_entry["gh_markdown"] = gh_res
        per_doc[str(dp)] = doc_entry

    return {
        "ok": len(all_errors) == 0,
        "summary": str(summary_path),
        "summary_sha256": summary_sha,
        "tolerance": float(tol),
        "gh_markdown": bool(gh_markdown),
        "docs_checked": len(doc_paths),
        "error_count": len(all_errors),
        "errors": all_errors,
        "per_doc": per_doc,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="verify_paper_numbers.py",
        description="Strict automated verifier for PARSEC Phase 2 manuscripts, results, and README.",
    )
    ap.add_argument(
        "--summary",
        default=str(DEFAULT_SUMMARY),
        help=f"Path to summary_p2.json (default: {DEFAULT_SUMMARY}).",
    )
    ap.add_argument(
        "--docs",
        nargs="+",
        required=True,
        help="Markdown files to verify (e.g. docs/phase2/RESULTS_P2.md docs/phase2/paper_v2.md README.md).",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=DEFAULT_TOL,
        help=f"Absolute numeric rounding tolerance (default: {DEFAULT_TOL}).",
    )
    ap.add_argument(
        "--gh-markdown",
        action="store_true",
        help=(
            "Also post each verified Markdown file to live GitHub GFM API "
            "(`gh api /markdown -F mode=gfm --input -`) and audit rendered HTML "
            "(disabled by default so offline/CI runs never require network)."
        ),
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable verification report as JSON on stdout.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = verify_documents(
            summary_path=Path(args.summary),
            doc_paths=[Path(p) for p in args.docs],
            tol=args.tol,
            gh_markdown=args.gh_markdown,
        )
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"verify_paper_numbers: error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report["ok"]:
        gh_tag = ", gh_markdown=PASS" if report.get("gh_markdown") else ""
        print(
            f"verify_paper_numbers: PASS ({report['docs_checked']} docs verified, "
            f"summary_sha256={report['summary_sha256'][:16]}, tol={report['tolerance']}{gh_tag})"
        )
    else:
        print(
            f"verify_paper_numbers: FAIL ({report['error_count']} error(s) across {report['docs_checked']} docs):",
            file=sys.stderr,
        )
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
