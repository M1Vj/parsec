"""AST pure-NumPy import guard, Phase 1 preservation, P0-2 Unicode policy, and repo standards checks (Gate P2-F7)."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import yaml

import parsec

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PARSEC = REPO_ROOT / "src" / "parsec"

FORBIDDEN_IMPORTS = {
    "torch",
    "transformers",
    "sklearn",
    "scikit_learn",
    "scipy",
    "pandas",
    "datasets",
    "vllm",
    "peft",
}

ALLOWED_ROOT_IMPORTS = set(sys.stdlib_module_names) | {"numpy", "parsec"}
ALLOWED_LAZY_EXTRAS = {
    "data.py": {"yaml"},
    "report.py": {"matplotlib"},
}

FROZEN_PHASE1_FILES = [
    "PREREGISTRATION.md",
    "docs/RESULTS.md",
    "docs/prior-art.md",
    "docs/novelty-claim.md",
    "docs/conformal-boundaries.md",
    "docs/data-card.md",
    "docs/cards/dataset-card.md",
    "docs/cards/model-card.md",
    "docs/paper/paper.md",
    "configs/README.md",
    "configs/attack_matrix.yaml",
    "configs/base_corpus.yaml",
    "configs/splits.yaml",
    "experiments/compute_metrics.py",
    "experiments/j10_render.py",
    "src/parsec/report.py",
    "src/parsec/cli.py",
    "src/parsec/calibration.py",
    "src/parsec/conformal.py",
    "src/parsec/data.py",
    "src/parsec/manifest.py",
    "results/by_cell.json",
    "results/calibration_eval_manifest.json",
    "results/figures/calibration_reliability.png",
    "results/figures/selective_risk_curve.png",
    "results/kev_probs_v0.json",
    "results/kev_probs_v1.json",
    "results/kev_probs_v2.json",
    "results/kev_throughput.json",
    "results/manifest_p1.json",
    "results/mbert_probs_seed42.json",
    "results/mbert_probs_seed1337.json",
    "results/mbert_probs_seed2026.json",
    "results/mbert_throughput.json",
    "results/parsec_slice_manifest.json",
    "results/partition.json",
    "results/predictions",
    "results/summary.json",
    "results/table1.md",
]


def test_src_parsec_ast_pure_numpy_only():
    """Every module under src/parsec/ must import ONLY stdlib, numpy, or parsec (plus declared lazy extras)."""
    py_files = sorted(SRC_PARSEC.rglob("*.py"))
    assert py_files, "expected python modules under src/parsec/"
    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        # Module top-level must NEVER import anything beyond stdlib + numpy + parsec
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_ROOT_IMPORTS:
                        violations.append(f"{path.name}: top-level import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root not in ALLOWED_ROOT_IMPORTS:
                    violations.append(f"{path.name}: top-level from {node.module} import ...")
        # Nested/lazy imports may only use declared optional extras in pyproject.toml
        allowed = ALLOWED_ROOT_IMPORTS | ALLOWED_LAZY_EXTRAS.get(path.name, set())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS or root not in allowed:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS or root not in allowed:
                    violations.append(f"{path.name}: from {node.module} import ...")
    assert not violations, f"forbidden non-NumPy imports in src/parsec/: {violations}"


def test_fit_temperature_never_called_in_reporting_modules():
    """Neither Phase 1 nor Phase 2 reporting modules may ever call fit_temperature()."""
    for mod in ("report.py", "cli.py", "report_p2.py"):
        src = (SRC_PARSEC / mod).read_text(encoding="utf-8")
        assert "fit_temperature(" not in src, f"fit_temperature( found in {mod}"


def test_pyproject_keeps_pure_numpy_dependency_and_v2_script():
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dependencies = ["numpy>=1.24"]' in text
    assert 'parsec-report = "parsec.cli:main"' in text
    assert 'parsec-report-v2 = "parsec.report_p2:main"' in text


def test_package_init_preserves_version_and_p1_exports():
    assert parsec.__version__ == "0.1.0"
    for name in ("bootstrap", "calibration", "conformal", "metrics", "__version__"):
        assert name in parsec.__all__
    for name in ("calibrators", "dqats", "shift_conformal", "ss_wcp", "report_p2"):
        assert name in parsec.__all__


def test_frozen_phase1_files_have_zero_git_diff():
    """Verify via git diff against HEAD/main that no frozen Phase 1 file was mutated."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--", *FROZEN_PHASE1_FILES],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    dirty = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert not dirty, f"frozen Phase 1 files modified: {dirty}"


def test_p0_2_unicode_normalization_eval_policy_and_semantics():
    """P0-2 (arXiv:2610.00883): never normalize during training; dual raw + NFKC eval only."""
    spec_path = REPO_ROOT / "configs" / "phase2" / "phase2_spec.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    policy = spec["splits"]["unicode_normalization_policy"]
    assert policy["train_normalize"] is False
    assert set(policy["eval_dual_raw_and_nfkc_attacks"]) == {"homoglyph", "zero_width_space"}

    # Static AST + source check on w3_train_encoders.py (zero torch/ML execution on Mac)
    w3_path = REPO_ROOT / "experiments" / "phase2" / "w3_train_encoders.py"
    w3_src = w3_path.read_text(encoding="utf-8")
    tree = ast.parse(w3_src, filename=str(w3_path))

    func_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "normalize_unicode_eval" in func_names

    # Verify normalize_unicode_eval is only invoked for eval_unicode_norm, never on fit/training
    call_lines = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "normalize_unicode_eval"
    ]
    assert call_lines, "expected normalize_unicode_eval call in w3_train_encoders.py"
    lines = w3_src.splitlines()
    for lineno in call_lines:
        window = "\n".join(lines[max(0, lineno - 12) : min(len(lines), lineno + 6)])
        assert "eval_unicode_norm" in window, (
            f"normalize_unicode_eval call at line {lineno} must be scoped to eval_unicode_norm"
        )
        assert "fit_df" not in window and "train_ds" not in window

    # Functional NFKC + zero-width strip check matching P0-2 definition
    zw_re = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")

    def norm_eval(text: str) -> str:
        return zw_re.sub("", unicodedata.normalize("NFKC", str(text or "")))

    assert norm_eval("he\u200bllo\ufeff\u00ad") == "hello"
    assert norm_eval("\uff21\uff22\uff23 \ufb01le") == "ABC file"
    assert norm_eval("plain ascii text") == "plain ascii text"


def test_repo_standards_citation_license_gitignore_and_ci_workflow():
    """Verify CITATION.cff, LICENSE, .gitignore, and .github/workflows/ci.yml meet standards."""
    cit_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    cit = yaml.safe_load(cit_text)
    assert cit["cff-version"] == "1.2.0"
    assert cit["license"] == "Apache-2.0"
    assert cit["version"] == parsec.__version__
    assert "@" not in cit_text, "CITATION.cff must not contain private email addresses"

    lic_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic_text and "Version 2.0" in lic_text
    assert "@" not in lic_text

    gi_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required in (
        "src/parsec.egg-info/",
        ".venv/",
        "uv.lock",
        "results/phase2/checkpoints/",
        "results/phase2/data/",
        "results/phase2/embeddings/",
        "results/phase2/trajectories/",
    ):
        assert required in gi_text, f"{required!r} missing from .gitignore"

    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert "jobs" in ci
    assert "test-and-numpy-guard" in ci["jobs"]
    assert "phase1-frozen-guard" in ci["jobs"]
