"""J10 local render + falsifier check (reporting machine, no GPU).
Usage: python experiments/j10_render.py --predictions results/predictions --out results
Runs parsec-report with prereg defaults (bootstrap 2000, seed 0), re-runs to
prove byte-identical output, checks acceptance gates, evaluates F1-F5.
"""

# Historical implementation retained below for audit, not for execution.
# Fail before reading data, rendering reports, or touching shared scratch.
raise SystemExit(
    "Historical J10 renderer disabled to protect archived results and shared scratch. "
    "For descriptive reporting use parsec-report with approved inputs and a fresh "
    "output directory outside the archived results. See PARSEC issue #32."
)

import argparse, hashlib, json, subprocess, sys
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="results/predictions")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    # Render twice: second into scratch, diff for byte-identical proof.
    scratch = Path("/tmp/j10_rerun")
    if scratch.exists():
        import shutil; shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for target in [out, scratch]:
        r = subprocess.run([sys.executable, "-m", "parsec.cli",
                            "--predictions", args.predictions, "--out", str(target)],
                           capture_output=True, text=True)
        # fallback to console script if module path fails
        if r.returncode != 0 and "No module named" in (r.stderr or ""):
            r = subprocess.run(["parsec-report",
                                "--predictions", args.predictions, "--out", str(target)],
                               capture_output=True, text=True)
        print(r.stdout[-2000:] if r.stdout else "")
        print(r.stderr[-2000:] if r.stderr else "", file=sys.stderr)
        if r.returncode != 0:
            print(f"RENDER FAILED rc={r.returncode}", file=sys.stderr); return 2
    h1 = sha(out / "summary.json"); h2 = sha(scratch / "summary.json")
    t1 = sha(out / "table1.md"); t2 = sha(scratch / "table1.md")
    print(f"BYTE-IDENTICAL summary.json: {h1==h2} ({h1[:16]} vs {h2[:16]})")
    print(f"BYTE-IDENTICAL table1.md: {t1==t2} ({t1[:16]} vs {t2[:16]})")
    S = json.loads((out / "summary.json").read_text())
    cells = S.get("cells", {})
    print(f"CELLS total={len(cells)} missing={S.get('missing_cells')}")
    notrun = S.get("missing_cells") or []
    # Per-cell n / negatives / achieved FPR at 1%
    bad = []
    for key in sorted(cells):
        c = cells[key]
        n = c.get("n"); npos = c.get("n_pos"); nneg = n - npos if n is not None and npos is not None else None
        op = (c.get("op_primary") or {})
        fpr = op.get("fpr"); risk = op.get("risk")
        ci = ((c.get("ci") or {}).get("risk_at_fpr") or {})
        flag = ""
        # primary rungs full-scale gate; rung0 pilot exempt (n small, labeled)
        rung = key.split("/")[0]
        if rung in ("rung1", "rung2"):
            if not (n is not None and n >= 2000 and nneg is not None and nneg >= 1000):
                flag += " FAIL-SCALE"
            if fpr is not None and fpr == 0.0:
                flag += " FAIL-FPR0"
            if flag:
                bad.append(key)
        print(f"{key} n={n} neg={nneg} fpr01={fpr} risk01={risk} CI=[{ci.get('lo')},{ci.get('hi')}] {flag}")
    print(f"SCALE-GATE failures (rung1/rung2): {bad if bad else 'none'}")
    # Leakage: partition files are job-side; here check eval/train source disjointness is N/A.
    # Falsifiers in prereg terms (using temperature-scaled primary rung1 means where sensible):
    # F1: debiased ECE of temp-scaled head on clean data <=0.05 (mean over rung1 none seeds)
    # F2: selective risk at 1% FPR paraphrased vs clean absolute rise <=0.10
    # F3: conformal marginal coverage on held-out paraphrased data in [0.87,0.95]
    # F4: abstention degrades slower than accuracy (qualitative: risk slope vs error slope) -> report numbers, mark needs-root
    # F5: pytest exit 0 (run separately; record here if available)
    def mean(keys, field):
        vs = [cells[k][field] for k in keys if k in cells and isinstance(cells[k].get(field), (int, float))]
        return sum(vs)/len(vs) if vs else None
    import statistics
    r1_none = [k for k in cells if k.startswith("rung1/primary/none/")]
    r1_para = [k for k in cells if k.startswith("rung1/primary/paraphrase/")]
    ece_none = mean(r1_none, "ece")
    risk_none = mean(r1_none, "op_primary") if False else None
    def meanop(keys):
        vs = [cells[k]["op_primary"]["risk"] for k in keys if k in cells and isinstance((cells[k].get("op_primary") or {}).get("risk"), (int, float))]
        return sum(vs)/len(vs) if vs else None
    rk_none = meanop(r1_none); rk_para = meanop(r1_para)
    cov_para_vals = [(cells[k].get("conformal") or {}).get("coverage") for k in r1_para]
    cov_para_vals = [v for v in cov_para_vals if isinstance(v, (int, float))]
    cov_para = sum(cov_para_vals)/len(cov_para_vals) if cov_para_vals else None
    f1 = ("pass" if (ece_none is not None and ece_none <= 0.05) else "fail") if ece_none is not None else "unknown"
    rise = (rk_para - rk_none) if (rk_para is not None and rk_none is not None) else None
    f2 = ("pass" if rise is not None and abs(rise) <= 0.10 else "fail") if rise is not None else "unknown"
    f3 = ("pass" if cov_para is not None and 0.87 <= cov_para <= 0.95 else "fail") if cov_para is not None else "unknown"
    print(f"F1 temp-scaled ECE clean (rung1 none mean)={ece_none} -> {f1} (pass <=0.05)")
    print(f"F2 risk rise para-clean: {rk_none} -> {rk_para} rise={rise} -> {f2} (pass abs<=0.10)")
    print(f"F3 conformal coverage para mean={cov_para} -> {f3} (pass in [0.87,0.95])")
    print("F4 abstention-vs-accuracy slope: qualitative - see risk_coverage curves per cell (root judges pass/fail)")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], capture_output=True, text=True)
    f5 = "pass" if r.returncode == 0 else "fail"
    print(f"F5 pytest rc={r.returncode} -> {f5}")
    print((r.stdout or "")[-500:])
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
