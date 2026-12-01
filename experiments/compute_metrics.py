"""P3/P4: pre-registered metrics + bootstrap CIs + temperature + conformal.

Packet deviations from PREREGISTRATION.md (noted in docs/RESULTS.md):
- bootstrap: 1000 resamples, seed 4242 (prereg: 2000, seed 0).
- group split seed 1337 (splits.yaml names no numeric seed; prereg table says 7
  for data splits and 11 for conformal cal/test — packet P3 fixes 1337).
Runs on eval split only; thresholds/temperature/conformal-tau from calib.
Writes results/summary.json + results/by_cell.json.
"""

# This historical replay must not emit misleading contrast intervals or
# overwrite tracked summaries until its pairing provenance is established.
raise SystemExit(
    "Legacy PARSEC replay is disabled: interval provenance is unresolved "
    "(https://github.com/M1Vj/parsec/issues/28). "
    "For current reporting, use parsec-report with an explicit output directory."
)

import json
import sys
sys.path.insert(0, "src")
import numpy as np
from parsec import metrics as M
from parsec import calibration as C
from parsec import conformal as CF
from parsec import bootstrap as B

N_RESAMPLES, BOOT_SEED = 1000, 4242
ATTACKS = ["none", "synonym", "paraphrase", "homoglyph", "number"]
RUNS = [("mbert", f"results/mbert_probs_seed{s}.json", f"seed{s}") for s in (42, 1337, 2026)]
RUNS += [("kev", f"results/kev_probs_{v}.json", v) for v in ("v0", "v1", "v2")]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ci(metric, y, p, **kw):
    try:
        return B.bootstrap_ci_metric(np.asarray(y), np.asarray(p), metric,
                                     n_resamples=N_RESAMPLES, seed=BOOT_SEED, **kw)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def paired_diff_ci(stat_fn, y0, p0, y1, p1, n_resamples=1000, seed=4242):
    rng = np.random.default_rng(seed)
    y0, p0, y1, p1 = map(lambda a: np.asarray(a), (y0, p0, y1, p1))
    d0 = stat_fn(y0, p0)
    diffs = []
    for _ in range(n_resamples):
        try:
            a = stat_fn(y0[rng.integers(0, len(y0), len(y0))],
                        p0[rng.integers(0, len(y0), len(y0))])
            b = stat_fn(y1[rng.integers(0, len(y1), len(y1))],
                        p1[rng.integers(0, len(y1), len(y1))])
            diffs.append(a - b)
        except Exception:
            pass
    diffs = np.array(diffs)
    return {"diff": float(d0 - stat_fn(y1, p1)),
            "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)),
            "n_resamples": len(diffs)}


def twocol(p):
    p = np.asarray(p, float)
    return np.stack([1 - p, p], axis=1)


by_cell, summary = {}, []
for rung, path, rep in RUNS:
    rows = json.load(open(path))
    cal = [r for r in rows if r["split"] == "calib"]
    ev = [r for r in rows if r["split"] == "eval"]
    yc = np.array([r["y"] for r in cal])
    pc = np.array([r["p"] for r in cal])
    # temperature on calib-implied logits
    tfit = C.fit_temperature(logit(pc), yc)
    T = tfit["temperature"]
    for subset, yv, pv in [("eval-all", np.array([r["y"] for r in ev]), np.array([r["p"] for r in ev]))] + \
            [(f"eval-{a}", np.array([r["y"] for r in ev if r["attack"] == a]),
              np.array([r["p"] for r in ev if r["attack"] == a])) for a in ATTACKS]:
        p_raw, p_cal = pv, C.sigmoid(logit(pv) / T)
        for tag, pp in (("raw", p_raw), ("tscaled", p_cal)):
            key = f"{rung}/{rep}/{subset}/{tag}"
            ece = M.expected_calibration_error(yv, pp)
            br = M.brier_score(yv, pp)
            dec = M.brier_decomposition(yv, pp)
            s1 = M.selective_risk_coverage(yv, pp, target_fpr=0.01)
            s5 = M.selective_risk_coverage(yv, pp, target_fpr=0.05)
            curve = M.coverage_accuracy_curve(yv, pp, target_fpr=0.01,
                                              coverages=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            cell = {
                "rung": rung, "rep": rep, "subset": subset, "probs": tag, "n": int(len(yv)),
                "ece_debiased": ece, "brier": br, "brier_decomp": dec,
                "sel_fpr01": s1, "sel_fpr05": s5, "risk_coverage": curve,
                "auroc": M.auroc(yv, pp), "auprc": M.average_precision(yv, pp),
                "ci_ece": ci("ece", yv, pp), "ci_brier": ci("brier", yv, pp),
                "ci_risk01": ci("risk_at_fpr", yv, pp, target_fpr=0.01),
                "ci_tpr01": ci("tpr_at_fpr", yv, pp, target_fpr=0.01),
                "ci_auroc": ci("auroc", yv, pp),
            }
            by_cell[key] = cell
    # conformal from calib (raw probs), evaluated on eval
    tau = CF.split_conformal_threshold(CF.nonconformity_scores(twocol(pc), yc), alpha=0.1)
    ye = np.array([r["y"] for r in ev])
    pe = np.array([r["p"] for r in ev])
    sets = CF.prediction_sets(twocol(pe), tau)
    # Match the reporting plane's explicit JSON-safe unbounded sentinel.
    conf = {"tau": None if np.isposinf(tau) else tau,
            **({"tau_unbounded": True} if np.isposinf(tau) else {}),
            "marginal_coverage": CF.marginal_coverage(sets, ye),
            "mean_set_size": CF.mean_set_size(sets),
            "abstention_rate": float(CF.abstain_from_sets(sets).mean())}
    # §4 tests on tscaled eval-all
    mall = by_cell[f"{rung}/{rep}/eval-all/tscaled"]
    yn = np.array([r["y"] for r in ev if r["attack"] == "none"])
    pn_raw = np.array([r["p"] for r in ev if r["attack"] == "none"])
    yp = np.array([r["y"] for r in ev if r["attack"] == "paraphrase"])
    pp_ = np.array([r["p"] for r in ev if r["attack"] == "paraphrase"])
    pn = C.sigmoid(logit(pn_raw) / T)
    ppc = C.sigmoid(logit(pp_) / T)
    deg_risk = paired_diff_ci(
        lambda y, p: M.selective_risk_coverage(y, p, target_fpr=0.01)["risk"], yn, pn, yp, ppc)
    deg_tpr = paired_diff_ci(
        lambda y, p: M.selective_risk_coverage(y, p, target_fpr=0.01)["tpr"], yn, pn, yp, ppc)
    r08 = M.selective_risk_coverage(ye, C.sigmoid(logit(pe) / T), target_fpr=0.01, coverage=0.8)
    r10 = M.selective_risk_coverage(ye, C.sigmoid(logit(pe) / T), target_fpr=0.01, coverage=1.0)
    summary.append({
        "rung": rung, "rep": rep, "n_calib": len(yc), "n_eval": len(ye),
        "temperature": tfit, "conformal": conf,
        "eval_all_tscaled": {k: mall[k] for k in
            ("n", "ece_debiased", "brier", "auroc", "auprc")},
        "sel_fpr01": mall["sel_fpr01"], "sel_fpr05": mall["sel_fpr05"],
        "risk_coverage": mall["risk_coverage"],
        "ci_ece": mall["ci_ece"], "ci_brier": mall["ci_brier"],
        "ci_risk01": mall["ci_risk01"], "ci_tpr01": mall["ci_tpr01"],
        "test_paraphrase_degradation_risk": deg_risk,
        "test_paraphrase_degradation_tpr": deg_tpr,
        "abstention_value": {"risk_cov08": r08["risk"], "risk_cov10": r10["risk"],
                             "diff": r10["risk"] - r08["risk"]},
    })
    print(f"{rung}/{rep}: T={T:.3f} ece={mall['ece_debiased']:.4f} "
          f"brier={mall['brier']:.4f} risk01={mall['sel_fpr01']['risk']:.4f} "
          f"cov={conf['marginal_coverage']:.3f} abst={conf['abstention_rate']:.3f}", flush=True)

json.dump(summary, open("results/summary.json", "w"), indent=1, default=str)
json.dump(by_cell, open("results/by_cell.json", "w"), indent=1, default=str)
print("WROTE summary", len(summary), "cells", len(by_cell))
