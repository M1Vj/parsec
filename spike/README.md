# I03 spike — day-one falsifiers for PARSEC

Proves on the live `parsec` Colab session (Tesla T4) the three facts the design
depends on. All commands run from the local machine as:

    env -u HTTPS_PROXY -u HTTP_PROXY -u https_proxy -u http_proxy colab exec -s parsec -f <file> --timeout <seconds>

Without the proxy bypass the Colab CLI cannot refresh its token. Root owns the
session: never create, stop, restart, or reconfigure it.

## Files

- `p0_load_decision_head.py` — spike 1: load the smallest usable open
  Apache-2.0 decision stack (`jaredpalmer/kev-0.8b` served by the repo's own
  `kev.serve`) plus the `answerdotai/ModernBERT-base` fallback rung; return
  typed probabilities, per-example latency, peak memory. Run detached-aware:
  launch, then poll with short execs (long blocking execs drop the CLI
  connection — observed twice).
- `p0_throughput.py` — spike 2: examples/sec + CU/hr for inference and a
  short (<10 min) fine-tune on each backbone at stated batch size / seq len.
- `p0_prior_art.md` — spike 3: exact queries, returned URLs, verdict, and what
  could not be ruled out.
- `RESULTS.md` — every measured number with its measurement command, raw
  `colab exec` output, and explicit gaps.

## Session incident (2026-10-04 ~12:26 UTC)

The `parsec` session's kernel became unresponsive after a second in-kernel
ModernBERT load (probable wedge from two stacked blocking execs), then the CLI
reported the session lost (kernel 404s) and pruned its local state
(`sessions.json` is now `{}`). The VM tunnel keep-alive still returned HTTP 200
at 12:26:31 UTC, so the VM may be alive but unreachable via the pruned CLI
state. Re-attaching or recreating the session is root's call (root owns the
session and compute spending) — this lane stopped all session work at that
point and reports `blocked` with partial evidence. See RESULTS.md.
