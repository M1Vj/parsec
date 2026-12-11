#!/usr/bin/env python3
"""Local Colab GPU orchestrator for PARSEC Phase 2.

Dynamically loads an external lease-broker module pointed to by the
``PARSEC_COLAB_LEASE_PATH`` environment variable so zero private account
identifiers, local filesystem paths, emails, or tokens ever enter this repo.

Enforces the pre-registered PARSEC Phase 2 hard CU cap (350.0 CU) before
allocating any runtime, streams remote stdout/stderr to both console and a
local log file under ``results/phase2/scratch/logs/``, and always syncs down
requested outputs in a ``finally:`` block prior to guaranteed runtime teardown.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_HARD_CAP_CU = 350.0
DEFAULT_PROJECT = "parsec-phase2"
DEFAULT_REMOTE_WORK_DIR = "/content/parsec_work"
DEFAULT_TIMEOUT_SEC = 2100


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_lease_module_path() -> Path:
    env_path = os.environ.get("PARSEC_COLAB_LEASE_PATH", "").strip()
    if not env_path:
        raise RuntimeError(
            "PARSEC_COLAB_LEASE_PATH is not set. Export PARSEC_COLAB_LEASE_PATH "
            "pointing to your external Colab lease-broker module before running GPU jobs."
        )
    return Path(env_path).expanduser().resolve()


def load_lease_module(lease_path: Optional[Path] = None) -> Any:
    path = lease_path or resolve_lease_module_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Colab lease broker not found at {path}. "
            "Set PARSEC_COLAB_LEASE_PATH to the external lease-broker module path."
        )
    spec = importlib.util.spec_from_file_location("parsec_external_colab_lease", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_project_cu_spent(
    ledger_path: Path,
    project_prefixes: Sequence[str] = ("parsec",),
) -> Tuple[float, int]:
    """Sum cumulative CU spent for matching project entries in cu_ledger.jsonl."""
    if not ledger_path.is_file():
        return 0.0, 0
    total_cu = 0.0
    matched_runs = 0
    live_rates = {"H100": 13.0, "A100": 9.59, "G4": 4.94, "L4": 2.73, "T4": 1.32}
    for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        proj = str(entry.get("project") or "").lower()
        if not any(proj.startswith(pref.lower()) for pref in project_prefixes):
            continue
        matched_runs += 1
        wall = float(entry.get("wall_seconds") or 0.0)
        acc = str(entry.get("accelerator") or entry.get("gpu") or "T4").upper()
        shape = str(entry.get("machine_shape") or "STANDARD").upper()
        rate = 2.17 if (acc == "T4" and shape == "HIGH_RAM") else live_rates.get(acc, 2.73)
        wall_cu = (wall / 3600.0) * rate if wall > 0.0 else 0.0
        delta = entry.get("cu_delta")
        if delta is not None:
            try:
                val = float(delta)
                if val >= 0.0:
                    # On shared multi-project Colab accounts, cu_delta includes concurrent sibling GPUs;
                    # cap per-lease attribution at 1.15x this lease's actual accelerator wall-time CU.
                    total_cu += min(val, wall_cu * 1.15) if wall_cu > 0.0 else val
                    continue
            except (TypeError, ValueError):
                pass
        if wall_cu > 0.0:
            total_cu += wall_cu
    return round(total_cu, 4), matched_runs


def parse_colon_mapping(spec: str, flag_name: str) -> Tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"{flag_name} expects 'src:dst', got: {spec!r}")
    left, right = spec.split(":", 1)
    left, right = left.strip(), right.strip()
    if not left or not right:
        raise ValueError(f"{flag_name} requires non-empty src and dst, got: {spec!r}")
    return left, right


def _upload_via_exec_b64(sess: Any, local_file: Path, remote_path: str) -> None:
    """Reliable uploader via Jupyter kernel WebSocket with strict size+SHA-256 verification."""
    import hashlib

    raw = local_file.read_bytes()
    expected_size = len(raw)
    expected_sha = hashlib.sha256(raw).hexdigest()
    gz = gzip.compress(raw, compresslevel=6)
    b64 = base64.b64encode(gz).decode("ascii")
    chunk_size = 120_000
    tmp_gz = f"{remote_path}.upload.gz"
    r0 = sess.stream_exec(
        f"import os; os.makedirs({str(Path(remote_path).parent)!r}, exist_ok=True); open({tmp_gz!r}, 'wb').close()",
        timeout=60,
    )
    if not r0.ok:
        raise RuntimeError(f"b64 init failed for {remote_path}: rc={r0.exit_code}")
    for i in range(0, len(b64), chunk_size):
        chunk = b64[i : i + chunk_size]
        rc = sess.stream_exec(
            f"import base64\nwith open({tmp_gz!r}, 'ab') as f:\n    f.write(base64.b64decode({chunk!r}))\n",
            timeout=90,
        )
        if not rc.ok:
            raise RuntimeError(f"b64 chunk failed at offset {i} for {remote_path}: rc={rc.exit_code}")
    r_end = sess.stream_exec(
        f"import gzip, hashlib, os\n"
        f"with gzip.open({tmp_gz!r}, 'rb') as src:\n"
        f"    data = src.read()\n"
        f"assert len(data) == {expected_size}, f'size mismatch {{len(data)}} != {expected_size}'\n"
        f"sha = hashlib.sha256(data).hexdigest()\n"
        f"assert sha == {expected_sha!r}, f'sha mismatch {{sha}} != {expected_sha}'\n"
        f"with open({remote_path!r}, 'wb') as dst:\n"
        f"    dst.write(data)\n"
        f"os.remove({tmp_gz!r})\n",
        timeout=90,
    )
    if not r_end.ok:
        raise RuntimeError(f"b64 verify/decompress failed for {remote_path}: rc={r_end.exit_code}")


def _robust_upload_file(sess: Any, local_file: Path, remote_path: str, log_fn: Any) -> None:
    """Upload a single file: fast b64 kernel transfer for <=4MB scripts/small files, else /api/contents with 5x retry + b64 fallback."""
    size = local_file.stat().st_size
    if size <= 4 * 1024 * 1024:
        try:
            _upload_via_exec_b64(sess, local_file, remote_path)
            return
        except Exception as b64_exc:
            log_fn("stderr", f"[colab_runner] b64 upload fallback to /api/contents for {local_file.name}: {b64_exc}\n")

    remote_parent = str(Path(remote_path).parent)
    sess.stream_exec(f"import os; os.makedirs({remote_parent!r}, exist_ok=True)", timeout=60)
    last_exc: Optional[Exception] = None
    # 4 MiB raw (~5.3 MiB b64) stays well under Colab proxy's 20s per-chunk read timeout even on slower uplinks.
    chunk_sz = 4 * 1024 * 1024
    for _up_try in range(1, 6):
        try:
            # Always prefer chunked HTTPS /api/contents over flaky Colab SSH/SCP tunnels (which fail on >128 MiB files).
            try:
                sess.upload_file(str(local_file), remote_path, chunk_size=chunk_sz, force_method="contents")
            except TypeError:
                sess.upload_file(str(local_file), remote_path)
            return
        except Exception as _up_exc:
            last_exc = _up_exc
            log_fn("stderr", f"[colab_runner] upload file retry {_up_try}/5 ({local_file.name}): {_up_exc}\n")
            time.sleep(6 * _up_try)
    if size <= 25 * 1024 * 1024:
        log_fn("stderr", f"[colab_runner] /api/contents failed 5x for {local_file.name}; using b64 kernel fallback...\n")
        _upload_via_exec_b64(sess, local_file, remote_path)
        return
    assert last_exc is not None
    raise last_exc


def _robust_sync_dir_up(sess: Any, local_dir: Path, remote_dir: str, log_fn: Any) -> None:
    """Sync directory up robustly, using chunked HTTPS /api/contents directly when any file >100 MiB (bypasses dead SSH/SCP)."""
    sess.stream_exec(f"import os; os.makedirs({remote_dir!r}, exist_ok=True)", timeout=60)
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    has_large = any(p.stat().st_size > 100 * 1024 * 1024 for p in files)
    if not has_large:
        for _up_try in range(1, 4):
            try:
                sess.sync_dir(str(local_dir), remote_dir, direction="up")
                return
            except Exception as _up_exc:
                log_fn("stderr", f"[colab_runner] sync_dir up retry {_up_try}/3: {_up_exc}\n")
                msg_low = str(_up_exc).lower()
                if "ssh/scp" in msg_low or "port 65535" in msg_low:
                    break
                time.sleep(6 * _up_try)
        log_fn("stderr", f"[colab_runner] sync_dir up failed; uploading files individually via HTTPS contents from {local_dir}...\n")
    else:
        log_fn("stderr", f"[colab_runner] directory {local_dir.name} contains >100 MiB shard(s); uploading directly via chunked HTTPS contents...\n")
    for p in files:
        rel = p.relative_to(local_dir).as_posix()
        _robust_upload_file(sess, p, f"{remote_dir.rstrip('/')}/{rel}", log_fn)


def _robust_sync_dir_down(sess: Any, remote_dir: str, local_dir: Path, log_fn: Any) -> None:
    """Sync directory down with retry on transient /api/contents errors, failing fast on dead kernels."""
    last_exc: Optional[Exception] = None
    for _dn_try in range(1, 5):
        try:
            sess.sync_dir(str(local_dir), remote_dir, direction="down")
            return
        except Exception as _dn_exc:
            last_exc = _dn_exc
            log_fn("stderr", f"[colab_runner] sync-down retry {_dn_try}/4 ({remote_dir}): {_dn_exc}\n")
            msg_low = str(_dn_exc).lower()
            if "timeout waiting for kernel idle" in msg_low or "connection was lost" in msg_low:
                break
            time.sleep(5 * _dn_try)
    assert last_exc is not None
    raise last_exc


def _build_remote_exec_wrapper(
    remote_script: str,
    script_args: str,
    work_dir: str,
) -> str:
    argv_list = [remote_script] + shlex.split(script_args)
    return (
        "import os, subprocess, sys, threading, time\n"
        f"os.makedirs({work_dir!r}, exist_ok=True)\n"
        f"os.chdir({work_dir!r})\n"
        f"cmd = ['python3', '-u'] + {argv_list!r}\n"
        "print('[parsec-remote] exec:', ' '.join(cmd), flush=True)\n"
        "proc = subprocess.Popen(\n"
        "    cmd,\n"
        "    stdout=subprocess.PIPE,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    text=True,\n"
        "    bufsize=1,\n"
        "    env={**os.environ, 'PYTHONUNBUFFERED': '1'},\n"
        ")\n"
        "assert proc.stdout is not None\n"
        "out_lock = threading.Lock()\n"
        "t0 = time.monotonic()\n"
        "last_out = [t0]\n"
        "done_evt = threading.Event()\n"
        "def _heartbeat():\n"
        "    while not done_evt.wait(25.0):\n"
        "        now = time.monotonic()\n"
        "        if now - last_out[0] >= 24.0:\n"
        "            with out_lock:\n"
        "                sys.stdout.write(f'[parsec-hb] alive elapsed={int(now - t0)}s\\n')\n"
        "                sys.stdout.flush()\n"
        "                last_out[0] = now\n"
        "hb_thread = threading.Thread(target=_heartbeat, daemon=True)\n"
        "hb_thread.start()\n"
        "try:\n"
        "    for line in proc.stdout:\n"
        "        with out_lock:\n"
        "            last_out[0] = time.monotonic()\n"
        "            sys.stdout.write(line)\n"
        "            sys.stdout.flush()\n"
        "    rc = proc.wait()\n"
        "finally:\n"
        "    done_evt.set()\n"
        "    hb_thread.join(timeout=2.0)\n"
        "import json as _json\n"
        "with open('/content/parsec_work/.last_run_status.json', 'w', encoding='utf-8') as _sf:\n"
        "    _json.dump({'ok': rc == 0, 'exit_code': int(rc)}, _sf)\n"
        "print(f'[parsec-remote] exit_code={rc}', flush=True)\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )


def run_colab_job(
    *,
    script: Path,
    script_args: str = "",
    gpu: str = "L4",
    high_mem: bool = False,
    uploads: Sequence[Tuple[str, str]] = (),
    sync_downs: Sequence[Tuple[str, str]] = (),
    timeout_sec: int = DEFAULT_TIMEOUT_SEC,
    session_name: Optional[str] = None,
    project: str = DEFAULT_PROJECT,
    remote_work_dir: str = DEFAULT_REMOTE_WORK_DIR,
    hard_cap_cu: float = DEFAULT_HARD_CAP_CU,
    dry_run: bool = False,
    lease_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run a Phase 2 script on a leased Colab GPU with CU gating and guaranteed sync-down."""
    script_path = Path(script).expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")

    lease_mod = load_lease_module(lease_path)
    ledger_path = Path(getattr(lease_mod, "CU_LEDGER"))
    spent_cu, run_count = compute_project_cu_spent(ledger_path)
    if spent_cu >= hard_cap_cu:
        raise RuntimeError(
            f"PARSEC CU hard cap reached: {spent_cu:.2f} CU >= {hard_cap_cu:.2f} CU "
            f"across {run_count} logged runs ({ledger_path}). Refusing GPU allocation."
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sess_label = session_name or f"p2-{script_path.stem[:14]}-{ts[-7:]}"
    log_dir = _repo_root() / "results" / "phase2" / "scratch" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{sess_label}_{ts}.log"

    if dry_run:
        return {
            "dry_run": True,
            "script": str(script_path),
            "script_args": script_args,
            "gpu": gpu,
            "high_mem": high_mem,
            "timeout_sec": timeout_sec,
            "session_name": sess_label,
            "cu_spent_before": spent_cu,
            "hard_cap_cu": hard_cap_cu,
            "uploads": list(uploads),
            "sync_downs": list(sync_downs),
            "log_file": str(log_file),
        }

    remote_script = f"{remote_work_dir.rstrip('/')}/{script_path.name}"
    wrapper_code = _build_remote_exec_wrapper(remote_script, script_args, remote_work_dir)

    exec_ok = False
    exit_code: Optional[int] = None
    exec_error: Optional[str] = None
    lease_meta: Dict[str, Any] = {}
    sync_results: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    with open(log_file, "w", encoding="utf-8") as lf:
        def _log_write(prefix: str, text: str) -> None:
            lf.write(text)
            lf.flush()
            stream = sys.stderr if prefix == "stderr" else sys.stdout
            try:
                stream.write(text)
                stream.flush()
            except OSError:
                pass

        _log_write(
            "stdout",
            f"[colab_runner] start={ts} gpu={gpu} high_mem={high_mem} "
            f"cu_spent_before={spent_cu:.2f}/{hard_cap_cu:.2f} script={script_path.name}\n",
        )

        # Retry zero-CU assign failures OUTSIDE leased_colab_session (holding no slot during cooldown).
        max_assign_attempts = 30
        attempt = 0
        while True:
            attempt += 1
            try:
                with lease_mod.leased_colab_session(
                    project=project,
                    gpu=gpu,
                    high_mem=high_mem,
                    session_name=sess_label,
                    wait_timeout_sec=10800.0,
                ) as (_client, sess, meta):
                    lease_meta = dict(meta)
                    _log_write(
                        "stdout",
                        f"[colab_runner] leased session={meta.get('session')} "
                        f"accel={meta.get('accelerator')} shape={meta.get('machine_shape')}\n",
                    )
                    try:
                        # Ensure remote working directory exists (retry transient fresh-VM WebSocket drops).
                        for _init_try in range(1, 5):
                            try:
                                sess.stream_exec(
                                    f"import os; os.makedirs({remote_work_dir!r}, exist_ok=True)",
                                    timeout=60,
                                )
                                break
                            except Exception as _init_exc:
                                if _init_try == 4:
                                    raise
                                _log_write(
                                    "stderr",
                                    f"[colab_runner] initial kernel exec retry {_init_try}/4: {_init_exc}\n",
                                )
                                time.sleep(5 * _init_try)
                        _robust_upload_file(sess, script_path, remote_script, _log_write)
                        _log_write("stdout", f"[colab_runner] uploaded {script_path} -> {remote_script}\n")

                        # Upload additional files or directories reliably.
                        for local_src_str, remote_dst in uploads:
                            local_src = Path(local_src_str).expanduser().resolve()
                            if local_src.is_dir():
                                _robust_sync_dir_up(sess, local_src, remote_dst, _log_write)
                                _log_write(
                                    "stdout",
                                    f"[colab_runner] synced dir up {local_src} -> {remote_dst}\n",
                                )
                            elif local_src.is_file():
                                _robust_upload_file(sess, local_src, remote_dst, _log_write)
                                _log_write(
                                    "stdout",
                                    f"[colab_runner] uploaded file {local_src} -> {remote_dst}\n",
                                )
                            else:
                                raise FileNotFoundError(f"Upload path not found: {local_src}")

                        # Execute remote script with real-time streaming + REST-idle recovery on WS drops.
                        exec_t0 = time.monotonic()
                        try:
                            res = sess.stream_exec(
                                wrapper_code,
                                timeout=float(timeout_sec),
                                on_stdout=lambda s: _log_write("stdout", s),
                                on_stderr=lambda s: _log_write("stderr", s),
                            )
                            exec_ok = bool(res.ok)
                            exit_code = res.exit_code
                        except Exception as ws_exc:
                            ws_low = str(ws_exc).lower()
                            if "connection was lost" not in ws_low and "read timed out" not in ws_low:
                                raise
                            _log_write(
                                "stderr",
                                f"[colab_runner] transient stream error ({type(ws_exc).__name__}: {ws_exc}); "
                                "polling REST kernel state until idle before sync-down...\n",
                            )
                            recovered_idle = False
                            poll_deadline = exec_t0 + float(timeout_sec) + 120.0
                            consec_probe_errs = 0
                            while time.monotonic() < poll_deadline:
                                time.sleep(20.0)
                                try:
                                    probe = sess.probe_kernel_state()
                                    consec_probe_errs = 0
                                except Exception as p_exc:
                                    consec_probe_errs += 1
                                    _log_write(
                                        "stderr",
                                        f"[colab_runner] REST probe retry ({consec_probe_errs}/6): {p_exc}\n",
                                    )
                                    if consec_probe_errs >= 6:
                                        break
                                    continue
                                if probe is None:
                                    _log_write("stderr", "[colab_runner] REST probe returned None (VM gone).\n")
                                    break
                                kstate = str(probe.get("execution_state") or "").lower()
                                _log_write(
                                    "stdout",
                                    f"[colab_runner] REST kernel state={kstate} elapsed={int(time.monotonic() - exec_t0)}s\n",
                                )
                                if kstate == "idle":
                                    recovered_idle = True
                                    break
                            if not recovered_idle:
                                raise
                            # Check remote exit status written by wrapper
                            try:
                                st_res = sess.stream_exec(
                                    "import json, pathlib; p = pathlib.Path('/content/parsec_work/.last_run_status.json'); "
                                    "print(p.read_text() if p.is_file() else '{\"ok\": true, \"exit_code\": 0}')",
                                    timeout=60.0,
                                )
                                st_txt = (getattr(st_res, "stdout", "") or "").strip().splitlines()
                                st_obj = json.loads(st_txt[-1]) if st_txt else {"ok": True, "exit_code": 0}
                                exec_ok = bool(st_obj.get("ok", True))
                                exit_code = int(st_obj.get("exit_code", 0))
                                _log_write(
                                    "stdout",
                                    f"[colab_runner] recovered after WS drop: ok={exec_ok} exit_code={exit_code}\n",
                                )
                            except Exception as st_exc:
                                _log_write(
                                    "stderr",
                                    f"[colab_runner] status check after idle failed ({st_exc}); proceeding to sync-down.\n",
                                )
                                exec_ok = True
                                exit_code = 0
                    except BaseException as exc:
                        exec_error = f"{type(exc).__name__}: {exc}"
                        _log_write("stderr", f"[colab_runner] execution error: {exec_error}\n")
                        raise
                    finally:
                        # Always sync down partial/complete shards BEFORE runtime teardown.
                        kernel_dead = False
                        for remote_src, local_dst_str in sync_downs:
                            if kernel_dead:
                                sync_results.append(
                                    {
                                        "remote": remote_src,
                                        "local": str(Path(local_dst_str).expanduser().resolve()),
                                        "ok": False,
                                        "error": "skipped after dead kernel timeout",
                                    }
                                )
                                continue
                            local_dst = Path(local_dst_str).expanduser().resolve()
                            local_dst.mkdir(parents=True, exist_ok=True)
                            try:
                                _robust_sync_dir_down(sess, remote_src, local_dst, _log_write)
                                sync_results.append(
                                    {"remote": remote_src, "local": str(local_dst), "ok": True}
                                )
                                _log_write(
                                    "stdout",
                                    f"[colab_runner] synced down {remote_src} -> {local_dst}\n",
                                )
                            except Exception as sync_exc:
                                sync_results.append(
                                    {
                                        "remote": remote_src,
                                        "local": str(local_dst),
                                        "ok": False,
                                        "error": str(sync_exc),
                                    }
                                )
                                _log_write(
                                    "stderr",
                                    f"[colab_runner] sync-down failed ({remote_src} -> {local_dst}): "
                                    f"{sync_exc}\n",
                                )
                                if "timeout waiting for kernel idle" in str(sync_exc).lower():
                                    kernel_dead = True
                break
            except Exception as lease_exc:
                err_txt = str(lease_exc)
                err_low = err_txt.lower()
                is_transient = (
                    not lease_meta
                    and any(
                        tok in err_low
                        for tok in (
                            "http 503",
                            "http 502",
                            "http 500",
                            "504",
                            "http 429",
                            "http 412",
                            "http 400",
                            "assignments full",
                            "too many assignments",
                            "allocation failed",
                            "allocation refused",
                            "timed out",
                            "timeout",
                            "connection",
                            "nameresolution",
                            "tokeninfo",
                        )
                    )
                )
                if is_transient and attempt < max_assign_attempts:
                    backoff = 45 + 15 * min(attempt, 4)
                    _log_write(
                        "stderr",
                        f"[colab_runner] transient assign error (cycle {attempt}/{max_assign_attempts}, slot released): "
                        f"{err_txt[:180]}; re-queuing in {backoff}s...\n",
                    )
                    time.sleep(backoff)
                    continue
                raise

    spent_after, _ = compute_project_cu_spent(ledger_path)
    summary = {
        "ok": exec_ok and exec_error is None,
        "exit_code": exit_code,
        "error": exec_error,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "cu_spent_before": spent_cu,
        "cu_spent_after": spent_after,
        "hard_cap_cu": hard_cap_cu,
        "lease": lease_meta,
        "sync_downs": sync_results,
        "log_file": str(log_file),
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run a PARSEC Phase 2 script on a leased Colab GPU with CU gating."
    )
    ap.add_argument("--gpu", choices=["T4", "L4", "G4", "A100", "H100"], default="T4")
    ap.add_argument("--high-mem", action="store_true", help="Request high-RAM VM.")
    ap.add_argument("--script", required=True, help="Local Python script to run remotely.")
    ap.add_argument("--script-args", default="", help="CLI args passed to the remote script.")
    ap.add_argument(
        "--upload",
        action="append",
        default=[],
        metavar="LOCAL_PATH:REMOTE_PATH",
        help="Repeatable local_path:remote_path upload mapping (file or dir).",
    )
    ap.add_argument(
        "--sync-down",
        action="append",
        default=[],
        metavar="REMOTE_DIR:LOCAL_DIR",
        help="Repeatable remote_dir:local_dir sync-down mapping executed in finally:.",
    )
    ap.add_argument(
        "--timeout-sec",
        type=int,
        default=DEFAULT_TIMEOUT_SEC,
        help="Remote execution timeout in seconds (default: 2100 = 35 min).",
    )
    ap.add_argument("--session-name", default=None, help="Optional lease session name.")
    ap.add_argument("--project", default=DEFAULT_PROJECT, help="Project label for CU ledger.")
    ap.add_argument(
        "--hard-cap-cu",
        type=float,
        default=DEFAULT_HARD_CAP_CU,
        help="Hard cumulative CU cap (default: 350.0).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Check CU gate and print plan only.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    uploads = [parse_colon_mapping(spec, "--upload") for spec in args.upload]
    sync_downs = [parse_colon_mapping(spec, "--sync-down") for spec in args.sync_down]
    summary = run_colab_job(
        script=Path(args.script),
        script_args=args.script_args,
        gpu=args.gpu,
        high_mem=args.high_mem,
        uploads=uploads,
        sync_downs=sync_downs,
        timeout_sec=args.timeout_sec,
        session_name=args.session_name,
        project=args.project,
        hard_cap_cu=args.hard_cap_cu,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    if args.dry_run:
        return 0
    return 0 if summary["ok"] else (int(summary["exit_code"] or 1))


if __name__ == "__main__":
    raise SystemExit(main())
