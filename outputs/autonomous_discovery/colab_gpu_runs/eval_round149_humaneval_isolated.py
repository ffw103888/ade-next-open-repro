#!/usr/bin/env python3
"""
Isolated Offline HumanEval-164 Evaluator for Round 149 (MECH-172, Astra P0-08).
Separates untrusted generated code execution completely from GPU benchmark scripts:
  - Verifies pinned OpenAI HumanEval-164 SHA-256 (`1d49078b...`).
  - Extracts Python code from ```python``` fenced blocks or raw completions cleanly.
  - Executes each completion in a fresh timeout-guarded subprocess (`3.0s` hard timeout,
    RLIMIT_AS memory cap on Linux, minimal env, temp cwd).
  - Computes exact `pass@1`, 95% Wilson CI, exact paired two-sided McNemar p-value
    (`M1_EXCISED_L40_49_BF16 vs M0_INTACT_27B_BF16`), and per-task failure breakdown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

EXPECTED_HUMANEVAL_SHA256 = "1d49078ba3e2b196b9344535bef34a43021f038fad9561d6ee7c53450609a6a2"


def wilson_ci_95(hits: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def exact_mcnemar_p(hits_a: list[int], hits_b: list[int]) -> dict[str, Any]:
    n01 = sum(1 for x, y in zip(hits_a, hits_b) if x == 0 and y == 1)
    n10 = sum(1 for x, y in zip(hits_a, hits_b) if x == 1 and y == 0)
    n_disc = n01 + n10
    if n_disc == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(math.comb(n_disc, i) for i in range(k + 1)) / (2 ** n_disc))
    return {
        "n": len(hits_a),
        "rate_a": round(sum(hits_a) / len(hits_a), 4),
        "rate_b": round(sum(hits_b) / len(hits_b), 4),
        "delta_pp": round((sum(hits_b) - sum(hits_a)) / len(hits_a) * 100.0, 2),
        "b_wins": n01,
        "a_wins": n10,
        "exact_p": round(p, 8),
    }


def extract_code_candidate(prompt: str, raw_text: str, entry_point: str) -> str:
    txt = raw_text or ""
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()
    m = re.search(r"```(?:python)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else txt
    code = code.strip("\n")
    # If completion already defines `def <entry_point>`, use it (preserving prompt imports if missing)
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        header_imports = "\n".join(
            ln for ln in prompt.splitlines()
            if ln.startswith("from ") or ln.startswith("import ")
        )
        return (header_imports + "\n\n" if header_imports else "") + code + "\n"
    # Otherwise treat as indented function body appended to prompt
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def eval_single_task(code_str: str, test_code: str, entry_point: str, timeout_s: float = 3.0) -> str:
    runner_src = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))\n"
        "except Exception:\n"
        "    pass\n"
        + code_str
        + "\n\n"
        + test_code
        + f"\n\ncheck({entry_point})\n"
    )
    with tempfile.TemporaryDirectory() as td:
        script_p = Path(td) / "cand.py"
        script_p.write_text(runner_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_p)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0:
                return "PASS"
            err = (proc.stderr or "").strip().splitlines()
            return "FAIL:" + (err[-1][:120] if err else f"rc={proc.returncode}")
        except subprocess.TimeoutExpired:
            return "TIMEOUT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", required=True)
    ap.add_argument("--he-cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    he_p = Path(args.he_cache)
    he_bytes = he_p.read_bytes()
    he_sha = hashlib.sha256(he_bytes).hexdigest()
    if he_sha != EXPECTED_HUMANEVAL_SHA256:
        raise ValueError(f"HumanEval SHA-256 mismatch: {he_sha} != {EXPECTED_HUMANEVAL_SHA256}")
    he_map = {}
    for line in he_bytes.decode("utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            he_map[obj["task_id"]] = obj
    if len(he_map) != 164:
        raise ValueError(f"Expected 164 HumanEval tasks, got {len(he_map)}")

    gens_obj = json.loads(Path(args.gens).read_text(encoding="utf-8"))
    arms = [k for k in ("M0_INTACT_27B_BF16", "M1_EXCISED_L40_49_BF16") if k in gens_obj]
    results = {}
    for arm in arms:
        rows = gens_obj[arm]
        hits, statuses = [], []
        for r in rows:
            tid = r["task_id"]
            item = he_map[tid]
            cand = extract_code_candidate(item["prompt"], r["raw_text"], item["entry_point"])
            st = eval_single_task(cand, item["test"], item["entry_point"])
            hits.append(int(st == "PASS"))
            statuses.append({"task_id": tid, "status": st})
        n = len(hits)
        results[arm] = {
            "n": n,
            "pass_count": sum(hits),
            "pass_at_1": round(sum(hits) / max(1, n), 4),
            "ci95": wilson_ci_95(sum(hits), n) if n > 0 else [0.0, 0.0],
            "timeout_count": sum(1 for x in statuses if x["status"] == "TIMEOUT"),
            "hits": hits,
            "statuses": statuses,
        }
        print(f"[HE_EVAL {arm}] {sum(hits)}/{n} ({results[arm]['pass_at_1']*100:.2f}%) CI95={results[arm]['ci95']}", flush=True)

    comp = None
    if "M0_INTACT_27B_BF16" in results and "M1_EXCISED_L40_49_BF16" in results:
        comp = exact_mcnemar_p(results["M0_INTACT_27B_BF16"]["hits"], results["M1_EXCISED_L40_49_BF16"]["hits"])
        print("[HE_EVAL PAIRED MCNEMAR M1 vs M0]:", json.dumps(comp), flush=True)

    out_obj = {
        "protocol": gens_obj.get("protocol"),
        "humaneval_sha256": he_sha,
        "arms": results,
        "paired_mcnemar_M1_vs_M0": comp,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"[HE_EVAL] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
