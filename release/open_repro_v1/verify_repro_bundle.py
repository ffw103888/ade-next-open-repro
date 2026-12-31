#!/usr/bin/env python3
"""
ADE-Next Open Reproducibility Bundle Verifier (v1.2)
1. Generates or verifies SHA-256 checksums for core library, published/v2 manuscripts, experiment scripts, and sealed raw evidence JSONs (Papers A v1/v2, B1, C, D + MECH-170..174).
2. Verifies cryptographic SHA-256 chain integrity of `outputs/autonomous_discovery/memory.jsonl`.
3. Optionally executes fast offline CPU unit tests (`--run-cpu-tests`) with zero GPU or network access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "SHA256SUMS.json"

CORE_FILES = [
    "packages/diff_kv_edit/__init__.py",
    "packages/diff_kv_edit/test_diff_kv_edit.py",
    "docs/research/PAPER_A_MIXER_REMOVAL_IPI_HYBRID_LLMS_20261229.md",
    "docs/research/PAPER_A_V2_MIXER_REMOVAL_IPI_HYBRID_LLMS_20261231.md",
    "release/paper_a_v2_zenodo/PAPER_A_V2_MIXER_REMOVAL_IPI_HYBRID_LLMS_PREPRINT.pdf",
    "release/paper_a_v2_zenodo/figures/fig3_bf16_selectivity_and_boundaries.svg",
    "docs/research/PAPER_B1_DECOUPLED_EPISTEMIC_HALTING_LOOPED_TRANSFORMERS_20261229.md",
    "docs/research/PAPER_C_OPERATIONAL_ALLOSTATIC_VIABILITY_20261229.md",
    "docs/research/PAPER_D_IN_PLACE_CACHE_SURGERY_HYBRID_LLMS_20261229.md",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round129_mech151_9b_sealed_blind_exam_mcnemar_colab_gpu.py",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round133_mech155_27b_native_bf16_vs_living_4090_blind_exam_colab_gpu.py",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round144b_mech170_llm_conflicting_tight_r4.py",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round147_mech171_long_cot_lockin_branch_excision.py",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round149_mech172_27b_bf16_paperA_doc_rag_tool_paperD_io_ledger.py",
    "outputs/autonomous_discovery/colab_gpu_runs/eval_round149_humaneval_isolated.py",
    "outputs/autonomous_discovery/colab_gpu_runs/run_round150_mech174_paperD_cross_arch_pcie_io_and_ghost_attribution.py",
    "outputs/autonomous_discovery/round144b_conflict_r4_cal999_raw.json",
    "outputs/autonomous_discovery/round144b_conflict_r4_3seed_raw.json",
    "outputs/autonomous_discovery/round144b_conflict_r16_3seed_raw.json",
    "outputs/autonomous_discovery/round144b_shared_r4_3seed_raw.json",
    "outputs/autonomous_discovery/round144b_shared_r16_3seed_raw.json",
    "outputs/autonomous_discovery/round147v2_mi300x_deepseek32b_raw.json",
    "outputs/autonomous_discovery/round147v2_mi300x_qwen35_27b_raw.json",
    "outputs/autonomous_discovery/round149v2_4_smoke_raw.json",
    "outputs/autonomous_discovery/round149v2_6_formal_27b_bf16_raw.json",
    "outputs/autonomous_discovery/round149v2_6_formal_27b_bf16_humaneval_gens.json",
    "outputs/autonomous_discovery/round149v2_6_formal_27b_bf16_he_eval.json",
    "outputs/autonomous_discovery/round150v5_6_formal_raw.json",
]

CPU_TESTS = [
    ["packages/diff_kv_edit/test_diff_kv_edit.py"],
    ["outputs/autonomous_discovery/colab_gpu_runs/run_round144b_mech170_llm_conflicting_tight_r4.py", "--mode", "cpu_test"],
    ["outputs/autonomous_discovery/colab_gpu_runs/run_round147_mech171_long_cot_lockin_branch_excision.py", "--mode", "cpu-test"],
    ["outputs/autonomous_discovery/colab_gpu_runs/run_round149_mech172_27b_bf16_paperA_doc_rag_tool_paperD_io_ledger.py", "--mode", "cpu-test"],
    ["outputs/autonomous_discovery/colab_gpu_runs/run_round150_mech174_paperD_cross_arch_pcie_io_and_ghost_attribution.py", "--mode", "cpu_test"],
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate_manifest() -> dict:
    entries = {}
    for rel in CORE_FILES:
        fp = REPO_ROOT / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing core file: {rel}")
        entries[rel] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}
    MANIFEST_PATH.write_text(json.dumps({"bundle": "ade-next-open-repro-v1.2", "files": entries}, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Wrote {len(entries)} SHA-256 entries -> {MANIFEST_PATH}")
    return entries


def verify_manifest() -> None:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ok = 0
    for rel, meta in data["files"].items():
        fp = REPO_ROOT / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file: {rel}")
        actual = sha256_file(fp)
        if actual != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {rel}: {actual} != {meta['sha256']}")
        ok += 1
    print(f"[SHA256] PASS: {ok}/{ok} files verified exact match.")


def verify_memory_chain() -> None:
    mem_p = REPO_ROOT / "outputs/autonomous_discovery/memory.jsonl"
    mech_p = REPO_ROOT / "outputs/autonomous_discovery/mechanisms.jsonl"
    lines = [ln for ln in mem_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prev = None
    for i, ln in enumerate(lines, 1):
        rec = json.loads(ln)
        if prev is not None and rec.get("prev_sha256") != prev:
            raise ValueError(f"memory.jsonl chain break at line {i}: {rec.get('prev_sha256')} != {prev}")
        prev = rec.get("entry_sha256")
    mech_lines = [ln for ln in mech_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    last_mech = json.loads(mech_lines[-1]).get("id")
    print(f"[CHAIN] PASS: memory.jsonl ({len(lines)} linked entries, tip={prev[:16]}...) | mechanisms.jsonl ({len(mech_lines)} entries, tip={last_mech}).")


def run_cpu_tests() -> None:
    for cmd_rel in CPU_TESTS:
        cmd = [sys.executable, str(REPO_ROOT / cmd_rel[0]), *cmd_rel[1:]]
        print(f"[CPU-TEST] Running {' '.join(cmd_rel)} ...", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise RuntimeError(f"CPU test failed: {cmd_rel}")
        last = (proc.stdout.strip().splitlines() or ["OK"])[-1]
        print(f"  PASS -> {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--run-cpu-tests", action="store_true")
    args = ap.parse_args()
    if args.generate:
        generate_manifest()
    verify_manifest()
    verify_memory_chain()
    if args.run_cpu_tests:
        run_cpu_tests()


if __name__ == "__main__":
    main()
