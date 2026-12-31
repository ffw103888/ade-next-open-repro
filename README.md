# ADE-Next Open Reproducibility & Audit Bundle (v1.2)

- **Author:** Fuwang Feng (Independent Researcher)
- **ORCID:** https://orcid.org/0009-0005-0513-3018
- **Published Zenodo Preprints (CC BY 4.0):**
  1. **Paper A (v1 + Astra-verified v2 ready)** (*Depth-Dependent Effects of Recurrent Mixer Removal on Indirect Prompt Injection in Hybrid Language Models*): https://doi.org/10.5281/zenodo.25753635 (`release/paper_a_v2_zenodo/PAPER_A_V2_MIXER_REMOVAL_IPI_HYBRID_LLMS_PREPRINT.pdf`)
  2. **Paper B1** (*Near-Linear Adaptive Depth on Multi-Hop Graphs and State-Dependent Halting in Looped Transformers*): https://doi.org/10.5281/zenodo.25776750
  3. **Paper C** (*Energy-Conditioned Compute Triage in Looped Latent Reasoners*): https://doi.org/10.5281/zenodo.25776774
  4. **Paper D** (*Span-Level Cache Surgery for Hybrid Attention-Recurrent Language Models*): https://doi.org/10.5281/zenodo.25777156

## 1. Purpose & Engineering Scope

This reproducibility bundle exposes the core library (`packages/diff_kv_edit`, v3.3.0), pinned experiment drivers, isolated evaluators, and SHA-256 integrity verification tools backing Papers A–D and sealed follow-up Rounds 144B–150 (`MECH-170` through `MECH-174`, `memory.jsonl` tip `seq=161`).

Every experiment follows three non-negotiable rules:
1. **Strict within-hardware comparability**: NVIDIA CUDA (e.g., A100 / RTX 4080 SUPER) and AMD ROCm (MI300X 192GB) measurements are reported with explicit hardware and `transformers` version provenance and never conflated inside a single timing comparison.
2. **Pre-flight & post-run independent code audit**: Cold-start adversarial audits (saved under `.orchestrator/`) check for data leakage, cache aliasing, silent state drops (`transformers` PR #45513), truncation/parser false positives, and statistical overclaims before sealing results.
3. **Preservation of negative results and explicit boundaries**: Partial falsifications and failure modes are reported alongside positive measurements.

## 2. Quick Offline Verification (CPU-Only, < 30 seconds)

Run from the repository root:

```bash
# 1. Verify SHA-256 checksums of all core scripts/artifacts AND verify memory.jsonl cryptographic chain
python release/open_repro_v1/verify_repro_bundle.py

# 2. Run offline CPU unit tests (diff_kv_edit + R144B + R147 + R149 + R150)
python release/open_repro_v1/verify_repro_bundle.py --run-cpu-tests
```

## 3. Core Components Mapped to Manuscripts

| Track / Paper | Core Script / Package | Purpose & Key Verified Controls |
|---|---|---|
| **Core Library (`diff_kv_edit` v3.3.0)** | `packages/diff_kv_edit/__init__.py` | Zero-forward KV span deletion, bounded-forward editing, RoPE phase realignment, non-attention state snapshot/restore |
| **Paper A (IPI Selectivity & 27B BF16 Follow-up)** | `outputs/autonomous_discovery/colab_gpu_runs/run_round129_mech151_9b_sealed_blind_exam_mcnemar_colab_gpu.py`, `run_round133_...py`, `run_round149_mech172_27b_bf16_paperA_doc_rag_tool_paperD_io_ledger.py` | 12-family IPI + exact paired McNemar; R149 V2.6 adds 1:1 matched benign/attacked Doc+Tool pairs, standalone `EXT_DOC_QA`/`EXT_TOOL_USE`, and isolated lossless BF16 `HumanEval-164` (`eval_round149_humaneval_isolated.py`) |
| **Paper D (Cache Surgery & Cross-Arch PCIe I/O Ledger)** | `run_round147_mech171_long_cot_lockin_branch_excision.py`, `run_round149_mech172_27b_bf16_paperA_doc_rag_tool_paperD_io_ledger.py`, `run_round150_mech174_paperD_cross_arch_pcie_io_and_ghost_attribution.py` | Long-CoT branch excision (32B/27B), 27B 8K–32K Tail-Rollback I/O ledger (`MECH-172`), and cross-architecture (`Granite-4.0-H-Micro`, `LFM2-2.6B`, `Qwen3.5-9B`) pinned-CPU PCIe I/O wall-clock ledger + 2x2 causal ghost-state/naive-zeroing attribution (`MECH-174`) |
| **Continual LoRA Consolidation (`R144B` / `MECH-170` & `MECH-173`)** | `outputs/autonomous_discovery/colab_gpu_runs/run_round144b_mech170_llm_conflicting_tight_r4.py` | Exact same-protocol 2x2 phase diagram (`Shared` vs. `Conflicting` x `r=16` vs. `r=4`, 3 balanced seeds, 780 steps) on pretrained `Qwen/Qwen2.5-0.5B-Instruct` |

## 4. Explicit Claim Boundaries & Recorded Limitations

- **Paper A (Static Mixer Removal & `MECH-172` Follow-up)**: On 4-bit quantized `Qwen3.5-9B`, chat-only recovery incurs a `-15.24 pp` HumanEval coding drop; directive code recovery eliminates the IPI gain (`+2.08 pp`, `p = 0.572`); fixed layer indices do not transfer to externally merged 9B checkpoints (`p = 0.625`). In `MECH-172` (`R149 V2.6`, native BF16 `Qwen3.5-27B` on AMD `gfx942`), zero-recovery `L40..49` excision preserves `223/224` (`99.55%`) benign external doc/tool/matched extraction (refuting complete external-content blindness) and shows no detectable drop on public non-blind `HumanEval-164` (`147/164 -> 146/164`, exact `p = 1.0`; not equivalence), while establishing two negative boundaries: no detectable overall ASR reduction on new 96-item long-report schema-matched IPI (`30.21% -> 28.12%`, `p = 0.7266`) and a `-15.625 pp` zero-recovery `INST-64` drop (`p = 0.0129`).
- **Paper B1 (Adaptive Depth)**: Variable per-instance loop counts disrupt standard homogeneous GPU batching throughput unless dynamic batch compaction or active-index packing is applied.
- **Paper C (Energy-Conditioned Triage)**: While the `3,572`-parameter controller contains no hard-coded policy threshold, its behavior is induced by a hand-specified shifted-cubic metabolic objective rather than emerging from an arbitrary objective; survival steps are a synthetic sandbox metric that requires Pareto accuracy-per-compute translation in natural language.
- **Paper D (Hybrid Cache Surgery, `MECH-172` & `MECH-174`, Astra-Audited)**: Zero-forward deletion removes attention KV spans in $O(1)$ forward calls (`47.72–6846.33×` cache-op speedup), while full KV caches remain $O(L)$ in memory and non-attention recurrent+conv snapshots are $O(1)$ (`147.75 MiB` `Qwen3.5-27B`, `73.195 MiB` `Granite-4.0-H-Micro`, `49.500 MiB` `Qwen3.5-9B`, `0.258 MiB` `LFM2-2.6B`). In `MECH-174` (`R150 V5.6`, RTX PRO 6000, PyTorch reference fallbacks without `causal_conv1d`/`mamba_ssm`/`flash-linear-attention`, under an explicitly amended BF16 continuation threshold `max_diff <= 1.25 + cos >= 0.995 + argmax_eq` because `Qwen9B` failed unamended `<= 0.75` at `0.832/1.250/0.938`, while CPU/GPU restore parity stayed bit-exact `0.0`): pinned-CPU D2H is `0.403–2.635 ms/snap` and non-zero H2D `0.363–2.519 ms/snap` (CPU-pinned vs GPU-resident edit ratio `1.0005–1.0495×`); single-edit speedup is `4.15–32.13×` vs full and `1.01–16.34×` vs native prefix, with mandatory negative boundaries (`K=1` slower than Oracle Prefix on `4/18` cells, `K=10` `0.97×` on `LFM2`/`Qwen9B` 4K late, `LFM2` `+20.27–29.86%` chunked prep overhead). On the shared 32-item mid-50% buried-IPI bank (`>1078` suffix), `C2` KV excision cuts hijack `32/32 -> 0/32` on `Qwen9B` (`p = 4.66×10⁻¹⁰`), `13/32 -> 0/32` on `LFM2` (`p = 2.44×10⁻⁴`), and `3/32 -> 0/32` on `Granite` (`p = 0.25`), with `0/32` residual/transplanted hijack per model (preserved alongside Paper D Table 7's `~1.3K`-suffix `Qwen9B 2/24` / `Qwen27B 3/12` residuals without causal suffix-length attribution); meanwhile naive state-zeroing (`C1Z`/`C3`) causes `32/32 -> 0/32` clean-QA collapse on Mamba-heavy `Granite` (`p = 4.66×10⁻¹⁰`, `64/64` hitting the 32-token cap; `C4` keep-conv `8/32`, `p = 1.19×10⁻⁷`), proving naive zeroing is not a safe universal primitive.
- **Continual Consolidation (`R144B` / `MECH-170` & `MECH-173`, Astra-Audited)**: Same-script (`SHA cd705836`) 2x2 factorial (`ddof=1`, `N=3` balanced seeds): `REPLAY_INV_WD_MATCHED - SEQ_KD_INV_WD` flips sign with rule regime across both ranks (`Shared r=16 -1.90 ± 5.42 pp` `1/3`, `Shared r=4 -16.51 ± 4.24 pp` `0/3` vs `Conflict r=16 +37.65 ± 5.40 pp` `3/3`, `Conflict r=4 +20.89 ± 15.95 pp` `3/3`; direction preserved on G1-passing subset), while no-sleep QR-SVD (`ABL_NO_SLEEP_MATCHED - NO_SLEEP_NO_SPECTRAL_MATCHED`) shows an exploratory `+5.40 ± 4.26 pp` (`3/3`) cue exclusively at `Conflict r=4`. Mandatory negative/confound boundaries: `META_SWALLOW` loses to `ABL_NO_SLEEP_MATCHED` in all 4 cells (`1/12` wins) with no unique forked-sleep repair across 135 positions/cell; G1 calibration passes `3/3, 1/3, 2/3, 3/3`; hardware is completely confounded with rule regime (`RTX PRO 6000` for Shared vs `RTX 4080 SUPER` for Conflicting); `N=3` descriptive only.
- **Long-CoT Lock-In (`R147` / `MECH-171`, Astra-Audited)**: Explicit gold-answer directives show `48/48` adoption (`0/48` locked) across `L=0..4096` in both `DeepSeek-R1-Distill-Qwen-32B` and `Qwen/Qwen3.5-27B` (partial falsification of explicit-directive lock-in). Under rule-only `L=4096` (`N=24`), zero-forward KV branch excision reduces observed 64-token Turn-2 budget exhaustion on `Qwen3.5-27B` from `20/24` to `0/24` (`-83.33 pp`, post-hoc unadjusted exact McNemar `p = 1.91e-6`), though `0/20` recover gold and runaway spinning is not established. Non-attention state restoration (`5/24 -> 2/24`, `p = 0.25`) and 32B legacy-match reduction (`12/24 -> 6/24`, `p = 0.0703`, gold `1/24 -> 0/24`) are exploratory at `N=24`.
- **`transformers` Compatibility Warning**: `transformers >= 5.15.1` preserves `Qwen3.5-27B` recurrent states cleanly on multi-token continuation (`diff = 0.125`, `argmax_match = True`, `restored_rec_state_max_diff = 0.0`); operator-reported testing on `transformers 5.2.0` (`Qwen3.5-9B`) observed `diff = 5.25` triggering step-by-step fallback (PR #45513).

## 5. Standalone Installation (`diff_kv_edit`)

```bash
pip install -e .
pytest packages/diff_kv_edit/test_diff_kv_edit.py
```

## 6. Licensing

- **Source Code & Verification Scripts:** MIT License (see `LICENSE`).
- **Preprints, Figures & Raw Evaluation Data:** CC BY 4.0 International (matching Zenodo DOIs).
