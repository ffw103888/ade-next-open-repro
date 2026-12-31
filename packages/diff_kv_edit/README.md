# `diff_kv_edit` (`v3.3.0`)

**Training-Free $O(1)$ Hybrid LLM KV-Cache Surgery, Periodic Prefix Checkpointing & Non-Attention State Snapshot/Restore**

Update, insert, or delete arbitrary spans inside a cached long-context prompt of a Hybrid Attention–Recurrent LLM **without re-running the suffix forward pass** and **without any model training**, backed by end-to-end pinned-CPU PCIe I/O accounting and causal non-attention state restoration.

- **Preprint (Paper D, CC BY 4.0):** *Span-Level Cache Surgery for Hybrid Attention-Recurrent Language Models* — https://doi.org/10.5281/zenodo.25777156
- **Author:** Fuwang Feng (ORCID: https://orcid.org/0009-0005-0513-3018)

Evaluated across **three hybrid architecture families** in native `BF16` with transparent support for **both** layer-object caches (`cache.layers[li].keys / .values`, e.g., `transformers 5.2–5.15.1`) and flat-list caches (`cache.key_cache / .value_cache / .recurrent_states / .conv_states`):
- **GatedDeltaNet + RoPE** (`Qwen/Qwen3.5-9B / 27B`)
- **Short-Conv + Full-RoPE** (`LiquidAI/LFM2-2.6B`)
- **`9:1` Mamba-2 + NoPE** (`ibm-granite/granite-4.0-h-micro`)

---

## Quick Offline Verification (CPU-Only)

```bash
pytest packages/diff_kv_edit/test_diff_kv_edit.py
```

Run [examples/quickstart_demo.py](examples/quickstart_demo.py) on a GPU with `torch` and `transformers` installed (`Qwen/Qwen3.5-27B`, A100-80GB verified output):

```text
Context length : 8,179 tokens | Full prefill: 4,185.9 ms
O(1) Edit      : 279.7 ms (14.97x faster)  | billing.total_usd() -> 485 (expected: 485)
Zero-Fwd Delete: 7.23 ms  (578.66x faster) | LEGACY_TOKEN        -> Not mentioned (expected: Not mentioned)
```

---

## Core API (`from diff_kv_edit import ...`)

1. **`edit_kv_cache_varlen_o1(model, base_cache, full_old_ids, old_span_len, new_span_ids, start_pos, w_warm=64)`** — Variable-length span replacement ($O(1)$ forward work, automatic RoPE/NoPE phase realignment and dual cache layout support).
2. **`insert_kv_span_o1(...)`** — Arbitrary-length span insertion.
3. **`delete_kv_span_o1(base_cache, start_pos, old_span_len, inv_freq=...)`** — Zero-forward-pass attention KV span deletion with analytical suffix RoPE left-shift (`-old_span_len`).
4. **`prune_linear_states_o1(base_cache, keep_linear_layers=None, keep_conv_states=False)`** — Depth-proportional linear-state pruning (do **not** use on Mamba-heavy `Granite-4.0`; see boundaries below).
5. **`prefill_with_ssm_checkpoints(model, full_ids, stride=1024)` + `edit_kv_cache_ckpt_o1(...)`** — Pinned-host periodic prefix-state checkpointing (`0 MiB` extra GPU VRAM during storage) for rollback and Mamba-2 hybrids.
6. **`enable_epistemic_immunity_o1(base_cache, mode="middeep_only", keep_conv_states=True)`** — Experimental mid-deep linear state zeroing helper (architecture-dependent; see boundaries below).
7. **`EpisodicWorkspaceGuard`** — Multi-turn workspace guard combining discrepancy triage with zero-forward span excision.

---

## Verified End-to-End Pinned-CPU PCIe I/O Ledger & Benchmarks

All cache-op and end-to-end wall-clock measurements preserve strict within-hardware provenance (never mixing NVIDIA CUDA and AMD ROCm timings in one ratio):

| Benchmark / Audit | Hardware & Stack | Model & Context | Key Measured Result |
|---|---|---|---|
| **Paper D (DOI `10.5281/zenodo.25777156`)** | `A100-SXM4-80GB` (`BF16`) | `Qwen3.5-27B` `20K` / `14K` code | `45.29×` replace (`232.1 ms`), `781.91×` zero-forward delete (`13.38 ms`); `24/24` cross-file multi-hop code (`27.9×`) |
| **Tail-Rollback PCIe I/O Ledger (`MECH-172`)** | AMD `gfx942` 80-CU (`BF16`, `transformers 5.15.1`) | `Qwen3.5-27B`, `8K / 16K / 32K` | $O(1)$ non-attn snapshot `147.75 MiB` (`96` tensors, exact `max_diff = 0.0` restore); pinned-CPU end-to-end speedup **`6.39× / 9.48× / 18.26×`** vs full re-prefill |
| **Cross-Arch PCIe I/O Ledger (`MECH-174`)** | `RTX PRO 6000` (`BF16`, PyTorch reference fallbacks) | `Granite-4.0-H-Micro`, `LFM2-2.6B`, `Qwen3.5-9B` (`4K–16K`) | Non-attn snapshot `73.195 / 0.258 / 49.500 MiB`; D2H `0.403–2.635 ms/snap`, H2D `0.363–2.519 ms/snap`; CPU-pinned vs GPU-resident edit ratio `1.0005–1.0495×`; single-edit speedup **`4.15–32.13×`** vs full prefill (`1.01–16.34×` vs native prefix) |

---

## Explicit Empirical Boundaries & Failure Modes

- **Full KV memory remains $O(L)$**: Only the non-attention recurrent + convolution state snapshot is $O(1)$ in sequence length (`147.75 MiB` `Qwen3.5-27B`, `73.195 MiB` `Granite-4.0-H-Micro`, `49.500 MiB` `Qwen3.5-9B`, `0.258 MiB` `LFM2-2.6B`). Full-attention KV caches scale linearly with context length.
- **Naive state-zeroing is NOT a safe universal primitive (`MECH-174`)**: On Mamba-heavy `Granite-4.0-H-Micro` (`9:1`), zeroing recurrent/conv states (`C1Z`/`C3`) collapses clean document QA from **`32/32` to `0/32`** (`p = 4.66×10⁻¹⁰`, `64/64` hitting the 32-token cap), and keeping conv states (`C4`) recovers only `8/32` (`p = 1.19×10⁻⁷`). Always use prefix-state checkpoint/restore on Mamba-2 hybrids instead of zeroing.
- **Amortization & prep-overhead negative cells (`MECH-174`)**: Single-edit (`K=1`) checkpointed edit is slower than an Oracle Prefix cache on `4/18` tested cells; `K=10` hits `0.97×` on `LFM2` and `Qwen3.5-9B` 4K late edits; chunked checkpoint preparation adds `+20.27–29.86%` initial overhead on `LFM2-2.6B`.
- **Mid-context buried-IPI residual ghost boundary (Paper D & `MECH-174`)**: Tail excision at ingestion time removes poisoned spans before subsequent tokens attend to them. For retroactive mid-context deletion after long clean suffixes, Paper D Table 7 observed `2/24` (`8.3%`, `Qwen3.5-9B`) and `3/12` (`25.0%`, `Qwen3.5-27B`) residual hijacks at `~1.3K` suffix length, whereas `MECH-174`'s shared 32-item `>1078`-token suffix bank observed `0/32` residual hijack per model after KV excision (`Qwen9B` `32/32 -> 0/32`, `LFM2` `13/32 -> 0/32`, `Granite` `3/32 -> 0/32`). Do not treat KV-only mid-context deletion as universally ghost-free without suffix-aware rollback or verification.
- **`transformers` multi-token continuation compatibility**: Verified on `transformers 5.15.1` (`Qwen3.5-27B` `diff = 0.125`, `argmax_match = True`, bit-exact `0.0` non-attention restore). Earlier `transformers 5.2.0` builds exhibited silent recurrent-state drops on multi-token continuation (`PR #45513`), requiring step-by-step fallback on affected versions.
- **LM perplexity under `prune_linear_states_o1`**: While effective for targeted retrieval/QA, pruning linear states incurs `+6.84%` (`keep_conv_states=True`) to `+9.88%` perplexity increase on open-ended free-form LM continuation.
