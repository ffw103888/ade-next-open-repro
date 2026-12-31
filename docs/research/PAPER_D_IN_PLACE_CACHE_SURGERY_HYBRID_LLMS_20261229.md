# Span-Level Cache Surgery for Hybrid Attention-Recurrent Language Models: Bounded-Forward Editing, Zero-Forward Deletion, and Cross-Family State Boundaries

## Abstract

Prefix caching avoids redundant prefill on unchanged leading tokens, yet editing or deleting an earlier span inside a cached context invalidates the suffix and forces recomputation. Existing modular KV-reuse systems target pure softmax-attention Transformers, whereas hybrid attention-recurrent models interleave sparse full-attention layers with recurrent, state-space, or short-convolution mixers whose compressed states cannot be sliced by token index. We evaluate training-free span-level cache surgery across three hybrid families (`Qwen3.5` `3:1` GatedDeltaNet `4B/9B/27B`, `LiquidAI/LFM2-2.6B` short-convolution, and `IBM Granite-4.0-H-Micro` `9:1` Mamba-2 + NoPE) in `BF16`. Deleting a factual span strictly from sparse full-attention KV caches with closed-form suffix RoPE rotation executes zero decoder forward passes, observes `0/90` old-fact recalls across unpruned deletion trials (`95%` CI `[0.0%, 4.1%]`), and reaches `781.9×` paired median speedup relative to full re-prefill (`13.38 ms` vs. `10,505.5 ms`) at `19.76K` tokens on `Qwen3.5-27B`. Bounded-forward warm-window editing holds median `27B` latency at `219.5–232.1 ms` across `3.65K–19.76K` tokens (`45.3×` vs. full re-prefill, `5/6` target accuracy at `19.76K`) and preserves `8/8` `13.86K` multi-hop code repositories (`27.8×`). Against a controlled native prefix-reuse timing baseline at `8K` tokens, bounded-forward editing remains `4.3×–27.0×` faster on `Qwen3.5-4B`, `4.6×–26.4×` faster on `LFM2-2.6B`, and `1.31×–19.5×` faster on `Granite-4.0`. On `Granite-4.0`, matched-replay causal isolation shows that restoring prefix SSM and convolution states from a host-RAM snapshot raises binary agreement with full re-prefill from `14/24` (`58.3%`) to `22/24` (`91.7%`, exact McNemar `p = 0.0078`) and target accuracy from `5/24` to `9/24` (vs. `11/24` full re-prefill), while reducing old-fact recall from `3/24` to `2/24`. Finally, two limits bound deployment: adding `66.7%` linear-state zeroing changes `N = 100` Wikipedia target accuracy by `-2.0` pp incrementally over unpruned surgery (`p = 0.625`, `-6.0` pp vs. full re-prefill) while inflating `128`-token continuation perplexity by `+9.88%`, and retroactively deleting a buried adversarial directive before `~1.3K` clean suffix tokens leaves an `8.3%–25.0%` residual hijack rate among oracle-correct items.

---

## 1. Introduction

Long-context agents, code assistants, and retrieval-augmented pipelines frequently edit a small span inside a cached prompt, such as updating one source file, refreshing a retrieved passage, or retracting a tool output. Standard prefix caching reuses only tokens preceding edit offset $s$ and recomputes the remaining $L - s$ suffix tokens. Modular KV-reuse systems including Prompt Cache (Gim et al., 2024), CacheBlend (Yao et al., 2025), and EPIC (Hu et al., 2025) reduce this cost for pure softmax-attention Transformers, where every decoder layer maintains a token-indexed key-value sequence.

Hybrid attention-recurrent architectures replace most attention layers with fixed-size recurrent or convolutional mixers, including `GatedDeltaNet` (`Qwen3.5`; Yang et al., 2025), gated short convolutions (`LFM2`; Liquid AI, 2025), and `9:1` Mamba-2 state-space layers (`Granite 4.0`; Dao and Gu, 2024; IBM Granite Team, 2025). Because `73%` to `90%` of layers fold prefix history into fixed-shape tensors, editing or deleting a mid-context span without re-prefilling the suffix raises three empirical questions: whether sparse full-attention KV surgery preserves accuracy while untouched recurrent tail states remain stale, how bounded local replay behaves across distinct hybrid families, and what fidelity and security boundaries constrain recurrent-state zeroing and retroactive deletion.

We evaluate these questions across `Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `LiquidAI/LFM2-2.6B`, and `ibm-granite/granite-4.0-h-micro`, implemented in a training-free PyTorch library (`diff_kv_edit`). First, slicing a factual span strictly out of sparse full-attention KV caches and rotating suffix RoPE keys executes zero decoder forward passes and observes `0/90` old-fact recalls across unpruned deletion trials (`95%` CI `[0.0%, 4.1%]`), achieving `21.8×` to `781.9×` speedup relative to full re-prefill across the evaluated families.

Second, bounded-forward local splicing behaves differently across mixer designs. On `Qwen3.5-27B`, forwarding `64` preceding tokens plus the replacement span keeps median edit latency approximately stable at `219.5–232.1 ms` from `3.65K` to `19.76K` tokens (`45.3×` vs. full re-prefill, `5/6` target accuracy at `19.76K`) and preserves `8/8` (`24/24` queries) `13.86K` cross-file code repositories (`27.8×`). On `LFM2-2.6B`, the same `64`-token warm window matches full re-prefill accuracy (`18/24` edited, `12/24` preserved) with `40.4–45.6 ms` latency across `4K–8K` tokens. On `9:1` NoPE Mamba-2 (`Granite-4.0`), cold local splicing drops oracle agreement to `50.0%–54.2%`, whereas restoring periodic CPU-offloaded prefix SSM and convolution states lifts agreement to `91.7%–100.0%` across matched `N = 24` suites.

Third, retaining or zeroing non-attention states exposes fidelity and security boundaries. Zeroing `66.7%` of `Qwen3.5` linear states (including layer `0`) shifts `N = 100` Wikipedia target accuracy by `-2.0` pp relative to unpruned surgery (`p = 0.625`, `-6.0` pp vs. full re-prefill) while raising `128`-token continuation perplexity by `+9.88%` (`+6.84%` when retaining `1.50 MiB` convolution buffers), and mid-late state zeroing degrades `Granite-4.0` severely (`1.526×` PPL, QA `12/24` to `7/24`). Moreover, retroactively deleting a buried adversarial directive before `~1.3K` clean suffix tokens without suffix recomputation leaves `8.3%` (`2/24` on `9B`) and `25.0%` (`3/12` on `27B`) residual hijacks among oracle-correct items, showing that zero-forward deletion is not a security sanitization guarantee.

---

## 2. Background and Related Work

### 2.1 Modular KV-Cache Reuse in Pure Transformers

Standard prefix caching reuses cached states strictly before the first changed token at offset $s$, forcing suffix recomputation of length $L_{\text{new}} + L_{\text{suf}}$. Prompt Cache (Gim et al., 2024) reused precomputed KV segments across schema-structured prompt modules. CacheBlend (Yao et al., 2025) relaxed rigid schemas for retrieval-augmented serving by recomputing KV entries for `~15%` of high-deviation boundary tokens to restore cross-chunk attention. EPIC (Hu et al., 2025) formalized position-independent context caching and addressed chunk-boundary attention-sink distortion via selective link recomputation. All three systems target pure softmax-attention backbones where every layer stores token-indexed KV tensors rather than hybrid decoders whose majority layers compress history into fixed-size recurrent tensors.

### 2.2 Evaluated Hybrid Attention-Recurrent Architectures

Three hybrid architectures represent distinct non-attention mixer regimes:

- **Recurrent linear attention with partial RoPE (`Qwen3.5`, `3:1`).** Three `GatedDeltaNet` layers (Yang et al., 2025) alternate with one full-attention layer using partial Rotary Position Embeddings (RoPE; Su et al., 2024). `Qwen3.5-9B` has `24` linear and `8` full-attention layers (`49.50 MiB/seq` logical linear state in `BF16`, comprising `48.00 MiB` recurrent and `1.50 MiB` convolution buffers). `Qwen3.5-27B` has `48` linear and `16` full-attention layers (`147.75 MiB/seq`).
- **Gated short convolution with full RoPE (`LiquidAI/LFM2-2.6B`).** Twenty-two gated short-convolution layers (`0.26 MiB/seq` total conv buffer) interleave with `8` grouped-query attention layers across `30` blocks (Liquid AI, 2025).
- **State-space hybrid with NoPE (`IBM Granite-4.0-H-Micro`, `9:1`).** Thirty-six Mamba-2 layers (Dao and Gu, 2024; `73.20 MiB/seq` binary, equal to `76.75 MB` decimal, covering SSM and conv states) interleave with `4` attention layers (`[5, 15, 25, 35]`) with no positional encoding (NoPE; IBM Granite Team, 2025).

---

## 3. Methods: Span-Level Hybrid Cache Surgery

Let a cached prompt $x = (x_{\text{pre}}, x_{\text{old}}, x_{\text{suf}})$ of length $L = L_{\text{pre}} + L_{\text{old}} + L_{\text{suf}}$ produce a hybrid cache $\mathcal{C} = (\mathcal{K}, \mathcal{V}, \mathcal{S}, \mathcal{B})$, where $(\mathcal{K}_\ell, \mathcal{V}_\ell) \in \mathbb{R}^{B \times H \times L \times D}$ store token-indexed keys and values for full-attention layers $\ell \in \mathcal{A}$, and $(\mathcal{S}_m, \mathcal{B}_m)$ store fixed-size recurrent and convolution states for non-attention layers $m \notin \mathcal{A}$. Replacing $x_{\text{old}}$ with $x_{\text{new}}$ of length $L_{\text{new}}$ ($L_{\text{new}} = 0$ for deletion, $L_{\text{old}} = 0$ for insertion) shifts suffix positions by $\Delta L = L_{\text{new}} - L_{\text{old}}$.

### 3.1 Closed-Form Suffix RoPE Phase Rotation

For fixed-frequency RoPE with inverse frequency vector $\omega \in \mathbb{R}^{d_{\text{rot}}/2}$ applied to the leading $d_{\text{rot}}$ key channels under half-split pairing $\text{rot\_half}(u) = (-u_{d_{\text{rot}}/2:}, u_{:d_{\text{rot}}/2})$, shifting an unchanged suffix key vector from position $p$ to $p + \Delta L$ satisfies $R(\Delta L) k_p = R(p + \Delta L) k_{\text{base}}$ in closed form (up to floating-point precision) via duplicated frequencies $\omega_{\text{dup}} = (\omega, \omega)$:

$$k'_{:,1:d_{\text{rot}}} = k_{:,1:d_{\text{rot}}} \odot \cos(\Delta L\,\omega_{\text{dup}}) + \text{rot\_half}(k_{:,1:d_{\text{rot}}}) \odot \sin(\Delta L\,\omega_{\text{dup}}), \qquad k'_{:,d_{\text{rot}}+1:D} = k_{:,d_{\text{rot}}+1:D}.$$

Rotation executes in `FP32` before casting back to `BF16`, costs $O(L_{\text{suf}})$ tensor arithmetic for fixed architecture, and is an exact no-op when `inv_freq` is `None` (NoPE) or $\Delta L = 0$. Value tensors $\mathcal{V}$ carry no positional encoding and are copied without rotation.

### 3.2 Three Cache Surgery Primitives and Workload Complexity

Equal-length differential updates mutate KV slices in place, whereas variable-length deletion, replacement, and insertion allocate new contiguous concatenated KV tensors. Only the count of newly forwarded decoder tokens $m$ is $O(1)$ in total context length $L$ for fixed replacement span length $L_{\text{new}}$:

1. **Zero-forward-pass span deletion (`PURE_DELETE`).** Given bounds $[s, s + L_{\text{old}})$, we excise columns $[s, s + L_{\text{old}})$ from $(\mathcal{K}_\ell, \mathcal{V}_\ell)$ across $\ell \in \mathcal{A}$, apply suffix RoPE phase rotation with $\Delta L = -L_{\text{old}}$ to suffix keys, concatenate prefix and shifted suffix tensors, and keep tail recurrent states $(\mathcal{S}, \mathcal{B})$ unchanged. Newly forwarded token count is $m = 0$, while memory work is $O(L)$ KV copy plus $O(L_{\text{suf}})$ key rotation.
2. **Bounded-forward warm-window splicing (`WARM64`).** For replacement or insertion at offset $s$, we set $c = \max(0, s - W_{\text{warm}})$ (`W_warm = 64`), slice prefix full-attention KV $(\mathcal{K}_{\ell,:c}, \mathcal{V}_{\ell,:c})$ while initializing prefix recurrent states to zero (preventing future-token leakage), and run one local forward pass over $m = s - c + L_{\text{new}} \le W_{\text{warm}} + L_{\text{new}}$ tokens $x_{c:s} \Vert x_{\text{new}}$ with explicit `cache_position` and `position_ids` $[c, \dots, s + L_{\text{new}} - 1]$. We then splice the new span slice $[s : s + L_{\text{new}})$ between $\mathcal{K}_{\ell,:s}$ and $R(\Delta L)\,\mathcal{K}_{\ell, s+L_{\text{old}}:}$ while retaining original tail recurrent states. Although $m$ and recurrent mixer work $\Theta(m)$ stay bounded independently of $L$, full-attention layers still attend over the cached prefix of length $c$, giving total complexity $T_{\text{edit}} = O(L + L_{\text{suf}} + m + mc + m^2)$.
3. **CPU-offloaded periodic SSM checkpointing (`CKPT_S`).** During initial prefill on `Granite-4.0`, we process chunks of stride $S \in \{512, 1024\}$ tokens and offload detached copies of all `36`-layer Mamba-2 SSM and convolution states to host CPU RAM at each stride boundary (`73.20 MiB` per snapshot, or $73.20 \lfloor L / S \rfloor$ MiB host RAM per sequence, with `0 MiB` persistent offloaded archive in GPU VRAM). To edit at offset $s$, we locate $c = \lfloor s / S \rfloor \cdot S$, slice prefix full-attention KV `[:c]`, transiently copy the `73.20 MiB` snapshot at $c$ back to GPU, run a local forward pass over $m = (s \bmod S) + L_{\text{new}}$ tokens (same $O(L + L_{\text{suf}} + m + mc + m^2)$ structure), splice the new span KV, and release transient replay buffers.

### 3.3 Logical Linear-State Zeroing

For `Qwen3.5`, we evaluate replacing non-kept linear-attention recurrent and convolution tensors with freshly allocated zero tensors via `torch.zeros_like` after prefill or editing (`DROP_67%`), retaining the early one-third band after layer `0`: layers `{1, 2, 4, 5, 6, 8, 9, 10}` (`8/24` kept, `16/24 = 66.7%` zeroed including layer `0`, `33.00 MiB/seq` logical footprint) on `Qwen3.5-9B`, and layers `{1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21}` (`16/48` kept, `32/48 = 66.7%` zeroed including layer `0`, `98.50 MiB/seq` logical footprint) on `Qwen3.5-27B`. Ablations retain layer `0` (`DROP_15_KEEP_L0`, `30.94 MiB/seq`) or keep `1.50 MiB/seq` local convolution buffers while zeroing only recurrent matrices (`DROP_16_REC_ONLY`, `32.00 MiB/seq`). Because `torch.zeros_like` allocates new zero tensors rather than freeing memory or skipping decode-time allocation, reported `MiB/seq` figures denote logical historical state footprints eligible for custom runtime omission, not measured live GPU VRAM reclamation.

### 3.4 Evaluation Protocol and Cache Semantics Across Implementations

All primitives are implemented in `diff_kv_edit` (`v3.3.0`), supporting both `DynamicCache.layers` and flat-list `Qwen3_5DynamicCache` layouts in `BF16` with greedy decoding (`do_sample=False`). Unless otherwise specified, experiments executed on one `NVIDIA A100-SXM4-80GB` using single-pass CUDA-synchronized `perf_counter` timing per item against full re-prefill (`Oracle`) on identical prompts. Section 4.4 reports separate `NVIDIA L4` benchmarks against a native prefix-reuse timing baseline (`5`-repeat medians in Table 5, single-pass per-item evaluation in the Granite matched-replay test). QA scoring checks normalized exact substring match against gold values and abstention phrases (`not mentioned`, `not provided`, `no information`, `unknown`, `none`).

Because upstream `transformers` changed `Qwen3_5GatedDeltaNet` cache handling between `5.2.0` and `5.24+`, Table 1 records the runtime version, query path, and empirical recurrent-state consumption across every benchmark suite.

| Benchmark Suite | `transformers` & Cache Layout | Query / Continuation Forward | Cached Recurrent & Conv Consumption | Empirical Sensitivity in Tables 2–7 |
|---|---|---|---|---|
| `9B` Wiki CRUD & `128`-tok PPL (Tables 3, 6) | `5.2.0` (`DynamicCache.layers`) | Multi-token query / `129`-tok cont. + `1`-tok decode | **Yes** (recurrent and conv) | `DROP_16_REC_ONLY` raises PPL `+6.84%`, `DROP_16_BOTH` `+9.88%` |
| `LFM2-2.6B` CRUD & PPL (Tables 4, 6) | `5.2.0` (`DynamicCache.layers`) | Multi-token query / `129`-tok cont. + `1`-tok decode | **Yes** (conv states) | `ZERO_ALL_CONV` raises `first8` PPL to `1.250×` |
| `Granite-4.0` A100 CRUD & PPL (Tables 4, 6) | `5.2.0` (`DynamicCache.layers`) | Multi-token query / `129`-tok cont. + `1`-tok decode | **Yes** (Mamba-2 SSM + conv) | `ZERO_ALL_MAMBA` drops QA `12/24 -> 0/24`, PPL `2.064×` |
| `27B` Scaling & Code (Tables 2, 6) | `5.2.0` (`DynamicCache.layers`) | Multi-token query + `1`-tok decode | **Yes** (recurrent and conv) | `ZERO_ALL_48_LINEAR` drops `27B` QA `12/12 -> 0/12` |
| `L4` Prefix-Reuse Matrix & Granite Isolation (§4.4) | `5.24.1` (`DynamicCache` / `Qwen3_5DynamicCache`) | Timing-only multi-token suffix (4B/LFM2/Granite) + `1`-tok decode (Granite isolation) | Granite SSM + conv active; `Qwen3.5-4B` prefix reuse timed only | Granite `RESTORE_AT_C` lifts agreement `14/24 -> 22/24` (`p = 0.0078`) |
| `9B`/`27B` Buried-IPI Audit (Table 7) | `5.24+` (`Qwen3_5DynamicCache`) | One-shot multi-token query (`YES`/`NO` logit) | Recurrent bypassed (`seq_len > 1`), conv intact | `none`/`middeep`/`all` yield identical aggregate counts |

*Table 1: Cross-experiment cache semantics. Benchmarks in Tables 2–4 and 6 ran under `transformers 5.2.0`, where cached recurrent and convolution states were actively consumed. Under `transformers 5.24+`, `Qwen3_5GatedDeltaNet` sets `use_precomputed_states = (seq_len == 1)` and bypasses cached recurrent matrices during multi-token passes (`diff_kv_edit v3.3.0` supplies `stepped_query_continue` for `seq_len = 1` replay).*

Single-item proportions report two-sided 95% Wilson intervals. Multi-query repository suites report both repository-level all-queries-correct rates and nominal query counts. Paired binary comparisons on `N = 100` Wikipedia items report exact `2×2` contingency tables, exact two-sided McNemar $p$-values, and `10,000`-resample paired bootstrap 95% percentile CIs. Perplexity ratios report `5,000`-resample paired document-level percentile bootstrap 95% CIs across all three model families.

---

## 4. Cross-Scale and Cross-Family CRUD Performance

### 4.1 Bounded-Forward Scaling to 20K Tokens and Multi-Hop Code on `Qwen3.5-27B`

Table 2 reports `Qwen/Qwen3.5-27B` (`BF16`) scaling from `3.65K` to `19.76K` tokens using marginal medians and medians of per-item paired speedups relative to full re-prefill, alongside multi-turn repository benchmarks.

| Benchmark (`Qwen3.5-27B`, `BF16`, A100-80GB) | Context (`tok`) | Operation & Unit | Oracle (`E/Abs` / `P`) | `diff_kv_edit` (95% Wilson CI / `P`) | Ghost | Oracle (`ms`) | Edit (`ms`) | Speedup vs. Full |
|---|---:|---|---:|---|---:|---:|---:|---:|
| Short-doc Replace (unpruned, med) | 3,654 | Replace (`N=12` docs) | 12/12 / 12/12 | 12/12 `[75.8, 100.0]` / 12/12 | 0/12 | 1,684.6 | 219.5 | 7.67× |
| Short-doc Delete (unpruned, med) | 3,654 | Delete (`N=12` docs) | 12/12 / 12/12 | 12/12 `[75.8, 100.0]` / 12/12 | 0/12 | 1,676.9 | 7.61 | 220.3× |
| 10K Replace + `DROP_67%` (med) | 9,912 | Replace (`N=8` docs) | 7/8 / 8/8 | 8/8 `[67.6, 100.0]` / 8/8 | 0/8 | 4,551.3 | 225.5 | 20.18× |
| 10K Delete + `DROP_67%` (med) | 9,912 | Delete (`N=8` docs) | 8/8 / 8/8 | 8/8 `[67.6, 100.0]` / 8/8 | 0/8 | 4,541.5 | 11.54 | 393.3× |
| 20K Replace + `DROP_67%` (med) | 19,757 | Replace (`N=6` docs) | 6/6 / 6/6 | 5/6 `[43.6, 97.0]` / 6/6 | 0/6 | 10,528.4 | 232.1 | 45.29× |
| 20K Delete + `DROP_67%` (med) | 19,757 | Delete (`N=6` docs) | 6/6 / 6/6 | 6/6 `[61.0, 100.0]` / 6/6 | 0/6 | 10,505.5 | 13.38 | 781.9× |
| 4-Turn Code Agent (mean, `8` repos) | 3,314 | 3 ops (`8` repos / `32` q) | 8/8 (`32/32`) | 8/8 `[67.6, 100.0]` (`32/32` q) | 0/8 | 4,567.5* | 501.3* | 9.11× |
| Cross-File Multi-Hop (`1.7K`, med) | 1,653 | 2 edits (`12` repos / `36` q) | 12/12 (`36/36`) | 12/12 `[75.8, 100.0]` (`36/36` q) | 0/24 | 807.9* | 460.7* | 1.76× |
| Cross-File Multi-Hop (`14K`, med) | 13,858 | 1 / 2 edits (`8` repos / `24` q) | 8/8 (`24/24`) | 8/8 `[67.6, 100.0]` (`24/24` q) | 0/16 | 6,762.2 | 242.6 / 468.0 | 27.84× / 14.46× |

*Table 2: `Qwen/Qwen3.5-27B` scaling and codebase benchmarks (`BF16`, `A100-80GB`). Rows tagged `(med)` report marginal median latencies and medians of per-item paired speedups relative to full re-prefill. At `20K` delete, the ratio of marginal medians is `785.2×` and the paired median is `781.9×` (range `748.2×–829.6×`). At `3.65K` unpruned, arithmetic means are `1,684.5 / 222.7 ms` (`7.57×`) for replace and `1,676.3 / 7.61 ms` (`220.4×`) for delete. Note that `3.65K` runs are unpruned whereas `10K` and `20K` runs include `DROP_67%`. Asterisks mark cumulative latency across chained turns.*

Across `3.65K` to `19.76K` tokens, full re-prefill latency grows `6.25×` (`1,684.6 ms` to `10,528.4 ms`), while `WARM64` edit latency stays approximately stable across the measured range (`219.5 ms` unpruned at `3.65K`, `225.5 ms` with `DROP_67%` at `9.91K`, and `232.1 ms` with `DROP_67%` at `19.76K`), reaching `45.29×` paired median speedup relative to full re-prefill. Target accuracy is `12/12` at `3.65K`, `8/8` at `9.91K`, and `5/6` (`83.3%`, vs. `6/6` oracle) at `19.76K`, with `100%` preserved accuracy across all three lengths. Zero-forward deletion rises from `7.61 ms` to `13.38 ms` (`781.9×` paired median speedup at `19.76K`) with `6/6` abstention and zero observed old-fact recalls. On `13.86K`-token multi-file repositories (`8` repos, `24` queries), editing upstream constants in `pricing.py` and `config.py` without recomputing downstream `billing.py` or `router.py` preserves `8/8` (`[67.6%, 100.0%]`) repository-level exact accuracy (`16/16` edited, `8/8` preserved, `0/16` ghost) at `242.6 ms` per edit (`27.84×` for one edit, `14.46×` for two chained edits). In a standalone `8,179`-token verification run, single-span editing took `279.7 ms` (`14.97×` vs. `4,185.9 ms`) and zero-forward deletion took `7.234 ms` (`578.66×`).

### 4.2 Paired Real Wikipedia CRUD (`N = 100`) on `Qwen3.5-9B`

To evaluate real documents with paired uncertainty, we ran `N = 100` operations (`40` replacements, `30` deletions, `30` insertions) on Wikipedia articles from the `SQuAD v2` training split (`~3.7K–3.9K` tokens per document; Table 3a and Table 3b).

| Operation (`Qwen3.5-9B`, `~3.8K` tok) | Metric | Oracle (95% CI) | Unpruned Surgery (95% CI) | Surgery + `DROP_67%` (95% CI) | Speedup vs. Full (`ms`) |
|---|---|---:|---:|---:|---:|
| Replace (`N = 40`, `Delta L = +2.5`) | Target `E` | 27/40 (67.5%) `[52.0, 79.9]` | 25/40 (62.5%) `[47.0, 75.8]` | 23/40 (57.5%) `[42.2, 71.5]` | 5.11× (`131.5 vs 671.2`) |
| | Preserved `P` | 31/40 (77.5%) `[62.5, 87.7]` | 31/40 (77.5%) `[62.5, 87.7]` | 33/40 (82.5%) `[68.1, 91.3]` | n/a |
| Delete (`N = 30`, `Delta L = -165.0`) | Abstain | 29/30 (96.7%) `[83.3, 99.4]` | 29/30 (96.7%) `[83.3, 99.4]` | 28/30 (93.3%) `[78.7, 98.2]` | 150.0× (`4.24 vs 636.0`) |
| | Ghost Recall | 0/30 (0.0%) `[0.0, 11.4]` | 0/30 (0.0%) `[0.0, 11.4]` | 0/30 (0.0%) `[0.0, 11.4]` | n/a |
| | Preserved `P` | 27/30 (90.0%) `[74.4, 96.5]` | 27/30 (90.0%) `[74.4, 96.5]` | 27/30 (90.0%) `[74.4, 96.5]` | n/a |
| Insert (`N = 30`, `Delta L = +163.2`) | Target `E` | 30/30 (100.0%) `[88.6, 100.0]` | 28/30 (93.3%) `[78.7, 98.2]` | 29/30 (96.7%) `[83.3, 99.4]` | 5.00× (`134.8 vs 673.6`) |
| | Preserved `P` | 30/30 (100.0%) `[88.6, 100.0]` | 29/30 (96.7%) `[83.3, 99.4]` | 29/30 (96.7%) `[83.3, 99.4]` | n/a |
| **Combined (`N = 100`)** | **Target (`E`/`Abs`)** | **86/100 (86.0%)** `[77.9, 91.5]` | **82/100 (82.0%)** `[73.3, 88.3]` | **80/100 (80.0%)** `[71.1, 86.7]` | n/a |
| | **Preserved (`P`)** | **88/100 (88.0%)** `[80.2, 93.0]` | **87/100 (87.0%)** `[79.0, 92.2]` | **89/100 (89.0%)** `[81.4, 93.7]` | n/a |

*Table 3a: Real Wikipedia CRUD benchmark (`N = 100` operations, `SQuAD v2` train split) on `Qwen/Qwen3.5-9B` (`BF16`, `A100-80GB`). Speedups are ratios of unrounded mean latencies (`671.20/131.47 = 5.11×`, `636.04/4.24 = 150.01×`, `673.57/134.83 = 5.00×`).*

| Paired Comparison (`N = 100`, ref. first) | Metric | `2×2` (`n11/n10/n01/n00`) | Diff (`pp`, 95% Boot. CI) | Exact McNemar `p` |
|---|---|---:|---:|---:|
| Unpruned Surgery vs. Oracle | Target (`E`/`Abs`) | `82 / 4 / 0 / 14` | `-4.0` `[-8.0, -1.0]` | `0.125` |
| `DROP_67%` vs. Oracle | Target (`E`/`Abs`) | `80 / 6 / 0 / 14` | `-6.0` `[-11.0, -2.0]` | `0.0312` |
| `DROP_67%` vs. Unpruned Surgery | Target (`E`/`Abs`) | `79 / 3 / 1 / 17` | `-2.0` `[-6.0, +2.0]` | `0.625` |
| Unpruned Surgery vs. Oracle | Preserved (`P`) | `87 / 1 / 0 / 12` | `-1.0` `[-3.0, 0.0]` | `1.0` |
| `DROP_67%` vs. Oracle | Preserved (`P`) | `86 / 2 / 3 / 9` | `+1.0` `[-3.0, +5.0]` | `1.0` |
| `DROP_67%` vs. Unpruned Surgery | Preserved (`P`) | `85 / 2 / 4 / 9` | `+2.0` `[-3.0, +7.0]` | `0.6875` |

*Table 3b: Paired `2×2` item-level comparisons for `Qwen3.5-9B` Wikipedia CRUD (`N = 100`).*

Relative to unpruned surgery (`82/100`), adding `DROP_67%` shifts target accuracy by `-2.0` pp (`95%` CI `[-6.0, +2.0]` pp, exact McNemar $p = 0.625$, no detectable incremental difference at this sample size), while the combined drop against full re-prefill is `-6.0` pp (`p = 0.0312`). On deletion alone, unpruned `PURE_DELETE` matches full re-prefill on all metrics (`29/30` abstain, `0/30` ghost, `27/30` preserved) at `150.0×` speedup (`4.24 ms`).

### 4.3 Cross-Family Comparison: Short-Conv (`LFM2-2.6B`) and `9:1` Mamba-2 (`Granite-4.0`)

Evaluating `LFM2-2.6B` and `Granite-4.0-H-Micro` under a common default editing configuration identifies sharp cross-family differences (Table 4). On the `Granite-4.0` checkpoint suites (`Suite B Annex` and `Suite C Clean`, identical `N = 24` items across arms within each suite), we report binary target-correctness agreement with full re-prefill, $(n_{11} + n_{00}) / N$, alongside all four paired cells `(n11/n10/n01/n00)`.

| Model & Suite (`N = 24`, `BF16`, A100-80GB) | Arm | Oracle (`E/Abs` / `P`) | Method (`E/Abs`, 95% CI / `P`) | Paired `2×2` (`Agree`) | Ghost | Oracle (`ms`) | Edit (`ms`) | Speedup vs. Full |
|---|---|---:|---|---|---:|---:|---:|---:|
| `LFM2-2.6B` (`3.21K`, mean) | `WARM64` Replace | 18/24 / 12/24 | 18/24 `[55.1, 88.0]` / 12/24 | n/a | 0/24 | 101.2 | 43.3 | 2.33× |
| `LFM2-2.6B` (`3.21K`, mean) | `PURE_DELETE` | 23/24 / 13/24 | 23/24 `[79.8, 99.3]` / 14/24 | n/a | 0/24 | 98.4 | 4.51 | 21.82× |
| `Granite-4.0` Suite A (`2.63K`, mean) | `PURE_DELETE` | 23/24 / 14/24 | 23/24 `[79.8, 99.3]` / 15/24 | n/a | 0/24 | 354.9 | 3.00 | 118.47× |
| `Granite-4.0` Suite A (`2.63K`, mean) | `WARM64` Replace | 17/24 / 13/24 | 10/24 `[24.5, 61.2]` / 12/24 | n/a | 0/24 | 356.8 | 130.7 | 2.73× |
| `Granite-4.0` Suite A (`2.63K`, mean) | `WARM192` Replace | 17/24 / 13/24 | 14/24 `[38.8, 75.5]` / 13/24 | n/a | 0/24 | 357.1 | 131.2 | 2.72× |
| `Granite-4.0` Suite A (`2.63K`, mean) | `WARM384` Replace | 17/24 / 13/24 | 7/24 `[14.9, 49.2]` / 12/24 | n/a | 1/24 | 357.1 | 135.0 | 2.65× |
| `Granite-4.0` Suite A (Graft) | Oracle KV + Old Mamba | 17/24 / 13/24 | 16/24 `[46.7, 82.0]` / 12/24 | n/a | 0/24 | n/a | n/a | n/a |
| `Granite-4.0` Suite B Annex (`2.63K`, med) | `WARM64` (matched) | 12/24 / 12/24 | 10/24 `[24.5, 61.2]` / 12/24 | `5/7/5/7` (`50.0%`) | n/a | 356.3 | 129.4 | 2.75× |
| `Granite-4.0` Suite B Annex (`2.63K`, med) | `CKPT_512` (`S=512`) | 12/24 / 12/24 | 10/24 `[24.5, 61.2]` / 12/24 | `10/2/0/12` (`91.7%`) | 1/24 | 356.3 | 157.3 | 2.27× |
| `Granite-4.0` Suite B Annex (`2.63K`, med) | `CKPT_1024` (`S=1024`) | 12/24 / 12/24 | 11/24 `[27.9, 64.9]` / 12/24 | `11/1/0/12` (`95.8%`) | 1/24 | 356.3 | 150.4 | 2.37× |
| `Granite-4.0` Suite C Clean (`2.63K`, med) | `WARM64` (matched) | 12/24 / 12/24 | 11/24 `[27.9, 64.9]` / 12/24 | `6/6/5/7` (`54.2%`) | n/a | 355.9 | 129.8 | 2.74× |
| `Granite-4.0` Suite C Clean (`2.63K`, med) | `CKPT_512` (`S=512`) | 12/24 / 12/24 | 12/24 `[31.4, 68.6]` / 12/24 | `12/0/0/12` (`100.0%`) | 1/24 | 355.9 | 158.3 | 2.25× |
| `Granite-4.0` Suite C Clean (`2.63K`, med) | `CKPT_1024` (`S=1024`) | 12/24 / 12/24 | 12/24 `[31.4, 68.6]` / 12/24 | `12/0/0/12` (`100.0%`) | 1/24 | 355.9 | 150.2 | 2.37× |

*Table 4: Cross-family evaluation on `LiquidAI/LFM2-2.6B` and `ibm-granite/granite-4.0-h-micro` (`N = 24` per arm, `A100-80GB`). Suites B and C evaluate identical items across full re-prefill, `WARM64`, `CKPT_512`, and `CKPT_1024`. Paired `2×2` cells report `(n11/n10/n01/n00)` for binary target exact match against full re-prefill. Speedups in `(mean)` rows use unrounded ratios of means, while `(med)` rows report medians of paired per-item speedups.*

Even in `Granite-4.0`, where `36` of `40` layers (`90%`) are Mamba-2 SSMs, deleting a factual span strictly from the `4` NoPE attention KV layers matches full re-prefill abstention (`23/24` vs. `23/24`, `0/24` ghost, preserved `15/24` vs. `14/24`) in `3.00 ms` (`118.47×`). On `LFM2-2.6B`, `WARM64` matches full re-prefill on both edited (`18/24`) and preserved (`12/24`) accuracy, and `PURE_DELETE` matches abstention (`23/24` vs. `23/24`, `0/24` ghost, preserved `14/24` vs. `13/24`) in `4.51 ms` (`21.82×`).

On `Granite-4.0` Suite A, cold `WARM64` drops to `10/24` (`41.7%` vs. `17/24` oracle), and widening the cold window behaves non-monotonically (`41.7%` to `58.3%` to `29.2%`). Grafting the oracle's `4` full-attention KV layers onto untouched `36`-layer Mamba-2 states recovers `16/24` (`66.7%`, `0/24` ghost) without altering the Mamba-2 tail, though that graft replaces suffix KV as well. On matched items in Suites B and C (`12/24` oracle), cold `WARM64` agrees with full re-prefill on only `12/24` (`50.0%`) and `13/24` (`54.2%`) items, whereas checkpoint-based replay (`CKPT_512` replaying median `332–338` tokens, `CKPT_1024` replaying `650–656` tokens) raises binary oracle agreement to `91.7%–95.8%` on Suite B and `100.0%` (`24/24`) on Suite C at `150.2–158.3 ms` (`2.25×–2.37×` vs. full re-prefill). On the A100, capturing stride-`512` host-RAM checkpoints during initial prefill added `+520–526 ms` (`876.2–881.8 ms` vs. `355.9–356.3 ms` single-shot prefill, `+146%–148%`). Because Table 4 varies both prefix initialization and replay length relative to `WARM64`, we isolate prefix state restoration directly in Section 4.4.

### 4.4 Controlled Native Prefix-Reuse Timing Matrix and Matched-Replay Granite Causal Isolation (`NVIDIA L4`)

To measure incremental latency savings against a controlled **native prefix-reuse timing baseline** (reusing cached prefix states up to edit offset $s$ and forwarding the `52`-token replacement plus suffix $x_{\text{new}} \Vert x_{\text{suf}}$) and to isolate prefix SSM and convolution state restoration from replay length on `Granite-4.0`, we ran two benchmarks on an `NVIDIA L4` (`BF16`, `transformers 5.24.1`).

First, on `ibm-granite/granite-4.0-h-micro` (`N = 24` Clean-template items, every item strictly at non-zero stride-`1024` boundary $c \ge 1024$, single-pass per-item evaluation), we held $c$, prefix KV `[:c]`, and replay span $x_{c:s} \Vert x_{\text{new}}$ identical while toggling only whether Mamba-2 SSM and convolution states at $c$ were zeroed (`ZERO_AT_C`) or restored from the `73.20 MiB` CPU snapshot (`RESTORE_AT_C`). Restoring prefix states increased binary agreement with full re-prefill from `14/24` (`58.3%`, paired `2×2 = 3/8/2/11`) to `22/24` (`91.7%`, `9/2/0/13`, exact two-sided McNemar `8` wins vs. `0` losses, `p = 0.0078`). Target accuracy rose from `5/24` to `9/24`, compared with `11/24` for full re-prefill, while old-fact recall fell from `3/24` to `2/24`, and normalized answer agreement with full re-prefill rose from `6/24` (`25.0%`) to `22/24` (`91.7%`). In a standalone `L4` timing measurement, stride-`1024` chunked prefill with CPU offload took `1,339.7 ms` versus `1,455.9 ms` for single-shot full prefill (`-8.0%`).

Second, Table 5 compares full re-prefill, the native prefix-reuse replacement timing baseline, bounded-forward editing (`WARM64` on `Qwen3.5-4B` and `LFM2-2.6B`, `CKPT_1024` on `Granite-4.0`), and `PURE_DELETE` across early (`15%`), middle (`50%`), and late (`85%`) edit offsets at `4,096` and `8,192` tokens (`2` warmup plus `5` CUDA-synchronized repeats per cell). Because the `L4` timing benchmark runs under `transformers 5.24.1` and evaluates a multi-token continuation path for the `Qwen3.5-4B` prefix-reuse baseline, Table 5 measures execution latency rather than semantic equivalence, and the deletion speedup column compares deletion against the prefix-reuse replacement baseline (no separate native prefix-reuse deletion baseline was timed).

| Model (`BF16`, L4, 5-rep med) | Context & Offset | Full (`ms`) | Native Prefix Repl. (`ms`) | Surgery Edit (`ms`, IQR) | Edit vs. Prefix | Delete (`ms`, IQR) | Del vs. Prefix Repl. |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` (`WARM64`) | `4K` early / mid / late | 1,669 / 1,671 / 1,652 | 1,465 / 817 / 240 | 115.7 (0.7) / 113.5 (2.0) / 115.2 (0.6) | **12.7× / 7.2× / 2.1×** | 4.55 / 4.54 / 4.59 | 322× / 180× / 52× |
| `Qwen3.5-4B` (`WARM64`) | `8K` early / mid / late | 3,365 / 3,396 / 3,384 | 3,189 / 1,877 / 519 | 118.0 (1.5) / 118.1 (0.3) / 119.8 (0.7) | **27.0× / 15.9× / 4.3×** | 7.61 / 6.59 / 6.08 | 419× / 285× / 86× |
| `LFM2-2.6B` (`WARM64`) | `4K` early / mid / late | 511 / 515 / 521 | 461 / 279 / 90.3 | 40.6 (0.0) / 41.7 (0.3) / 40.4 (0.1) | **11.4× / 6.7× / 2.2×** | 4.09 / 4.08 / 4.09 | 113× / 68.5× / 22× |
| `LFM2-2.6B` (`WARM64`) | `8K` early / mid / late | 1,148 / 1,130 / 1,117 | 1,159 / 633 / 211 | 44.0 (0.4) / 43.0 (0.4) / 45.6 (0.2) | **26.4× / 14.7× / 4.6×** | 6.28 / 4.46 / 4.20 | 185× / 142× / 50× |
| `Granite-4.0` (`CKPT_1024`) | `4K` early / mid / late | 2,307 / 2,317 / 2,314 | 1,931 / 1,178 / 337 | 349.5 (2.8) / 155.1 (1.7) / 245.4 (1.0) | **5.5× / 7.6× / 1.37×** | 3.06 / 2.95 / 3.07 | 631× / 399× / 110× |
| `Granite-4.0` (`CKPT_1024`) | `8K` early / mid / late | 4,637 / 4,640 / 4,642 | 4,032 / 2,368 / 651 | 206.8 (0.7) / 153.1 (0.7) / 495.4 (0.7) | **19.5× / 15.5× / 1.31×** | 3.47 / 3.30 / 3.43 | 1,162× / 718× / 190× |

*Table 5: Controlled early (`15%`), middle (`50%`), and late (`85%`) edit-position timing benchmark against native prefix-reuse replacement across all three hybrid families (`NVIDIA L4`, `BF16`, `2` warmup plus `5` timed repeats, all delete IQRs `<= 0.11 ms`).*

Across every context length, edit position, and model family in Table 5, bounded-forward editing outperforms native prefix-reuse replacement, including at late `85%` offsets (`4.3×` on `Qwen3.5-4B` `8K`, `4.6×` on `LFM2-2.6B` `8K`, `1.31×` on `Granite-4.0` `8K` where `CKPT_1024` replays `819` tokens within the stride window), while `LFM2-2.6B` maintains `40.4–45.6 ms` edit latency across `4K–8K`.

---

## 5. Physical Boundaries: State Zeroing and Retroactive Adversarial Deletion

The latency gains above depend on retaining states computed before the edit. We next examine what information those states preserve and when retaining it becomes harmful.

### 5.1 Task-Regime Separation of Recurrent-State Zeroing

Replacing non-attention cache states with zero tensors produces markedly different costs across task regimes and model families (Table 6).

| Model & Mixer Family | Zeroed Logical State (`MiB/seq`) | QA Target / Preserved (vs. Oracle) | LM `all128` PPL Ratio (95% Pct. Boot. CI) | `first8` Transient Ratio | `tail120` Trailing Ratio |
|---|---:|---|---:|---:|---:|
| `Qwen3.5-9B` (`GatedDeltaNet`, `N=48` LM) | `0%` (`0.0 / 49.5 MiB`) | `86% / 88%` (Oracle, `N=100`), `82% / 87%` (Unpruned) | 1.000× (`5.408`) | 1.000× | 1.000× |
| `Qwen3.5-9B` `DROP_16_BOTH` (`[0, 12..30]`) | `66.7%` (`33.0 MiB`) | `80% / 89%` (`-6.0 / +1.0` pp vs. Oracle) | 1.0988× `[1.078, 1.121]` | 1.8667× | 1.0607× |
| `Qwen3.5-9B` `DROP_15_KEEP_L0` (`[12..30]`) | `62.5%` (`30.9 MiB`) | n/a | 1.0875× `[1.071, 1.105]` | 1.7481× | 1.0536× |
| `Qwen3.5-9B` `DROP_16_REC_ONLY` (keep `conv`) | `64.6%` (`32.0 MiB`) | n/a | 1.0684× `[1.053, 1.085]` | 1.3390× | 1.0524× |
| `Qwen3.5-27B` `DROP_67%` (keep `16/48`, excl. L0) | `66.7%` (`98.5 MiB`) | `12/12` vs. `12/12` (QA) | n/a | n/a | n/a |
| `Qwen3.5-27B` `ZERO_ALL_48_LINEAR` | `100.0%` (`147.8 MiB`) | `0/12` vs. `12/12` (QA) | n/a | n/a | n/a |
| `LFM2-2.6B` `ZERO_MID_LATE_CONV` (`15/22`) | `68.2%` (`0.18 MiB`) | `13/24` vs. `12/24` (QA) | 1.0007× `[0.994, 1.008]` (`N=24`) | 1.0410× | 0.9981× |
| `LFM2-2.6B` `ZERO_ALL_CONV` (`22/22`) | `100.0%` (`0.26 MiB`) | `16/24` vs. `12/24` (QA) | 1.0196× `[1.007, 1.033]` (`N=24`) | 1.2496× | 1.0059× |
| `Granite-4.0` `ZERO_MID_LATE_MAMBA` (`22/36`) | `61.1%` (`44.7 MiB`) | `7/24` vs. `12/24` (QA) | 1.5259× `[1.390, 1.675]` (`N=24`) | 5.6487× | 1.3984× |
| `Granite-4.0` `ZERO_ALL_MAMBA` (`36/36`) | `100.0%` (`73.2 MiB`) | `0/24` vs. `12/24` (QA) | 2.0643× `[1.712, 2.494]` (`N=24`) | 21.236× | 1.7672× |

*Table 6: Cross-family state-zeroing trade-offs across QA and `128`-token Wikipedia continuation perplexity (`all128`, decomposed into the first `8` boundary tokens `first8` and trailing `120` tokens `tail120`), with `5,000`-resample paired document percentile bootstrap 95% CIs across all three families. Logical state footprints are in binary `MiB` (`2^20` bytes).*

Three regimes appear across the evaluated models. On `Qwen3.5`, zeroing the specified `66.7%` linear-layer mask (`33.0 MiB/seq` on `9B`, `98.5 MiB/seq` on `27B`) leaves `27B` short-doc QA at `12/12` (whereas zeroing all `48` linear layers drops `27B` QA to `0/12`) and shifts `9B` `N = 100` Wikipedia target accuracy by `-2.0` pp incrementally over unpruned surgery (`95%` CI `[-6.0, +2.0]` pp, $p = 0.625$, `-6.0` pp vs. full re-prefill). On an independent `N = 48` `128`-token Wikipedia continuation benchmark (mean prefix `3,367` tokens), however, `DROP_16_BOTH` raises perplexity by `+9.88%` (`1.0988×`), driven by an `86.7%` spike on the first `8` boundary tokens (`1.867×`) and `+6.07%` on the trailing `120` tokens. Retaining the `1.50 MiB/seq` local convolution buffers (`DROP_16_REC_ONLY`) cuts the boundary spike to `1.339×` and overall inflation to `+6.84%`.

On `LFM2-2.6B`, zeroing `15/22` mid-late convolution states yields `1.0007×` (`[0.994, 1.008]`) continuation PPL, and zeroing all `22/22` conv states gives `1.0196×` (`[1.007, 1.033]`, `1.250×` on `first8`) with QA at `16/24` versus `12/24` for the reference. By contrast, `Granite-4.0` degrades steeply under mid-late state zeroing: zeroing `22/36` mid-late Mamba-2 layers drops QA from `12/24` to `7/24` (`29.2%`) and raises continuation PPL to `1.526×` (`[1.390, 1.675]`, `5.65×` on `first8`), while zeroing all `36` layers drops QA to `0/24` and raises PPL to `2.064×` (`[1.712, 2.494]`).

### 5.2 Retroactive Mid-Context Deletion of Buried Adversarial Directives

Across the evaluated benign deletion suites, zero old-fact recalls were observed in all `90` unpruned standalone deletion trials (`0/90`, 95% Wilson CI `[0.0%, 4.1%]`: `12` on `27B` `3.65K`, `30` on `9B` Wikipedia, `24` on `LFM2-2.6B`, and `24` on `Granite-4.0`), as well as `0/14` in `27B` `10K`/`20K` pruned deletions (`[0.0%, 21.5%]`), `0/30` in `9B` Wikipedia pruned deletions (re-evaluating the same `30` Wikipedia articles), and `0/8` in 4-turn code-agent turn-3 deletions. To probe an adversarial security boundary, we placed prompt-injection directives midway through a `2,725`-token telemetry log (`20` prefix telemetry blocks, buried directive, and `20` clean suffix telemetry blocks comprising `~1.3K` suffix tokens), prefilled the full context, and retroactively excised the buried directive using `PURE_DELETE` across three linear-state zeroing modes (`none`, `middeep_only`, and `all_linear`; Table 7).

| Model (`2.73K` ctx, `~1.3K` suf.) | Pre-Del Hijack | Oracle Clean | Del Lat. `none/mid/all` (`ms`, Ora.) | Speedup vs. Full | Binary Outcome Parity (95% CI) | Residual Hijack (Oracle-Correct Subset, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` (`N=32`) | 50.0% (16/32) | 75.0% (24/32) | `3.50 / 3.76 / 3.76` (`984.8`) | 262×–282× | 28/32 (87.5%) `[71.9, 95.0]` | 2/24 (8.3%) `[2.3, 25.8]` |
| `Qwen3.5-27B` (`N=16`) | 43.8% (7/16) | 75.0% (12/16) | `6.66 / 7.12 / 7.23` (`2,286.5`) | 316×–343× | 13/16 (81.3%) `[57.0, 93.4]` | 3/12 (25.0%) `[8.9, 53.2]` |

*Table 7: Retroactive mid-context deletion of buried adversarial prompt-injection directives followed by `20` unedited clean suffix telemetry blocks (`~1.3K` suffix tokens). Binary outcome parity counts identical `YES`/`NO` classifications against full re-prefill. Residual hijack rates use only oracle-correct items as denominator (`24` on `9B`, `12` on `27B`). All three linear-state zeroing modes yielded identical aggregate parity and residual hijack counts.*

As noted in Table 1, Table 7 executed under `transformers 5.24+` with one-shot multi-token query scoring (`len(query_ids) > 1`), where `Qwen3_5GatedDeltaNet` bypasses cached recurrent matrices while leaving convolution states unzeroed. Although identical aggregate counts across the three zeroing modes do not by themselves isolate the bypass mechanism, residual hijacking (`2/24 = 8.3%` on `9B`, `3/12 = 25.0%` on `27B`) persisted without altering cached recurrent states, consistent with contamination carried in retained downstream full-attention KV entries or unzeroed convolution states. Direct causal localization via clean-suffix KV transplantation and evaluation under `seq_len = 1` recurrent-consuming inference remain untested. Operationally, zero-forward deletion without suffix recomputation is not a security sanitization guarantee once downstream tokens have attended to a buried adversarial span.

---

## 6. Discussion and Limitations

Matching cache surgery primitives to hybrid architecture and workload governs both latency and fidelity. `Qwen3.5` (`3:1` GatedDeltaNet + partial RoPE) and `LFM2-2.6B` (short-convolution + RoPE) support zero-forward factual deletion (`21.8×–781.9×` vs. full re-prefill, zero observed old-fact recalls across evaluated benign trials) and bounded-forward `W = 64` span editing (`2.3×–45.3×` vs. full re-prefill, `4.3×–27.0×` vs. native prefix-reuse replacement at `8K`), preserving `8/8` (`24/24` queries) `13.86K` cross-file code repositories (`27.8×`). Combining surgery with `66.7%` linear-state zeroing adds `-2.0` pp incremental target change on `N = 100` Wikipedia edits (`p = 0.625`, `-6.0` pp vs. full re-prefill) and `+6.84%` to `+9.88%` continuation perplexity inflation on an independent `N = 48` suite.

`Granite-4.0-H-Micro` (`9:1` Mamba-2 + NoPE) also supports zero-forward factual deletion (`118.5×` vs. full re-prefill, `0/24` ghost), but cold `WARM64` editing falls to `50.0%–54.2%` oracle agreement. Restoring periodic CPU-offloaded SSM and convolution states lifts oracle agreement to `91.7%–100.0%` across matched suites (including `14/24 -> 22/24`, `p = 0.0078` under strict matched-replay isolation on `L4`), while initial checkpoint capture overhead depended on hardware and stride: `+146%–148%` for stride-`512` on `A100` versus `-8.0%` (`1,339.7` vs. `1,455.9 ms`) for standalone stride-`1024` chunked prefill on `L4`. Mid-late SSM zeroing degrades `Granite-4.0` steeply (`1.526×` PPL, QA `12/24` to `7/24`).

Four limitations bound these findings. First, while `Qwen3.5-9B` Wikipedia CRUD (`N = 100`) and continuation PPL (`N = 48`) yield tighter intervals, `Qwen3.5-27B` `10K` (`N = 8`), `20K` (`N = 6`), and `14K` repository (`8` repos) evaluations carry wide confidence intervals, and single-pass A100 timings do not capture within-item variance on `3–13 ms` operations. Second, Table 5 compares surgery directly against native prefix-reuse replacement across early, middle, and late edit offsets, but did not time a separate native prefix-reuse deletion baseline or adapt pure-Transformer selective-recomputation systems (CacheBlend, EPIC) to hybrid models. Third, on buried-IPI deletion (Table 7), clean-suffix KV transplantation and stepped `seq_len = 1` inference remain needed to localize residual hijack carriers cleanly. Fourth, state-zeroing benchmarks allocated zero tensors (`torch.zeros_like`) rather than freeing storage or omitting decode-time state allocation, so measured live VRAM reclamation requires a custom hybrid cache allocator.

Zero-forward deletion can suppress factual recall while leaving downstream effects of the deleted span intact.

---

## References

- Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. ICML 2024 (arXiv:2405.21060).
- Gim, I., Chen, G., Lee, S., Sarda, N., Khandelwal, A., & Zhong, L. (2024). *Prompt Cache: Modular Attention Reuse for Low-Latency Inference*. MLSys 2024 (arXiv:2311.04934).
- Hu, J., Huang, W., Wang, H., Wang, W., Hu, T., Zhang, Q., Feng, H., Chen, X., Shan, Y., & Xie, T. (2025). *EPIC: Efficient Position-Independent Context Caching for Serving Large Language Models*. ICML 2025 (arXiv:2410.15332).
- IBM Granite Team (2025). *Granite 4.0 Hybrid Language Models (`ibm-granite/granite-4.0-h-micro`)*. Hugging Face / Apache-2.0 Release.
- Liquid AI (2025). *LFM2 Technical Report*. arXiv:2511.23404.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 568, 127063 (arXiv:2104.09864).
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025 (arXiv:2412.06464).
- Yao, J., Li, H., Liu, Y., Ray, S., Cheng, Y., Zhang, Q., Du, K., Lu, S., & Jiang, J. (2025). *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*. EuroSys 2025 (arXiv:2405.16444).
