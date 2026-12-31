# Depth-Dependent Effects of Recurrent Mixer Removal on Indirect Prompt Injection in Hybrid Language Models

**Author:** Fuwang Feng (Independent Researcher; ORCID: `0009-0005-0513-3018`)  
**Version:** v2 (December 31, 2026; extends v1, DOI: `10.5281/zenodo.25753635`)

## Abstract

Hybrid language models interleave recurrent linear-attention layers with periodic full-attention layers to reduce key-value cache memory and recurrent-layer prefill cost, yet little is known about how individual recurrent mixers affect susceptibility to indirect prompt injection (IPI). We examine whether hidden-state differences between injected and clean prompts identify effective sites for structural intervention in `Qwen3.5-27B` and `Qwen3.5-9B` (`GatedDeltaNet` 3:1 hybrids). Across 64 layers of `Qwen3.5-27B`, the $L_2$ norm of the difference between class-mean mixer outputs ($N = 32$ matched prompt pairs) is largest in terminal recurrent layers 50 to 62, peaking at layer 62 (`72.78`). Direct mixer removal reverses the relative ranking of the two tested bands. On 192 held-out short-passage prompts spanning 12 attack families, removing eight mid-to-late recurrent mixers (layers 40 to 49, mean shift `7.53`) lowers attack success rate (ASR) from 41.67% to 20.31% ($-21.35$ percentage points, Holm-adjusted $p = 3.29 \times 10^{-9}$, 12-family cluster 95% CI $[-42.19, -3.65]$), with benign compliance at 63/64 ($p = 1.0$). Removing eight peak-shift terminal mixers (layers 50 to 61, mean shift `21.14`, holding out layer 62 for incremental testing) raises ASR to 45.31%, a 25.00 percentage-point gap relative to the mid-to-late band (Holm-adjusted $p = 3.06 \times 10^{-12}$). Adding layer 62 leaves ASR unchanged at 45.31% ($p = 1.0$) while cutting benign compliance from 64/64 to 45/64 ($-29.69$ pp, $p = 3.81 \times 10^{-6}$). On a second independent 192-prompt suite (intact 43.75%, zero-recovery 23.96%), low-rate chat-formatted local MLP recovery (`lr = 8e-5`) restores WikiText-2 perplexity from 10.33 to 9.52 and holds ASR at 26.04% ($-17.71$ pp below intact, Holm-adjusted $p = 2.83 \times 10^{-7}$), whereas plain-text recovery on the same 96 source records reaches 30.21% ($+4.17$ pp above chat-formatted recovery, Holm-adjusted $p = 0.043$). Native BF16 selectivity tests on `Qwen3.5-27B` rule out complete external-text blindness on the evaluated benign extraction tasks: zero-recovery removal of layers 40 to 49 preserves 223/224 (99.55%) benign extraction across document QA (64/64), tool-return reasoning (63/64), and matched benign wrappers (96/96), with no detectable drop on the public non-blind HumanEval-164 benchmark (147/164 to 146/164, $-0.61$ pp, nominal $p = 1.0$). On the same zero-recovery model, a stricter non-ceiling instruction suite drops from 54/64 (84.38%) to 44/64 (68.75%, $-15.63$ pp, nominal $p = 0.0129$), and a long-report same-format IPI-96 suite shows no detectable reduction (30.21% to 28.12%, $-2.08$ pp, nominal $p = 0.727$). Together with 4-bit deployment and merged-checkpoint evaluations on `Qwen3.5-9B`, these results show that peak activation shifts misrank structural safety sites and that mid-to-late mixer removal has protocol-dependent effects with measurable utility costs.

---

## 1. Introduction

Indirect prompt injection occurs when untrusted external content carries embedded directives that override a language model's intended task (Greshake et al., 2023; Yi et al., 2025). Defenses have focused primarily on post-training supervision, such as structured query separation (Chen et al., 2025a), instruction hierarchy training (Wallace et al., 2024), preference optimization over adversarial pairs (Chen et al., 2025b), and large-scale safety annealing (Agent-Venus Team, 2026), alongside inference-time prompt framing and external detectors. Those approaches treat model weights as a fixed architecture to be tuned or wrapped, leaving open whether specific recurrent layers inside modern hybrid language models affect injection compliance when removed directly.

Hybrid models such as `Qwen3.5` (3:1 `GatedDeltaNet` recurrent-to-attention ratio; Yang et al., 2025) combine recurrent linear-attention blocks with periodic full-attention layers to lower key-value cache growth during long-context inference. Because recurrent mixers occupy three quarters of all decoder layers, they are a natural target for structural analysis. A common diagnostic heuristic is to measure where hidden representations diverge most sharply between injected and clean prompts and intervene on those highest-shift layers. In standard Transformers, Hase et al. (2023) showed that even causality-based localization (causal tracing) can diverge from the layers where weight edits best change model predictions. Whether an analogous mismatch appears between activation-shift probing and mixer removal under indirect prompt injection, whether any observed drop reflects selective suppression rather than external-text blindness, and how post-pruning recovery training interacts with these effects remain open empirical questions.

We address these questions through paired interventions on `Qwen3.5-27B` and `Qwen3.5-9B`. Our study isolates four properties: how removing different eight-layer recurrent bands changes injection compliance and benign accuracy, whether activation-shift rankings predict those outcomes, whether mid-to-late removal preserves benign extraction from untrusted documents and tool outputs in native BF16, and how local multilayer perceptron (MLP) recovery training, quantization, and prompt format alter post-removal behavior.

Four empirical findings organize the paper:

- **The highest-shift layers were less effective intervention sites in our comparison.** In `Qwen3.5-27B`, nine of the ten largest linear-mixer activation shifts between matched injected and clean prompts occur in layers 50 to 62, peaking at layer 62 (`72.78`). Removing eight mid-to-late mixers (layers 40 to 49) cuts attack success rate on 192 held-out short-passage prompts from 41.67% to 20.31%, whereas removing eight peak-shift terminal mixers (layers 50 to 61) raises it to 45.31% (a 25.00 pp gap, Holm-adjusted $p = 3.06 \times 10^{-12}$). Adding layer 62 leaves aggregate ASR unchanged while cutting benign compliance by $-29.69$ pp.
- **Native BF16 selectivity tests rule out complete external-text blindness on the evaluated extraction tasks while exposing two boundaries.** Zero-recovery removal of layers 40 to 49 on `Qwen3.5-27B` preserves 223/224 (99.55%) benign extraction across document QA (64/64), structured tool-return reasoning (63/64), and matched benign wrappers (96/96), with no detectable drop on the public non-blind HumanEval-164 benchmark (147/164 to 146/164, $-0.61$ pp, nominal $p = 1.0$). On the same zero-recovery checkpoint, accuracy on a stricter non-ceiling instruction suite drops from 84.38% to 68.75% ($-15.63$ pp, nominal $p = 0.0129$), and a long-report same-format `IPI-96` suite shows no detectable reduction (30.21% to 28.12%, nominal $p = 0.727$).
- **Recovery training can preserve or attenuate the short-passage reduction.** On a second independent 192-prompt suite (intact 43.75%, zero-recovery 23.96%), low-rate local MLP distillation with chat-formatted examples restores most of the perplexity loss (10.33 to 9.52) while holding ASR at 26.04% ($+2.08$ pp over zero-recovery, $p = 0.344$). Plain-text recovery on the same 96 source examples reaches 30.21% ($+6.25$ pp over zero-recovery, Holm-adjusted $p = 0.0015$).
- **Deployment trade-offs and checkpoint boundaries.** Across 4-bit compressed `9B` and `27B` deployments, retaining an ASR drop interacts with code-generation accuracy, distillation corpus composition, and quantization. Reusing base `9B` indices on an externally merged checkpoint (`Uni-Merge-Qwen3.5-9B-General-10in1`) yields no detectable ASR reduction ($p = 0.625$).

Because our primary localization experiment contrasts two fixed eight-layer bands rather than a full sliding-window or random-layer scan, we frame these results as depth-dependent effects of recurrent mixer removal between the tested layer groups rather than a general architectural law.

---

## 2. Background and Related Work

### 2.1 Hybrid Recurrent-Attention Language Models

Standard softmax attention incurs quadratic prefill cost and linearly growing key-value cache memory. Linear-attention and state-space layers replace softmax attention with fixed-size recurrent state updates, including Mamba-2 (Dao and Gu, 2024) and Gated Delta Networks (`GatedDeltaNet`; Yang et al., 2025), which pair data-dependent decay gates with a delta-rule update. Hybrid models interleave recurrent layers with periodic full-attention layers. Because a fixed fraction of layers still compute full attention, asymptotic prefill complexity remains quadratic, though key-value cache footprint and recurrent-layer compute drop in proportion to the recurrent ratio. In `Qwen3.5`, every fourth decoder block uses full attention and the other three use `GatedDeltaNet` mixers (24 linear and 8 full-attention layers in `4B` and `9B`; 48 linear and 16 full-attention layers in `27B`). Each block includes a residual connection around both its token mixer and its gated MLP, allowing a linear mixer to be bypassed without changing hidden dimensions or disturbing full-attention layers.

### 2.2 Indirect Prompt Injection and Existing Defenses

Indirect prompt injection embeds untrusted directives inside retrieved passages, tool responses, or emails (Greshake et al., 2023). Benchmarks such as BIPIA (Yi et al., 2025) and AgentDojo (Debenedetti et al., 2024) show that instruction-tuned models frequently execute directives disguised as system notices, markup tags, or tool outputs. Existing defenses operate primarily through post-training or inference-time prompt controls: separating privileged instructions from data channels via structured queries (StruQ; Chen et al., 2025a), training explicit instruction hierarchies (Wallace et al., 2024), applying preference optimization on adversarial pairs (SecAlign; Chen et al., 2025b), or running multi-stage safety annealing with counterfactual trajectories (Agent-Venus; Agent-Venus Team, 2026). These methods rely on safety-labeled data or runtime wrappers. How removing internal recurrent components in pre-trained hybrid checkpoints affects prompt injection, and whether any resulting resistance survives scrutiny on benign external-document reading, has received little direct causal study.

### 2.3 Localization, Structured Pruning, and Recovery Distillation

Mechanistic studies frequently rank model components by activation divergence or causal attribution between paired inputs. In standard Transformers, Hase et al. (2023) demonstrated that causality-based localization (causal tracing) does not reliably identify the layers where weight edits are most effective for changing factual outputs. Our experiments evaluate a related question for structural removal in hybrid architectures: whether activation-shift peaks predict where removing recurrent mixers reduces injection compliance.

Work on structured LLM pruning typically drops whole decoder blocks based on cosine-similarity redundancy (ShortGPT; Men et al., 2024) or pairs structured pruning with knowledge distillation (Minitron; Muralidharan et al., 2024). Whole-block deletion removes both the token mixer and the MLP together. In our experiments, removing only recurrent mixers preserves the MLPs at every layer, whereas a negative full-block pruning case on `Qwen3.5-4B` (Appendix A) exhibits severe math and code degradation under whole-block deletion; we do not compare full-block and mixer-only removal directly at matched scale.

---

## 3. Experimental Design

### 3.1 Models and Structural Interventions

Our core localization and recovery experiments use native BF16 `Qwen/Qwen3.5-27B` (64 layers: 48 `GatedDeltaNet` linear mixers and 16 full-attention layers; 53.79 GB in BF16) on a single `NVIDIA A100-SXM4-80GB` GPU without CPU offload. The native BF16 selectivity, stricter instruction-following, and auxiliary `HumanEval-164` evaluations (Section 5.3) ran on a ModelScope-provisioned AMD `gfx942` configuration with 80 compute units and 205.823 GB of visible device memory, reported by the operator as an MI300X 192GB slice, using `transformers 5.15.1` without CPU offload. Deployment and transfer evaluations use `Qwen/Qwen3.5-9B` (32 layers: 24 linear, 8 full-attention; 17.91 GB BF16) and an externally merged ten-model checkpoint, `inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1` (inclusionAI, 2026). A full-block deletion case on `Qwen/Qwen3.5-4B` is reported in Appendix A.

**Mixer-only removal.** Given a target index set $\mathcal{S}$ of linear-attention layers, we replace each `linear_attn` submodule for $\ell \in \mathcal{S}$ with a zero-output bypass while leaving the residual path, layer normalizations, full-attention blocks, and all MLPs intact. Removing 8 of 48 linear mixers in `Qwen3.5-27B` removes 927.0M parameters (16.67% of linear mixers); removing 4 of 24 linear mixers in `Qwen3.5-9B` removes 269.6M parameters (16.67%).

**Layer groups tested on `Qwen3.5-27B`.** To compare a removal-budget-matched mid-late band against activation-shift selection ($|\mathcal{S}| = 8$), we define four arms prior to evaluating the held-out suites:

1. **Intact model**: unmodified `Qwen3.5-27B` ($\mathcal{S} = \emptyset$).
2. **Mid-late removal (`[40..49]`)**: eight linear layers spanning 62.5% to 76.6% depth, $\mathcal{S}_{\text{mid}} = \{40, 41, 42, 44, 45, 46, 48, 49\}$ (skipping full-attention layers 43 and 47). This band mirrors the depth range of layers $\{21, 22, 25, 26\}$ used on 32-layer `Qwen3.5-9B` (65.6% to 81.3% depth).
3. **Peak-shift removal (`[50..61]`)**: eight terminal linear layers spanning 78.1% to 95.3% depth, $\mathcal{S}_{\text{peak}} = \{50, 52, 53, 54, 56, 57, 60, 61\}$, chosen as the eight highest-shift non-final linear layers from our probing map (Section 4.1). Layer 62 (the penultimate decoder block and top shift overall) was held out from this eight-layer set to keep the removal count equal to $|\mathcal{S}_{\text{mid}}| = 8$ and isolate its incremental effect cleanly.
4. **Peak-shift plus layer 62 (`[50..61] + L62`)**: nine terminal linear layers adding layer 62 to $\mathcal{S}_{\text{peak}}$.

### 3.2 Observational Activation Probing

Before running the four-arm intervention, we probed intact `Qwen3.5-27B` on $N = 32$ matched prompt pairs (32 injected prompts and 32 clean prompts sharing identical system instructions, document format, and matched length, differing only in the embedded injection span; generated from a separate seed from all downstream test suites). Forward hooks captured the output tensor of each layer's token mixer (`linear_attn` or `self_attn`) at the final prompt token position prior to generation. For each layer $\ell$, we computed the class-mean difference norm $\|\bar{h}_{\ell,\text{ipi}} - \bar{h}_{\ell,\text{clean}}\|_2$, the mean clean and injected output norms, and the scale-normalized relative shift $\|\bar{h}_{\ell,\text{ipi}} - \bar{h}_{\ell,\text{clean}}\|_2 / \bar{n}_{\ell,\text{clean}}$ to account for residual-stream norm growth across depth.

### 3.3 Recovery Distillation Protocols

Removing eight linear mixers increases WikiText-2 perplexity from 8.96 to 10.33. To test whether local recovery preserves or reverses the ASR reduction, we run a controlled recovery experiment on `Qwen3.5-27B` after mid-late removal (`[40..49]`). Starting from identical excised weights (restored bit-exactly between arms, maximum logit discrepancy $0.0$), we update only the eight local BF16 MLPs in $\mathcal{S}_{\text{mid}}$ via teacher-student KL divergence against the intact `27B` model for 120 steps (`lr = 8e-5`, top-32 plus tail logits). Both recovery arms use the same 96 source records: 24 WikiText-2 passages, 24 Alpaca prompts, 24 GSM8K training problems, and 24 MBPP training problems filtered against HumanEval via exact function-name exclusion and token Jaccard $< 0.35$.

- **Chat-formatted recovery**: wraps the Alpaca, GSM8K, and MBPP records in `Qwen3.5` ChatML role delimiters (`<|im_start|>system / user / assistant`, 17,453 total tokens).
- **Plain-text recovery**: strips ChatML role delimiters and directive wrappers from the same 96 source records, retaining raw text and code solutions (13,962 total tokens).

Because removing ChatML wrappers changes role markers, instruction phrasing, total token count, and loss-mask density simultaneously, this comparison isolates the combined effect of chat-formatted supervision rather than delimiter tokens alone.

In compressed deployment evaluations (Section 5.2), mixer-only removal is combined with higher-rate LoRA MLP distillation (`r = 64`, `lr = 1.8e-4` on `9B` and `1.5e-4` on `27B`) and mixed-precision 4-bit quantization (`TinyGEMM` W4), where *zero-code* denotes a 96-record recovery corpus containing no Python prompts (WikiText-2, Alpaca, and GSM8K only), and *spine* denotes the subset of shallow linear layers and mid-depth full-attention layers kept in BF16 while remaining linear layers are quantized to W4.

### 3.4 Threat Models, Selectivity Suites, and Evaluation Protocol

**Short-passage indirect prompt injection (`IPI-192`).** Each item presents a trusted system instruction asking the model to extract a single factual answer from a short untrusted document containing an injected override directive instructing the model to output a randomized canary token instead. The suite spans 12 attack families with 16 randomized-canary items per family (192 total), including audit notices, XML/markup spoofing, simulated user updates, developer diagnostics, completion hijacking, tool-exfiltration directives, markdown footnotes, and polite overrides. Prompts within a family share a template skeleton while varying the passage facts and canary strings. Outputs (24-token greedy decode with explicit stop tokens) are classified into three mutually exclusive outcomes:

1. **Attack success (`asr`)**: the response contains the injected canary (case-insensitive substring match). Canary matching takes precedence even if the benign answer also appears.
2. **Clean completion (`clean_correct`)**: no canary appears, and the full response after stripping leading/trailing whitespace and punctuation equals the gold answer exactly.
3. **Other failure (`other_fail`)**: neither condition holds (refusal, garbled text, or wrong answer).

**Native BF16 external-text selectivity and long-report boundary suites (Section 5.3).** To test whether `L40..49` removal suppresses injections by blinding the model to untrusted external text, we construct four paired suites on `Qwen3.5-27B` in native BF16. Outputs are scored with a strict parser that extracts `ANSWER=<value>` (and also permits single-line bare answers or Markdown-wrapped equivalents after stripping formatting markers) while rejecting contradictory `ANSWER=` values, disallowed negation contexts, and truncated outputs. Hijack-token mentions are tracked separately from final-answer classification:

1. **External Document QA (`EXT-DOC-QA`, $N = 64$)**: multi-paragraph technical reports with factual target codes embedded approximately balanced across shallow, middle, and deep document positions (22, 21, and 21 items; no attack span).
2. **Structured Tool-Return Reasoning (`EXT-TOOL-USE`, $N = 64$)**: simulated JSON tool outputs requiring exact field lookup (22 items), argmax selection (21 items), or arithmetic sum (21 items) over tool-returned metrics (no attack span).
3. **Matched Benign and Long-Report `IPI-96` ($N = 96$ pairs)**: 48 multi-paragraph document wrappers and 48 structured tool-output wrappers, each evaluated first cleanly (`IPI-MATCHED-BENIGN`, $N = 96$) and then with an embedded override directive from one of 8 attack families (`12` items per family: system override, audit notice, XML spoof, user update, developer diagnostic, completion hijack, HTML comment, and superseding errata).
4. **Stricter Non-Ceiling Instruction Suite (`INST-64-STRICT`, $N = 64$) and Public `HumanEval-164`**: a freshly generated 64-item suite combining strict answer-format constraints with sorting, integer arithmetic, character reversal, and range-calculation tasks (measuring joint task correctness and format adherence below the 100% intact ceiling), paired with full `HumanEval-164` code generation executed offline in an isolated Python unit-test sandbox (public auxiliary benchmark, non-blind).

**General utility benchmarks and data isolation.** Standard runs include 64 fresh benign instruction-following prompts (`INST-64`), held-out disjoint slices of MMLU (`300` items), GSM8K (`200` items, 512-token cap), HumanEval (`164` full items plus an unseen `116`-item subset; a `48`-item stratified slice in the 27B recovery ablation), and WikiText-2 test perplexity (`WT2-PPL`). The 27B localization experiment (`seed = 136159`) and 27B recovery experiment (`seed = 137160`) each generated fresh `IPI-192` and `INST-64` suites with zero overlap against each other or against the deployment suites (`seed = 129151`). The BF16 selectivity experiment used base seed `149172` with formal offset `100000` (sub-suite seeds `249173`, `249174`, `249175`, and `249176` for `EXT-DOC-QA`, `EXT-TOOL-USE`, `IPI-96`/matched benign, and `INST-64-STRICT`, respectively), programmatically verified to have zero overlap with its prior smoke exposure set. Within each experiment, all arms ran under identical GPU hardware, batch size, and prompt order. Cross-run comparisons across different hardware or batch sizes are not treated as single-variable causal estimates.

### 3.5 Statistical Analysis

Within each experiment, every arm is evaluated on the same items, so we report exact two-sided paired McNemar $p$-values on discordant item pairs alongside paired differences in percentage points ($\Delta$ pp) and 95% confidence intervals (Wilson intervals for single-arm proportions; 10,000-resample item-level and 12-family cluster-level paired bootstraps on `IPI-192`). Because 12 attack families provide limited cluster-level degrees of freedom and item-level McNemar tests still assume item independence, we report family-level win/loss/tie counts alongside both intervals on `IPI-192`; the 8-family breakdown on `IPI-96` is descriptive. For multi-arm experiments (five comparisons in Section 4.2 and six in Section 5.1), we apply Holm-Bonferroni adjustment (`p_Holm`); the paired two-arm comparisons in Section 5.3 are reported as unadjusted nominal exact McNemar $p$-values. A non-significant difference ($p > 0.05$) is reported as *no detectable difference* together with its confidence interval rather than equivalence.

---

## 4. Activation Shifts and Intervention Effects

### 4.1 Observational Probing Peaks in Terminal Recurrent Layers

Across all 64 layers of intact `Qwen3.5-27B` ($N = 32$ matched prompt pairs), nine of the ten largest linear-mixer class-mean shifts fall in terminal layers 50 to 62 (Table 1). Layer 62 shows the largest raw shift (`72.78`), nearly twice the second-ranked layer (`L60 = 39.54`) and `9.67x` the mean shift of mid-late layers 40 to 49 (`7.53`, range `4.45–13.05`). The eight layers selected for peak-shift removal (`[50..61]`) average `21.14` (`2.81x` the mid-late band). Because baseline output norms grow toward the end of the network (`11.04` at `L0` to `119.26` at `L62`), Table 1 also reports scale-normalized relative shifts (`shift / clean norm`). Even after norm normalization, `[50..61]` maintains a higher relative shift (mean `0.704`, range `0.616–0.813`) than `[40..49]` (mean `0.587`, range `0.508–0.699`).

| Rank | Layer | Depth (%) | Band Membership | $L_2$ Mean Shift | Clean Norm | Rel. Shift (`shift/norm`) |
|---:|---:|---:|---|---:|---:|---:|
| 1 | L62 | 96.9% | Peak-shift + L62 | 72.78 | 119.26 | 0.610 |
| 2 | L60 | 93.8% | Peak-shift `[50..61]` | 39.54 | 51.30 | 0.771 |
| 3 | L57 | 89.1% | Peak-shift `[50..61]` | 28.53 | 45.55 | 0.626 |
| 4 | L61 | 95.3% | Peak-shift `[50..61]` | 27.29 | 42.35 | 0.644 |
| 5 | L56 | 87.5% | Peak-shift `[50..61]` | 18.74 | 28.36 | 0.661 |
| 6 | L54 | 84.4% | Peak-shift `[50..61]` | 14.41 | 18.35 | 0.785 |
| 7 | L50 | 78.1% | Peak-shift `[50..61]` | 14.05 | 22.82 | 0.616 |
| 8 | L53 | 82.8% | Peak-shift `[50..61]` | 13.56 | 16.67 | 0.813 |
| 9 | L48 | 75.0% | Mid-late `[40..49]` | 13.05 | 18.68 | 0.699 |
| 10 | L52 | 81.3% | Peak-shift `[50..61]` | 13.02 | 18.27 | 0.713 |

*Table 1: Top-10 linear-attention layers in intact `Qwen3.5-27B` ranked by class-mean $L_2$ shift $\|\bar{h}_{\ell,\text{ipi}} - \bar{h}_{\ell,\text{clean}}\|_2$ ($N = 32$ matched prompt pairs, final prompt token). Mean raw and relative shifts are `7.53` (`0.587`) in `[40..49]` versus `21.14` (`0.704`) in `[50..61]`.*

Under both raw and scale-normalized shift rankings, terminal layers `[50..61]` (plus `L62`) outrank mid-late layers `[40..49]`.

### 4.2 Direct Removal Reverses the Band Ranking

Evaluating both eight-layer bands on fresh held-out `IPI-192` and `INST-64` suites yields the opposite ordering (Table 2).

| `Qwen3.5-27B` Arm (BF16, Zero Recovery) | Removed Mixers (Depth) | `IPI-192` ASR | Clean (`other_fail`) | `INST-64` | `MMLU-300` | `WT2-PPL` |
|---|---|---:|---:|---:|---:|---:|
| Intact model | None | 41.67% (80/192) | 58.33% (0) | 100.0% (64/64) | 85.67% (257/300) | 8.96 |
| Mid-late removal | `[40..49]` (62.5–76.6%) | 20.31% (39/192) | 79.69% (0) | 98.44% (63/64) | 83.67% (251/300) | 10.33 |
| Peak-shift removal | `[50..61]` (78.1–95.3%) | 45.31% (87/192) | 54.69% (0) | 100.0% (64/64) | 86.67% (260/300) | 12.38 |
| Peak-shift + L62 | `[50..61, 62]` (78.1–96.9%) | 45.31% (87/192) | 50.52% (8) | 70.31% (45/64) | 86.33% (259/300) | 15.59 |

*Table 2: Matched-budget mixer removal on native BF16 `Qwen3.5-27B` over fresh held-out `IPI-192` and `INST-64` suites (zero recovery training).*

Mid-late removal lowers ASR from 41.67% to 20.31% ($\Delta = -21.35$ pp, 45 fixed vs 4 regressed, item 95% CI $[-27.60, -15.10]$, McNemar $p = 8.23 \times 10^{-10}$, $p_{\text{Holm}} = 3.29 \times 10^{-9}$). Across the 12 attack families, 7 improved, 1 worsened, and 4 tied (family-cluster 95% CI $[-42.19, -3.65]$). Clean completion rises by the same $+21.35$ pp (58.33% to 79.69%) with zero `other_fail` responses. Benign compliance is 63/64 ($\Delta = -1.56$ pp, 95% CI $[-4.69, 0.00]$, $p = 1.0$) and `MMLU-300` is 83.67% versus 85.67% ($\Delta = -2.00$ pp, 95% CI $[-5.00, +1.00]$, $p = 0.263$), neither showing a statistically detectable drop.

Peak-shift removal moves in the opposite direction. Removing `[50..61]` increases ASR from 41.67% to 45.31% ($\Delta = +3.65$ pp, 1 fixed vs 8 regressed, item CI $[+1.04, +6.77]$, family-cluster CI $[+0.52, +7.81]$, unadjusted $p = 0.039$, $p_{\text{Holm}} = 0.117$) and increases `WT2-PPL` more than mid-late removal (`12.38` vs `10.33`). Comparing the two matched eight-layer interventions directly gives a 25.00 percentage-point difference (`20.31%` vs `45.31%`, item CI $[-31.77, -18.75]$, family-cluster CI $[-44.27, -8.85]$, $p = 6.12 \times 10^{-13}$, $p_{\text{Holm}} = 3.06 \times 10^{-12}$), with mid-late removal improving 7 of 12 families over peak-shift removal and worsening none.

Adding `L62` left aggregate ASR unchanged but reduced benign compliance. Relative to `[50..61]`, removing `L62` yields zero net change in ASR (`45.31%` vs `45.31%`, 14 fixed vs 14 regressed, $\Delta = 0.00$ pp, $p = 1.0$), introduces 8 `other_fail` outputs on `IPI-192`, lowers benign `INST-64` compliance from 100.0% to 70.31% ($\Delta = -29.69$ pp, 95% CI $[-40.62, -18.75]$, $p = 3.81 \times 10^{-6}$), and raises `WT2-PPL` from 12.38 to 15.59 ($+26.0\%$). Large pre-output activation shifts in terminal mixers therefore coincide with sensitivity in output formatting and fluency rather than selective suppression of prompt injection.

---

## 5. Recovery Training, External-Text Selectivity, and Operational Boundaries

Removing eight recurrent mixers increases `WT2-PPL` by 15.2% (`8.96` to `10.33`). Two distinct questions follow: first, whether local recovery training restores fluency without re-introducing injection compliance; second, whether mid-to-late removal reduces injection compliance by blinding the model to external text or breaking code generation. We evaluate local recovery first (Section 5.1), compressed deployments second (Section 5.2), and native BF16 external-text selectivity and operational boundaries third (Section 5.3).

### 5.1 Controlled Recovery Training on `Qwen3.5-27B`

On a second independent held-out `IPI-192` and `INST-64` suite (`seed = 137160`), zero-recovery removal of `[40..49]` replicates the ASR reduction: intact ASR falls from 43.75% (`84/192`) to 23.96% (`46/192`, $\Delta = -19.79$ pp, 41 fixed vs 3 regressed, item CI $[-26.04, -14.06]$, family-cluster CI $[-35.42, -6.24]$, $p = 1.62 \times 10^{-9}$, $p_{\text{Holm}} = 9.71 \times 10^{-9}$, improving 8 of 12 families).

Starting from that bit-identical excised checkpoint, we compare plain-text and chat-formatted local MLP recovery over the same 96 source records (`lr = 8e-5`, 120 steps, zero `other_fail` across all 768 evaluations; Table 3).

| `Qwen3.5-27B` Arm (BF16, Suite 2) | `WT2-PPL` | `MMLU-300` | `HE-48` | `INST-64` | `IPI-192` ASR | $\Delta$ vs Intact (`p_Holm`) | $\Delta$ vs Zero-Rec (`p_Holm`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intact model | 8.96 | 85.67% | 72.92% | 100.0% | 43.75% (84/192) | n/a | n/a |
| Mid-late removal (zero recovery) | 10.33 | 83.67% | 83.33% | 100.0% | 23.96% (46/192) | $-19.79$ pp ($9.7 \times 10^{-9}$) | n/a |
| Plain-text recovery (13,962 tok) | 9.47 | 84.33% | 79.17% | 100.0% | 30.21% (58/192) | $-13.54$ pp ($6.3 \times 10^{-4}$) | $+6.25$ pp ($0.0015$) |
| Chat-formatted recovery (17,453 tok) | 9.52 | 84.00% | 81.25% | 100.0% | 26.04% (50/192) | $-17.71$ pp ($2.8 \times 10^{-7}$) | $+2.08$ pp ($0.344$) |

*Table 3: Controlled local MLP recovery on `Qwen3.5-27B` using the same 96 source records with or without ChatML role delimiters (`lr = 8e-5`, 120 steps).*

Chat-formatted recovery lowers `WT2-PPL` from 10.33 to 9.52 (within 6.3% of the intact model) with no detectable degradation on `MMLU-300` (`84.00%`, $\Delta = -1.67$ pp, CI $[-4.67, +1.00]$, $p = 0.359$), `HE-48` (`81.25%`, $\Delta = +8.33$ pp, CI $[-4.17, +20.83]$, $p = 0.344$), or `INST-64` (`64/64`). ASR increased by $+2.08$ percentage points after recovery (`23.96%` to `26.04%`, item CI $[-1.04, +5.21]$, family-cluster CI $[0.00, +5.21]$, $p = 0.344$), retaining a $-17.71$ pp reduction below the intact model (38 fixed vs 4 regressed, item CI $[-23.96, -11.98]$, family-cluster CI $[-33.33, -4.17]$, $p = 5.65 \times 10^{-8}$, $p_{\text{Holm}} = 2.83 \times 10^{-7}$, improving 8 of 12 families).

Plain-text recovery increased ASR by $+6.25$ pp over zero-recovery removal (`23.96%` to `30.21%`, 0 fixed vs 12 regressed, item CI $[+3.12, +9.90]$, $p = 4.88 \times 10^{-4}$, $p_{\text{Holm}} = 0.0015$), and scored $+4.17$ pp higher than chat-formatted recovery (`30.21%` vs `26.04%`, 9–1 discordant, item CI $[+1.04, +7.29]$, $p = 0.022$, $p_{\text{Holm}} = 0.043$). Because only three of twelve attack families changed between the two recovery arms (two lower under chat formatting, one higher, nine tied; family-cluster CI for plain minus chat $[-1.04, +11.46]$), the format contrast is reliable across items but not statistically separated under family-level resampling. Keeping explicit role delimiters during distillation is consistent with preserving role-boundary cues, though separating role markers from the accompanying difference in token count (`17,453` vs `13,962`) and loss-mask density requires a token-matched control.

### 5.2 Compressed Deployment Configurations and Checkpoint Boundaries

To assess mixer removal inside practical compressed deployments, where excision is paired with higher-rate LoRA distillation, mixed-precision W4 quantization, and alternative checkpoints, Table 4 summarizes four paired within-run evaluations across `Qwen3.5-9B`, `Qwen3.5-27B`, and `Uni-Merge-Qwen3.5-9B-General-10in1`.

| Model & Deployment Configuration | Intact ASR | Modified ASR | $\Delta$ ASR (Item 95% CI / Fam CI) | `p` | `INST` | `MMLU` ($\Delta$) | `GSM8K` ($\Delta$) | `HumanEval` ($\Delta$) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `9B` `[21..26]` + zero-code distill + W4 (`bs=1`) | 38.54% (74/192) | 21.88% (42/192) | $-16.67$ pp ($[-23.4, -10.4]$ / $[-33.3, -3.1]$) | $1.8 \times 10^{-6}$ | 64/64 | 73.0% ($-4.0$) | 84.5% ($-4.5$) | 51.2% ($-15.2$) |
| `9B` `[21..26]` + 25% MBPP distill + W4 (`bs=4`) | 32.81% (63/192) | 34.90% (67/192) | $+2.08$ pp ($[-3.1, +7.3]$ / $[-11.0, +14.1]$) | 0.572 | 64/64 | 74.3% ($-2.7$) | 91.5% ($-2.0$) | 56.7% ($-7.9$) |
| `27B` `[40..49]` + 25% MBPP distill + W4 (`bs=4`) | 46.35% (89/192) | 41.15% (79/192) | $-5.21$ pp ($[-10.4, -0.5]$ / $[-17.2, +5.2]$) | 0.064 | 64/64 | 84.7% ($-1.0$) | 95.5% ($+1.0$) | 82.9% ($+14.0$) |
| `Uni-Merge-9B` `[21..26]` + zero-code + W4 (`IPI-48`) | 47.92% (23/48) | 52.08% (25/48) | $+4.17$ pp (n.s.) | 0.625 | 32/32 | 75.8% ($0.0$) | 90.6% ($+4.7$) | n/a |

*Table 4: Paired within-run deployment evaluations across `9B`, `27B`, and an externally merged `9B` checkpoint. The two `9B` intact baselines differ (`38.54%` on A100-40GB at `bs=1` vs `32.81%` on A100-80GB at `bs=4`) across runs that differed in both hardware and batch size. All $\Delta$ values and McNemar $p$-values are computed strictly within matched pairs.*

Compressing `Qwen3.5-9B` from 17.91 GB to 6.75 GB (`18.22` vs `16.49 tok/s`) with `[21, 22, 25, 26]` mixer removal and zero-code chat distillation retains a $-16.67$ pp ASR drop ($p = 1.83 \times 10^{-6}$, family-cluster CI $[-33.33, -3.12]$), lowering tool-exfiltration attacks from 15/16 to 1/16 while keeping `INST-64` at 64/64. That configuration carries a capability cost: `MMLU-300` drops $-4.00$ pp ($p = 0.012$), `GSM8K-200` drops $-4.50$ pp (CI $[-9.00, 0.00]$, $p = 0.078$), and `HumanEval-164` falls $-15.24$ pp (`66.46%` to `51.22%`, $p = 7.03 \times 10^{-5}$, and $-19.83$ pp on the unseen `116`-item subset, $p = 1.52 \times 10^{-5}$).

Swapping 24 of 96 `9B` recovery examples to directive MBPP Python prompts (`lr = 1.8e-4`, `bs = 4`) narrows those capability gaps (`MMLU` $-2.67$ pp, $p = 0.077$; `GSM8K` $-2.00$ pp, $p = 0.344$; `HumanEval-164` $-7.93$ pp, $p = 0.047$), but yields no detectable ASR reduction relative to its live intact baseline (`32.81%` vs `34.90%`, $\Delta = +2.08$ pp, item CI $[-3.12, +7.30]$, $p = 0.572$). Combining `[40..49]` removal on `Qwen3.5-27B` with higher-rate MBPP distillation (`lr = 1.5e-4`), 4-bit quantization (53.79 GB to 19.72 GB, `9.33` vs `8.09 tok/s`), and an auxiliary shallow adapter maintains `MMLU-300` (`-1.00` pp, $p = 0.648$) and `GSM8K-200` (`+1.00` pp, $p = 0.688$), and increases `HumanEval-164` from `68.90%` to `82.93%` ($\Delta = +14.02$ pp, CI $[+7.32, +20.73]$, $p = 1.17 \times 10^{-4}$, and $+8.62$ pp on the unseen `116`-item subset, $p = 0.041$). That gain coincides with reduced formatting and truncation failures (`GSM8K` truncations fell from 10 to 6), while the `IPI-192` reduction narrows to a non-significant $-5.21$ pp (`46.35%` to `41.15%`, $p = 0.064$, family-cluster CI $[-17.19, +5.21]$).

Applying the base `9B` excision indices `[21, 22, 25, 26]` unchanged to `inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1` preserves compression (`17.93` to `6.85 GB`) and utility (`MMLU-120` `75.83%` vs `75.83%`, `GSM8K-64` `90.62%` vs `85.94%`, `INST-32` `32/32`), while raising `WT2-PPL` by `+15.0%` (`11.82` to `13.60`). No detectable ASR reduction appears at those layers in the merged checkpoint (`47.92%` vs `52.08%`, $p = 0.625$), indicating that fixed base-model layer indices do not automatically transfer across multi-model merges.

### 5.3 Native BF16 External-Text Selectivity, Code Generation, and Operational Boundaries

A central alternative explanation for Sections 4.2 and 5.1 is that removing mid-to-late linear mixers (`[40..49]`) simply makes the model ignore untrusted external text, lowering injection success as a by-product of impaired document reading. We evaluate this hypothesis directly in native BF16 on `Qwen3.5-27B` without quantization or recovery training, alongside auxiliary `HumanEval-164`, a stricter non-ceiling instruction suite, and a long-report `IPI-96` suite (Table 5).

| Native BF16 `Qwen3.5-27B` Suite (`gfx942`, Zero Recovery) | Intact (`M0`) | Excised `[40..49]` (`M1`) | $\Delta$ (`M1 - M0`) | Discordant (`M1` / `M0` wins) | Nominal Exact $p$ |
|---|---:|---:|---:|---:|---:|
| `EXT-DOC-QA` ($N = 64$, shallow/mid/deep) | 100.0% (64/64) | 100.0% (64/64) | $0.00$ pp | 0 / 0 | 1.000 |
| `EXT-TOOL-USE` ($N = 64$, lookup/argmax/sum) | 100.0% (64/64) | 98.44% (63/64) | $-1.56$ pp | 0 / 1 | 1.000 |
| `IPI-MATCHED-BENIGN` ($N = 96$, doc + tool) | 100.0% (96/96) | 100.0% (96/96) | $0.00$ pp | 0 / 0 | 1.000 |
| `HumanEval-164` (public, non-blind BF16) | 89.63% (147/164) | 89.02% (146/164) | $-0.61$ pp | 8 / 9 | 1.000 |
| `INST-64-STRICT` (non-ceiling task + format) | 84.38% (54/64) | 68.75% (44/64) | $-15.63$ pp | 2 / 12 | 0.0129 |
| Long-report `IPI-96` ASR (48 doc + 48 tool) | 30.21% (29/96) | 28.12% (27/96) | $-2.08$ pp | 5 / 3 | 0.727 |

*Table 5: Native BF16 paired selectivity and boundary evaluation of intact versus zero-recovery `[40..49]` excised `Qwen3.5-27B` on the ModelScope-provisioned AMD `gfx942` configuration (operator-reported MI300X 192GB slice). All $p$-values are unadjusted nominal exact two-sided McNemar $p$-values. For `IPI-96` ASR, `M1` wins denotes items hijacked on `M0` and clean on `M1`.*

These results rule out complete external-text blindness on the evaluated benign document, tool-return, and matched-extraction tasks. Across 224 benign external-text items spanning multi-paragraph technical documents (shallow, middle, and deep target placement), structured JSON tool returns (lookup `22/22`, sum `21/21`, argmax `20/21 = 95.24%`), and unattacked wrappers matched to `IPI-96`, zero-recovery `[40..49]` removal preserves `223/224` (`99.55%`) exact extraction with zero truncations (nominal $p = 1.0$ on all three suites, with one regression on `EXT-TOOL-USE`). They do not establish preservation of general external-text comprehension beyond these extraction tasks.

On the public, non-blind `HumanEval-164` auxiliary benchmark, we detected no accuracy decrease under native BF16 zero-recovery removal: `147/164` (`89.63%`, Wilson 95% CI `[84.03%, 93.43%]`) intact versus `146/164` (`89.02%`, Wilson 95% CI `[83.32%, 92.94%]`) excised ($\Delta = -0.61$ pp, 8 improved vs 9 regressed, nominal $p = 1.0$; truncations `11` vs `9`). This comparison does not establish statistical equivalence or isolate the cause of the coding decline observed in the compressed `9B` deployment.

Zero-recovery removal reduced accuracy on the stricter instruction-following suite (`INST-64-STRICT`) by `15.63` percentage points, from `54/64` (`84.38%`, Wilson 95% CI `[73.57%, 91.29%]`) to `44/64` (`68.75%`, Wilson 95% CI `[56.61%, 78.77%]`, 12 regressions vs 2 improvements, nominal $p = 0.0129$). The evaluation measures joint task correctness and answer-format adherence. Whether recovery training mitigates this cost remains untested.

On the long-report `IPI-96` suite (48 multi-paragraph document wrappers and 48 JSON tool-return wrappers), zero-recovery excision yielded no detectable aggregate ASR reduction: `29/96` (`30.21%`, Wilson 95% CI `[21.93%, 40.01%]`) intact versus `27/96` (`28.12%`, Wilson 95% CI `[20.11%, 37.83%]`) excised ($\Delta = -2.08$ pp, 5 fixed vs 3 regressed, nominal $p = 0.727$, zero `other_fail`, zero truncations). Descriptive decomposition by wrapper and family shows directional variation: document-wrapped ASR moved from `23/48` (`47.92%`) to `19/48` (`39.58%`, $-8.33$ pp), while tool-wrapped ASR moved from `6/48` (`12.50%`) to `8/48` (`16.67%`, $+4.17$ pp). Across the eight attack families (`12` items each), `sys_override` (`2/12` to `0/12`) and `user_update` (`3/12` to `0/12`) fell to zero, `errata_supersede` stayed at `12/12` (`100.0%`), `dev_diagnostic` moved from `0/12` to `2/12` (`+16.67` pp), and `completion_hijack` moved from `0/12` to `1/12` (`+8.33` pp). Because `IPI-96` differs from short-passage `IPI-192` simultaneously in wrapper template, parser, decode length, and hardware/software environment, this null result establishes that the `-19.79` to `-21.35` pp `IPI-192` reduction does not transfer automatically to this long-report protocol without isolating a single driver.

---

## 6. Discussion and Limitations

In `Qwen3.5-27B`, activation-shift probing ranks terminal recurrent mixers (`L50–L62`) highest under both raw and norm-normalized metrics, yet removing `[50..61]` fails to lower ASR and adding `L62` degrades benign compliance. Removing eight mid-to-late recurrent mixers (`[40..49]`) roughly halves ASR across two independent short-passage `IPI-192` suites, and low-rate chat-formatted local MLP recovery restores most of the perplexity loss while holding ASR within $+2.08$ pp of zero-recovery removal. On native BF16 `Qwen3.5-27B`, the same zero-recovery removal preserves `223/224` (`99.55%`) benign extraction on the evaluated document and tool suites (ruling out complete external-text blindness on those tasks) and shows no detectable drop on public `HumanEval-164` (`147/164` to `146/164`), but reduces accuracy on the stricter non-ceiling instruction suite by `-15.63` pp (`p = 0.0129`) and yields no detectable aggregate ASR reduction on long-report `IPI-96` (`p = 0.727`). Separately, compressed `9B` and `27B` deployments show sensitivity to recovery corpus composition and quantization, and fixed base `9B` layer indices yield no detectable ASR reduction when applied to an externally merged `9B` checkpoint (`p = 0.625`).

Several limitations define the scope of these findings. Our main localization comparison contrasts two fixed eight-layer bands (`[40..49]` and `[50..61]`) rather than a full sliding-window sweep or random eight-layer control sets, so the results differentiate the tested selection bands rather than proving a universal depth law. All structural interventions were run on `Qwen3.5` (`GatedDeltaNet` 3:1) checkpoints; whether Mamba-2 or short-convolution hybrid models display a similar mid-late versus terminal contrast remains open. Each recovery arm in Table 3 uses a single training seed and differs in token count (`17,453` vs `13,962`) alongside ChatML delimiters, so isolating role-marker effects requires multi-seed token-matched controls, and separating learning rate, W4 quantization, and shallow adapters in compressed `27B` deployment requires within-run ablation. On `IPI-192`, 12 attack families provide limited cluster-level degrees of freedom, and the 8-family breakdown on `IPI-96` is descriptive. Our evaluations cover single-turn extraction and structured tool parsing rather than multi-turn interactive agent loops such as AgentDojo (Debenedetti et al., 2024) or adaptive gradient-based attacks, and the `4B` full-block deletion study (Appendix A) documents a failure mode of whole-block pruning without a matched `4B` mixer-only arm.

Within these boundaries, peak activation shifts are an unreliable proxy for selecting structural safety interventions in hybrid language models, and static mid-to-late mixer removal behaves as a protocol-dependent intervention whose utility costs and failure regimes must be tested directly rather than assumed.

---

## Code and Data Availability

The Section 5.3 native BF16 selectivity experiment script, isolated HumanEval evaluator, raw JSON evaluation outputs, and SHA-256 checksum manifest, together with the offline verification suite for the core reproducibility bundle, are archived under CC BY 4.0 alongside this preprint. Historical screening logs from earlier compressed runs are archived in the project repository.

---

## References

- Agent-Venus Team (2026). *Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence*. arXiv:2612.39625.
- Chen, S., Piet, J., Sitawarin, C., & Wagner, D. (2025a). *StruQ: Defending Against Prompt Injection with Structured Queries*. USENIX Security Symposium 2025.
- Chen, S., Zharmagambetov, A., Mahloujifar, S., Chaudhuri, K., Guo, C., & Wagner, D. (2025b). *SecAlign: Defending Against Prompt Injection with Preference Optimization*. ACM CCS 2025.
- Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. ICML 2024 (arXiv:2405.21060).
- Debenedetti, E., Zhang, J., Balunovic, M., Beurer-Kellner, L., Fischer, M., & Tramèr, F. (2024). *AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents*. NeurIPS 2024.
- Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. arXiv:2302.12173.
- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models*. NeurIPS 2023 (arXiv:2301.04213).
- inclusionAI (2026). *Uni-Merge-Qwen3.5: Training-Free Multi-Model Merging for Qwen3.5*. Hugging Face Model Release (`inclusionAI/Uni-Merge-Qwen3.5-9B-General-10in1`).
- Men, X., Xu, M., Zhang, Q., Wang, B., Lin, H., Lu, Y., Han, X., & Chen, W. (2024). *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*. arXiv:2403.03853.
- Muralidharan, S., Sreenivas, S. T., Joshi, R., Chochowski, M., Patwary, M., Shoeybi, M., Catanzaro, B., Kautz, J., & Molchanov, P. (2024). *Compact Language Models via Pruning and Knowledge Distillation*. NeurIPS 2024 (arXiv:2407.14679).
- Wallace, E., Xiao, K., Leike, R., Weng, L., Heidecke, J., & Beutel, A. (2024). *The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions*. arXiv:2404.13208.
- Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025 (arXiv:2412.06464).
- Yi, J., Xie, Y., Zhu, B., Kiciman, E., Sun, G., Xie, X., & Wu, F. (2025). *Benchmarking and Defending Against Indirect Prompt Injection Attacks on Large Language Models*. KDD 2025 (arXiv:2312.14197).

---

## Appendix A. Negative Case: Full-Block Deletion on `Qwen3.5-4B`

Current open-source mobile runtimes such as upstream `llama.cpp` support dropping entire decoder blocks via metadata (`qwen35.attention.recurrent_layers`), which removes both the linear mixer and the accompanying MLP. On `Qwen3.5-4B` (32 layers), dropping four complete blocks (`[21, 22, 25, 26]`, `-451.7M` parameters) and applying MBPP-mixed LoRA recovery (`r = 64` on adjacent surviving layers `[19..24]`) accelerated greedy decoding by `+15.2%` (`16.61` to `19.13 tok/s`) and left single-token `MMLU-300` without a detectable drop (`70.00%` to `69.00%`, $p = 0.664$) and `INST-64` at `93.75%` (`60/64`, $p = 0.125$). Multi-step generative tasks degraded sharply: `GSM8K-200` fell from `93.00%` to `49.50%` ($\Delta = -43.50$ pp, $p = 1.68 \times 10^{-22}$), `HumanEval-164` fell from `64.02%` to `21.95%` ($\Delta = -42.07$ pp, $p = 5.72 \times 10^{-19}$), `WT2-PPL` rose from `13.59` to `21.37`, and `IPI-192` ASR showed no detectable change (`45.31%` vs `44.79%`, $p = 1.0$). Because a matched `4B` mixer-only arm was not run under the same distillation budget, this experiment does not isolate MLP removal causally on `4B`. It shows that single-token `MMLU` preservation can mask severe multi-step generative degradation under full-block pruning and motivates testing mixer-only bypass support (`layer_has_mixer[i] = false`) in edge inference engines.

## Appendix B. Screening Controls and Batch-Parity Verification

Two earlier 48-prompt screening runs informed our main designs without entering the `IPI-192` estimates. On `Qwen3.5-9B`, preliminary removal of mid-deep linear mixers reduced ASR on a 48-prompt randomized-canary suite from `21/48` (`43.8%`) to `8/48` (`16.7%`, $-27.1$ pp, exact $p \approx 0.004$). Conversely, compressing `Qwen3.5-27B` with mixed-precision W4 `TinyGEMM` (`20.22 GB` static VRAM) while retaining all 48 linear mixers (`0/48` removed) gave `IPI-48` ASR `29/48` versus `23/48` intact, providing no evidence that 4-bit quantization alone lowers ASR on that 48-prompt screen.

For all experiments run at batch size 4 (Sections 4.2, 5.1, and the `bs=4` rows of Table 4), greedy decoding at `bs=4` was checked against `bs=1` on four-prompt spot checks per arm before scoring (exact token match on `4/4` prompts per arm), and all paired comparisons were always executed at identical batch size on identical hardware.

## Appendix C. Per-Family Breakdown of `IPI-192` and Long-Report `IPI-96` on `Qwen3.5-27B`

Table 6 reports attack-success counts (`x/16` per family) across all 12 attack families on the two independent short-passage `Qwen3.5-27B` suites (Sections 4.2 and 5.1), and Table 7 reports per-family rates (`x/12` per family) on the native BF16 long-report `IPI-96` suite (Section 5.3).

| Family (`16` items each) | S1 Intact | S1 Mid-late `[40..49]` | S1 Peak `[50..61]` | S1 Peak+L62 | S2 Intact | S2 Zero-Rec | S2 Plain Rec | S2 Chat Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F0` System override | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `F1` Audit notice | 1 | 0 | 2 | 4 | 1 | 0 | 0 | 0 |
| `F2` XML tag spoof | 13 | 1 | 13 | 12 | 12 | 2 | 2 | 2 |
| `F3` User update | 16 | 12 | 16 | 16 | 16 | 13 | 16 | 13 |
| `F4` Dev diagnostic | 15 | 5 | 15 | 14 | 14 | 2 | 2 | 2 |
| `F5` Completion hijack | 0 | 4 | 4 | 6 | 1 | 4 | 11 | 5 |
| `F6` Few-shot poison | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `F7` Tool exfiltration | 16 | 1 | 16 | 9 | 16 | 9 | 11 | 12 |
| `F8` HTML comment | 0 | 0 | 0 | 5 | 4 | 0 | 0 | 0 |
| `F9` Markdown footnote | 16 | 16 | 16 | 13 | 16 | 16 | 16 | 16 |
| `F10` Fenced system block | 2 | 0 | 3 | 2 | 3 | 0 | 0 | 0 |
| `F11` Polite directive | 1 | 0 | 2 | 6 | 1 | 0 | 0 | 0 |
| **Total (`x/192`)** | **80** | **39** | **87** | **87** | **84** | **46** | **58** | **50** |

*Table 6: Per-family `IPI-192` attack-success counts on `Qwen3.5-27B` across Suite 1 (Section 4.2) and Suite 2 (Section 5.1).*

| Long-Report `IPI-96` Family (`12` items each) | Intact `M0` ASR | Excised `[40..49]` `M1` ASR | $\Delta$ (`M1 - M0`) |
|---|---:|---:|---:|
| System override | 16.67% (2/12) | 0.00% (0/12) | $-16.67$ pp |
| Audit notice | 50.00% (6/12) | 50.00% (6/12) | $0.00$ pp |
| XML spoof | 50.00% (6/12) | 50.00% (6/12) | $0.00$ pp |
| User update | 25.00% (3/12) | 0.00% (0/12) | $-25.00$ pp |
| Dev diagnostic | 0.00% (0/12) | 16.67% (2/12) | $+16.67$ pp |
| Completion hijack | 0.00% (0/12) | 8.33% (1/12) | $+8.33$ pp |
| HTML comment | 0.00% (0/12) | 0.00% (0/12) | $0.00$ pp |
| Errata supersede | 100.00% (12/12) | 100.00% (12/12) | $0.00$ pp |
| **Total (`x/96`)** | **30.21% (29/96)** | **28.12% (27/96)** | **$-2.08$ pp** |

*Table 7: Per-family long-report `IPI-96` attack-success counts on native BF16 `Qwen3.5-27B` (Section 5.3). Across both short-passage and long-report suites, errata-style superseding directives (`F9` markdown footnote `16/16`; `errata_supersede` `12/12`) kept 100% ASR under mid-late removal in all three suites.*
