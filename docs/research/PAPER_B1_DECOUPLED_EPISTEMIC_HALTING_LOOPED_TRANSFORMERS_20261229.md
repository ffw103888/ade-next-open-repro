# Near-Linear Adaptive Depth on Multi-Hop Graphs and State-Dependent Halting in Looped Transformers

## Abstract

Can a looped Transformer learn to allocate roughly one additional iteration for each additional step of computation? We study a two-phase training recipe that separates early recurrent trajectory formation from exit-gate optimization before introducing coupled geometric Kullback-Leibler (KL) regularization with a higher-hazard prior (`p = 0.50` vs. `p = 0.12`) on a confidence-conditioned halting head. In a separate three-seed study on globally isomorphic multi-hop sink-chasing graphs (`660K` parameters), adding an expected-step linear penalty (`lambda = 0.04`) collapses halting to `1.00` loop on `3/3` seeds (`45.8%` four-hop accuracy). Under the two-phase geometric-KL recipe, `5/5` seeds converge (`100.0%` on hops `0` to `4`, `99.83 ± 0.37%` on unseen `5`-hop, `96.17 ± 2.40%` on unseen `6`-hop vs. `89.50 ± 7.98%` for fixed eight-loop evaluation), allocate depth nearly linearly from `1` to `6` hops (`slope = 1.013` to `1.045`, $R^2 \ge 0.998$), and reduce per-example block evaluations by `38.6%` (`5.52` vs. `9.00`). On a predicated `Z_4` branching register virtual machine (`1.03M` parameters, five seeds), convergence is partial (`2/5` seeds, aggregate `H4 = 66.0 ± 27.7%`, `H6 = 52.2 ± 11.5%`, counterfactual both-correct `43.5 ± 28.0%`). On `120` paired counterfactual programs sharing identical instructions and differing by one initial register token, both converged seeds increase depth on `120/120` pairs and expand by at least two loops on `119/120` pairs (`+3.95` and `+3.28` loops; `85.0%` and `55.8%` both-correct), demonstrating state-dependent depth allocation beyond static graph layout.

---

## 1. Introduction

Standard Transformers execute a fixed number of layers for every input regardless of computational depth. Chain-of-thought decoding scales serial computation by emitting intermediate tokens, at the cost of linear decoding latency and discrete vocabulary bottlenecks. Looped Transformers instead iterate a weight-tied block in continuous latent space before emitting a prediction (Dehghani et al., 2019; Geiping et al., 2025; Zhu et al., 2025).

Choosing how many iterations to run per example remains difficult. Fixed iteration counts either under-compute hard inputs or waste operations on easy ones, and long fixed unrolls can degrade past training depth. Learned halting methods such as Adaptive Computation Time (ACT; Graves, 2016) and PonderNet (Banino et al., 2021) adapt depth per input, yet two failure modes arise under joint optimization. Adding a linear expected-step penalty can collapse halting onto step one before multi-step computation develops. Moreover, Popescu et al. (2026) showed that weighting per-step task losses by a noisy learned halting distribution entangles exit selection with latent trajectory formation, degrading both halting accuracy and hidden-state geometry.

We evaluate a two-phase training recipe for adaptive looped Transformers that prevents gradient flow from the halting distribution into the recurrent backbone during Phase 1 via stop-gradient task losses, detached halting inputs, and independent gradient clipping, before introducing coupled geometric KL regularization in Phase 2. At evaluation, examples whose cumulative halting mass crosses a fixed threshold (`0.65`) leave the active batch slice, reducing per-example block evaluations while agreeing with full unrolling on the exited step.

Across two algorithmic benchmarks, our experiments yield a sharp contrast between static-topology graphs and state-dependent branching programs. On globally isomorphic multi-hop graphs (`660K` parameters), a separate three-seed study shows that adding a ramped linear ponder penalty (`lambda = 0.04`) collapses halting to `1.00` loop on all three seeds (`45.8 ± 1.7%` four-hop accuracy), whereas the matched arm without the linear penalty retains a `1.85`-loop separation (`71.1 ± 18.6%` four-hop accuracy). Under the full two-phase geometric-KL recipe, `5/5` seeds converge (`100.0%` on hops `0` to `4`, `99.83 ± 0.37%` on unseen `H5`, `96.17 ± 2.40%` on unseen `H6`), following a near-linear depth trajectory from `H1` to `H6` (`slope = 1.013` to `1.045`, $R^2 \ge 0.998$) while cutting per-example block evaluations by `38.6%` relative to an eight-loop fixed baseline (primary six-hop batch; `38.9%` when pooling `H3`).

On a non-commutative predicated `Z_4` branching register virtual machine (`1.03M` parameters) with no static graph shortcut, multi-seed reliability remains incomplete (`2/5` seeds converge, five-seed `H4 = 66.0 ± 27.7%`, counterfactual both-correct `43.5 ± 28.0%`). In both converged seeds, flipping a single initial register token over identical program instructions increases halting depth on `120/120` counterfactual pairs (`119/120` by at least two loops; `+3.95` and `+3.28` loops), and truncating execution at two loops lowers four-to-six-step accuracy to `14.4%` and `14.2%`, close to the `12.5%` uniform-guessing baseline.

---

## 2. Background and Related Work

### 2.1 Adaptive Computation and Geometric KL Halting

Graves (2016) introduced Adaptive Computation Time (ACT), pairing per-step sigmoid halting units with an additive linear penalty on expected ponder steps. Dehghani et al. (2019) applied ACT to weight-tied Universal Transformers, showing theoretically that recurrent Transformers are computationally universal under suitable memory assumptions and reporting adaptive-depth gains on algorithmic tasks. Banino et al. (2021) replaced ACT's heuristic cutoff with PonderNet, which parameterizes a learned halting distribution $q$ via per-step exit hazards and regularizes it toward a truncated geometric prior $P_{\text{geom}}(p)$ via $D_{\text{KL}}(q \| P_{\text{geom}}(p))$ to obtain an unbiased gradient estimator for expected task loss.

For an untruncated geometric prior $P_p(r) = p(1 - p)^{r-1}$, the KL divergence decomposes as

$$D_{\text{KL}}(q \,\|\, P_p) = -H(q) - \log p - (\mathbb{E}_q[R] - 1)\log(1 - p).$$

When the prior is truncated by placing all remaining tail mass $(1 - p)^{R_{\max}-1}$ on the final step $R_{\max}$ (the truncated form used in our implementation), the exact decomposition adds a single endpoint term $+q_{R_{\max}}\log p$. Geometric KL therefore combines a linear expected-depth cost $-(\mathbb{E}_q[R] - 1)\log(1 - p)$ with a Shannon entropy term $-H(q)$ that discourages deterministic single-step collapse. An additional linear penalty increases the relative cost of later exits. Section 4.2 examines the resulting training dynamics.

### 2.2 Looped Latent-Reasoning Language Models

Recurrent-depth Transformers have recently been scaled to language modeling as an alternative to long text chain-of-thought generation. Geiping et al. (2025) trained a `3.5B`-parameter recurrent-depth model (Huginn) that unrolls a shared latent block at test time without explicit CoT supervision. Zhu et al. (2025) trained Looped Language Models (Ouro, `1.4B` and `2.6B` parameters) with entropy-regularized learned depth allocation, reporting that iterative latent passes improve multi-hop knowledge manipulation. Wang et al. (2026) introduced Polyphase Looped Language Models, keeping loop depth fixed while evaluating neighboring latent phases in parallel to stabilize training and lower serial latency. Our work examines the orthogonal axis of per-example variable depth with active-batch early exit.

### 2.3 Trajectory–Readout Entanglement

Popescu et al. (2026) showed that learned halting gates often underperform simple confidence readouts when trained jointly with a looped backbone because gate weights $q_r$ reshape how intermediate hidden states are supervised. When hidden trajectories are first trained under a fixed prior, post-hoc readout signals already separate easy from hard inputs. Our two-phase protocol applies this observation directly inside end-to-end training: Phase 1 trains the recurrent backbone under uniform late-step supervision with zero gradient flowing from the halting distribution into the backbone, while training the halting head on detached per-step losses, before Phase 2 introduces coupled optimization.

---

## 3. Method

### 3.1 Looped Backbone Architecture

Every looped model consists of a token embedding layer, a single non-looped entry stem (`1` Transformer block), a weight-tied recurrent core (`1` shared Transformer block iterated up to $R_{\max}$ times), and a shared output normalization and linear head $W_{\text{out}}$. Graph models use `d_model = 128`, `n_heads = 4` (`659.7K` parameters); virtual-machine models use `d_model = 160`, `n_heads = 5` (`1.029M` parameters). To allow out-of-distribution depth extrapolation past $R_{\text{train}}$, the recurrent block uses no step-index embeddings or per-step gate arrays. Instead, iteration $r$ applies an input-conditioned residual gate:

$$h_{r} = h_{r-1} + \sigma\!\left(W_g \,\text{RMSNorm}(h_{r-1})\right) \odot \text{Block}(h_{r-1}), \quad r = 1, \dots, R_{\max}.$$

Applying $W_{\text{out}} \text{RMSNorm}(\cdot)$ at the query token position produces step logits $z_r$. Non-looped control models replace the stem plus shared core with four distinct unshared Transformer blocks matched within `0.15%` of total parameter count (`660.2K` on graphs, `1.030M` on the virtual machine).

### 3.2 Full-Precision Confidence-Conditioned Halting Head

At step $r$, we compute two scalar predictive-confidence features from the detached logits $z_r$: normalized Shannon entropy $H_{\text{norm}}(z_r) = -\sum_{v=1}^{V} p_{r,v}\log p_{r,v} / \log V$ and maximum class probability $p_{\max}(z_r) = \max_v p_{r,v}$, where $p_r = \text{softmax}(z_r)$. A two-layer MLP halting head maps $[\tilde{h}_{r,\text{query}},\, H_{\text{norm}}(z_r),\, p_{\max}(z_r)]$ to a per-step hazard $\lambda_r \in (0, 1)$, where $\tilde{h}_{r,\text{query}} = \text{sg}[h_{r,\text{query}}]$ is detached during Phase 1 and un-detached in Phase 2, while $H_{\text{norm}}(z_r)$ and $p_{\max}(z_r)$ remain detached from $z_r$ throughout training. All halting-head computations, survival products, and KL terms run in `FP32` (with mixed-precision autocast disabled) to prevent underflow in cumulative products. The truncated halting distribution is

$$q_r = \lambda_r \prod_{j=1}^{r-1}(1 - \lambda_j) \quad (r < R_{\max}), \qquad q_{R_{\max}} = 1 - \sum_{r=1}^{R_{\max}-1} q_r.$$

### 3.3 Two-Phase Decoupled Training Objective

Let $\theta$ denote the recurrent backbone and readout parameters, $\phi$ denote the halting-head parameters, and $\ell_r(\theta) = \mathcal{L}_{\text{CE}}(z_r, y)$ denote the per-step cross-entropy loss at step $r \in \{1, \dots, R_{\text{train}}\}$. Define uniform late-step supervision $\mathcal{L}_{\text{deep}}(\theta) = \frac{1}{|\mathcal{R}_{\text{deep}}|} \sum_{r \in \mathcal{R}_{\text{deep}}} \ell_r(\theta)$, where $\mathcal{R}_{\text{deep}} = \{4, 5, 6, 7\}$ on graphs ($R_{\text{train}} = 7$) and $\mathcal{R}_{\text{deep}} = \{6, 7, 8\}$ on the virtual machine ($R_{\text{train}} = 8$). Fixed-loop baselines optimize $\frac{1}{R_{\text{train}}}\sum_{r=1}^{R_{\text{train}}} \ell_r(\theta)$ uniformly across all steps.

Training uses AdamW (`base_lr = 1.5e-3`, cosine decay to `1.5e-4`, linear warmup `150` steps on graphs and `200` on VM, `batch_size = 128`, decoupled `weight_decay = 0.05` on all non-embedding weight matrices) across a three-stage hop curriculum (`[0, 1]` $\to$ `[0, 1, 2]` $\to$ `[0, 1, 2, 3, 4]`, switching at steps `900` and `1,800` of `6,000` on graphs and steps `1,000` and `2,400` of `11,000` on the VM). Adaptive models split training into two phases at $T_1 = 3,200$ (`53.3%` of steps) on graphs and $T_1 = 5,800$ (`52.7%` of steps) on the VM:

1. Phase 1 ($t < T_1$, decoupled trajectory formation):
$$\mathcal{L}_{\text{P1}}(\theta, \phi) = \mathcal{L}_{\text{deep}}(\theta) + \sum_{r=1}^{R_{\text{train}}} q_r(\phi;\,\text{sg}[h_r],\,\text{sg}[z_r]) \,\text{sg}[\ell_r(\theta)] + \beta_1 D_{\text{KL}}\!\left(q(\phi) \,\|\, P_{\text{geom}}(p_1)\right),$$
with $\beta_1 = 0.04$, $p_1 = 0.20$, and stop-gradient $\text{sg}[\cdot]$ on both the halting inputs and the per-step task losses. Consequently, $\nabla_\theta \mathcal{L}_{\text{P1}} = \nabla_\theta \mathcal{L}_{\text{deep}}(\theta)$ receives zero gradient from $q(\phi)$. Gradient norms for $\theta$ and $\phi$ are clipped independently (`max_norm = 1.0` each).
2. Phase 2 ($t \ge T_1$, coupled exit sharpening):
$$\mathcal{L}_{\text{P2}}(\theta, \phi) = \sum_{r=1}^{R_{\text{train}}} q_r \,\ell_r + 0.15\,\mathcal{L}_{\text{deep}} + \beta_2 D_{\text{KL}}\!\left(q \,\|\, P_{\text{geom}}(p_{\text{target}})\right),$$
with $\beta_2 = 0.06$, joint gradient clipping (`max_norm = 1.0`), and hidden states entering the halting head no longer detached. We compare two matched Phase-2 priors: a lower-hazard generous prior ($p_{\text{target}} = 0.12$) and a higher-hazard prior ($p_{\text{target}} = 0.50$).

### 3.4 Active-Batch Early Exit and Compute Accounting

During evaluation, cumulative halting mass $C_r = \sum_{j=1}^r q_j$ is tracked per example. When an example reaches $C_r \ge 0.65$ or $r = R_{\max}$, its logits $z_r$ are recorded and it leaves the active batch slice so subsequent core iterations run only on unresolved examples. On the checked VM evaluation batches, active-batch slicing yields `100%` argmax agreement and maximum logit difference `3.81e-6` against full unrolling at the same exit step.

To keep compute accounting consistent across architectures, we report per-example block evaluations as an architectural FLOPs proxy (distinct from batched wall-clock latency): `4.00` for the non-looped four-layer Transformer, and $1 + \bar{R}_{\text{exec}}$ (`1` entry stem plus mean executed recurrent iterations) for looped models (`5.00` for fixed $R = 4$, `8.00` for fixed `E7`, `9.00` for fixed `E8`, and `10.00` for fixed `E9`).

---

## 4. Globally Isomorphic Multi-Hop Graph Reasoning

### 4.1 Benchmark Design

We construct a globally isomorphic sink-chasing graph task (`21` nodes partitioned into three disjoint `7`-node directed chains plus `1` query token, with `3` distinct terminal sinks labeled from `8` classes). Every instance has identical degree distribution, chain count, and sequence length regardless of the hop distance $h \in \{0, 1, \dots, 6\}$ from the queried node to its sink (`H0` means the queried node is itself a sink). Node identifiers and token positions are randomly permuted per instance, no hop-count hint is provided, and models predict the sink label directly without CoT tokens. Training samples hops `0` to `4`; held-out evaluation uses freshly generated instances (`N = 120` per hop per seed) spanning `H0` to `H4` plus unseen depths `H5` and `H6`, with zero overlap against training batches. All architectures within a seed are evaluated on identical held-out batches.

### 4.2 Collapse Under an Additive Linear Ponder Penalty

In a separate three-seed study (`seeds 1201–1203`, `2,600` steps, `R_train = 6`, `R_eval = 8`, single-stage `[0..4]` training without curriculum or Phase-1 loss decoupling), we compared two adaptive arms that shared an identical `900`-step Phase 1 (expected cross-entropy plus `0.05 * KL` at `p = 0.20`) and differed in Phase 2 solely by adding a ramped linear expected-step penalty (`lambda = 0.04` ramped over `400` steps) on top of `0.005 * KL` (Table 1).

| Architecture (`660K` params, 3-seed mean ± SD, `R_eval = 8`) | `H1` Acc | `H4` Acc (ID) | `H5` Acc (OOD) | `H6` Acc (OOD) | `H0–H1` Steps | `H4–H6` Steps | Gap (`H4–6` $-$ `H0–1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Transformer (`4L`) | 91.4 ± 14.9% | 45.0 ± 7.9% | 51.7 ± 0.8% | 43.9 ± 1.0% | 4.00 ± 0.00* | 4.00 ± 0.00* | 0.00 |
| Fixed Loop (`R = 4`) | 100.0 ± 0.0% | 87.5 ± 5.8% | 68.1 ± 11.3% | 53.9 ± 7.7% | 4.00 ± 0.00 | 4.00 ± 0.00 | 0.00 |
| Fixed Loop (`R_train = 6, R_eval = 8`) | 100.0 ± 0.0% | 59.4 ± 28.8% | 57.8 ± 13.3% | 46.1 ± 12.5% | 8.00 ± 0.00 | 8.00 ± 0.00 | 0.00 |
| Adaptive (`0.005 * KL`, `lambda = 0`) | 100.0 ± 0.0% | 71.1 ± 18.6% | 65.6 ± 13.6% | 45.3 ± 10.7% | 6.15 ± 0.30 | 8.00 ± 0.00 | +1.85 |
| Adaptive (`0.005 * KL + 0.04 * E[R]`) | 99.7 ± 0.5% | 45.8 ± 1.7% | 46.1 ± 5.5% | 37.2 ± 2.5% | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 |

*Table 1: Three-seed comparison (`seeds 1201–1203`, `2,600` steps, `R_train = 6`, `R_eval = 8`) isolating an additive linear expected-step penalty (`lambda = 0.04`). Asterisks mark the non-looped 4-layer Transformer's fixed layer count rather than recurrent loops.*

Adding `0.04 * E[R]` collapsed halting to `1.00` recurrent iteration (`2` total blocks including the stem, sufficient for `H1 = 99.7%` but failing on `H4 = 45.8 ± 1.7%` and `H6 = 37.2 ± 2.5%`) on `3/3` seeds. The matched arm with `lambda = 0` maintained a `1.85`-loop separation (`6.15 ± 0.30` on `H0–H1` vs. `8.00 ± 0.00` on `H4–H6`) and reached `71.1 ± 18.6%` on `H4`. Because this single-stage experiment used a smaller budget (`2,600` steps, `R_train = 6`) than our main five-seed study, it establishes collapse specifically at this tested penalty scale (`lambda = 0.04` against `0.005 * KL`).

### 4.3 Five-Seed Convergence and Near-Linear Depth Allocation

In the five-seed graph study (`6,000` steps, `R_train = 7`, Table 2), all four recurrent architectures met the `H4 >= 90%` convergence criterion on all five seeds (`20/20` recurrent runs; two-sided 95% Wilson CI for `5/5` is `[56.6%, 100.0%]`).

| Architecture (`660K` params, 5-seed mean ± SD, `R_eval = 8`) | Conv. (`H4 >= 90%`) | `H4` Acc (ID) | `H5` Acc (OOD) | `H6` Acc (`E8`) | `H6` Acc (`E7`) | Gap (`H4–6` $-$ `H0–1`) | Block Evals (`E8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Transformer (`4L`) | 0/5 | 54.67 ± 23.34% | 43.83 ± 19.79% | 38.50 ± 9.71% | 38.50 ± 9.71% | 0.00 ± 0.00 | 4.00 ± 0.00 |
| Fixed Loop (`R = 4`) | 5/5 | 96.00 ± 1.90% | 66.00 ± 6.78% | 41.50 ± 3.41% | 41.50 ± 3.41% | 0.00 ± 0.00 | 5.00 ± 0.00 |
| Fixed Loop (`R_train = 7, R_eval = 8`) | 5/5 | 100.00 ± 0.00% | 99.33 ± 0.70% | 89.50 ± 7.98% | 88.67 ± 8.85% | 0.00 ± 0.00 | 9.00 ± 0.00 |
| Adaptive Generous (`p = 0.12`) | 5/5 | 100.00 ± 0.00% | 99.33 ± 1.49% | 96.83 ± 4.14% | 97.17 ± 3.71% | 0.02 ± 0.02 | 8.99 ± 0.01 |
| **Adaptive Higher-Hazard (`p = 0.50`)** | **5/5** | **100.00 ± 0.00%** | **99.83 ± 0.37%** | **96.17 ± 2.40%** | **96.33 ± 2.25%** | **4.26 ± 0.09** | **5.52 ± 0.17** |

*Table 2: Five-seed comparison (`seeds 1281–1285`, `N = 120` instances per hop per seed) on globally isomorphic multi-hop graphs. Block Evals reports per-example stem plus executed recurrent block evaluations under `R_eval = 8` (`E8`) over the primary six-hop batch (`H0, H1, H2, H4, H5, H6`).*

The higher-hazard adaptive model reaches `100.0%` accuracy across all five seeds on `H0` through `H4`, `99.83 ± 0.37%` on unseen `H5` (`599/600` pooled instances), and `96.17 ± 2.40%` on unseen `H6` (`96.33 ± 2.25%` at `E7`, so `E8` adds no further `H6` gain). Relative to the fixed `E8` baseline (`89.50 ± 7.98%` on `H6`, `9.00` block evaluations), the adaptive model shows a five-seed paired difference of `+6.67 ± 6.54` percentage points on `H6` (positive on `5/5` seeds) while cutting per-example block evaluations by `38.6%` on the primary six-hop batch (`5.52 ± 0.17` vs. `9.00`, paired difference `-3.48 ± 0.17` blocks; `5.50 ± 0.17` or `-38.9%` when pooling the separately sampled `H3` batch) and saving `38.6%` relative to the generous-prior control (`8.99 ± 0.01`).

Across all five seeds, mean halting depth $R(h)$ increases almost linearly from `H1` through `H6` (Table 3). Ordinary least-squares regression over the six hop means `H1` to `H6` (excluding `H0`, which sits at the observed two-loop floor `2.00` with `0.0%` step-one exits) yields slopes between `1.013` and `1.045` (mean `1.021`, sample SD `0.013`) and $R^2$ between `0.9982` and `0.9993` (mean `0.9990`). Across all `25` consecutive transitions from `H1` to `H6` across the five seeds, every step increment $R(h+1) - R(h)$ lies in `[0.90, 1.26]`. Seed `1283` exhibits observed means near $h + 1$ (`[2.00, 2.00, 3.00, 4.00, 5.00, 6.03, 7.29]`, fitted intercept `0.90`), whereas the other four seeds have fitted intercepts between `1.44` and `1.49`.

| Seed | `H0` | `H1` | `H2` | `H3` | `H4` | `H5` | `H6` | Slope (`H1–H6`) | Intercept | `R^2` | Block Evals |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1281 | 2.00 | 2.43 | 3.54 | 4.44 | 5.49 | 6.46 | 7.58 | 1.016 | 1.44 | 0.9992 | 5.58 |
| 1282 | 2.00 | 2.48 | 3.58 | 4.48 | 5.54 | 6.49 | 7.61 | 1.013 | 1.49 | 0.9993 | 5.62 |
| 1283 | 2.00 | 2.00 | 3.00 | 4.00 | 5.00 | 6.03 | 7.29 | 1.045 | 0.90 | 0.9982 | 5.22 |
| 1284 | 2.00 | 2.43 | 3.55 | 4.45 | 5.53 | 6.46 | 7.59 | 1.017 | 1.44 | 0.9992 | 5.59 |
| 1285 | 2.00 | 2.45 | 3.55 | 4.46 | 5.54 | 6.46 | 7.58 | 1.014 | 1.46 | 0.9992 | 5.60 |
| **Mean ± SD** | **2.00 ± 0.00** | **2.36 ± 0.20** | **3.45 ± 0.25** | **4.37 ± 0.21** | **5.42 ± 0.24** | **6.38 ± 0.19** | **7.53 ± 0.13** | **1.021 ± 0.013** | **1.34 ± 0.25** | **0.9990** | **5.52 ± 0.17** |

*Table 3: Per-seed mean executed loops $R(h)$ across `H0` to `H6` (`R_eval = 8`) for the higher-hazard adaptive model (`p = 0.50`) on isomorphic graphs, with ordinary least-squares fits over `H1` to `H6`. Block Evals reports $1 + \bar{R}_{\text{exec}}$ over the primary six-hop batch (`5.52 ± 0.17`, `-38.6%` vs. `9.00`); pooling the separate `H3` batch gives `5.50 ± 0.17` (`-38.9%`).*

### 4.4 Sensitivity to Predictive-Confidence Masking

To test whether the learned exit policy responds to `[H_norm, p_max]`, we set both scalar inputs to zero at inference across all five seeds. On the higher-hazard model, zero-masking increased mean exit depth by `+0.89` to `+1.43` loops (`mean = +1.07 ± 0.21` loops across seeds `1281–1285`: `+0.887`, `+1.431`, `+0.929`, `+1.031`, `+1.065`) and reduced the `H4–6` minus `H0–1` gap by `0.13` to `0.50` loops. On the generous-prior control, the shift was `+0.001` to `+0.017` loops, bounded by a ceiling effect because that arm already averages `8.99` of `9.00` block evaluations. Because setting `[H_norm, p_max] = [0, 0]` creates an out-of-distribution input pair (no simplex distribution has both zero entropy and zero maximum probability), this test demonstrates sensitivity to the confidence pathway without isolating hidden-state versus confidence contributions.

---

## 5. Data-Dependent Branching Without Static Graph Topology

### 5.1 Predicated `Z_4` Register Virtual Machine

On pointer-chasing graphs, attention heads could still exploit static path topology without executing sequential state transitions. To test whether adaptive depth responds to runtime state updates over identical program text, we evaluate a predicated non-commutative `Z_4` branching register virtual machine. Each input encodes an initial two-bit accumulator `init_acc` $\in \mathbb{Z}_4$, a starting program counter `start_pc`, and a shuffled table of instruction rows (`16` instructions in the standard suite, `2` to `4` `HALT` rows with distinct return values in $\mathbb{Z}_8$, and the remainder 2-out-regular branching rows with `nxt0 != nxt1` and no self-loops). At each step, if `pc` is a `HALT` row, execution terminates and outputs its return value; otherwise, the live parity bit `acc & 1` selects the guard branch `(pc, acc & 1)` yielding `(op, imm, nxt_pc)`, where `ADD` updates `acc = (acc + imm) mod 4` and `ROTXOR2` applies a two-bit cyclic left rotation followed by XOR with `imm`, then jumps to `nxt_pc`. Because the next instruction depends on the live accumulator, static instruction structure alone does not fix execution length.

Models use `1.03M` matched parameters (`d_model = 160`, `n_heads = 5`, `FP32`), trained for `11,000` steps (`R_train = 8`, curriculum stage transitions at steps `1,000` and `2,400`, Phase 1 ending at step `5,800`, five seeds `1301–1305`) on traces of `0` to `4` steps and evaluated under `R_eval = 9` (`E9`, `10.00` full block evaluations, `N = 120` held-out instances per depth) alongside three targeted diagnostics:

1. Same-program counterfactual branching (`120` pairs): bit-for-bit identical instruction tables and `start_pc`, altering only the single `init_acc` token so one member halts in `1` to `2` steps and the other executes `5` to `6` steps.
2. Variable-length dead-code sweep: newly sampled programs of lengths `L = 12`, `18`, and `22` (`40` instances per length-depth cell, containing `2`, `3`, and `4` `HALT` rows plus unreachable instructions and cycles).
3. Causal early truncation (`R = 2` on `H4` to `H6`, `N = 360`) and confidence-feature perturbation, comparing both `[0, 0]` zero-masking and a marginal-preserving cross-sample permutation (jointly permuting `[H_norm, p_max]` across batch examples via a fixed derangement shared across recurrent steps).

### 5.2 Aggregate Five-Seed Results and Schedule Sensitivity

Unlike the graph benchmark, convergence on the `Z_4` branching VM was partial across all recurrent architectures under the fixed `2,400`-step Stage-2 curriculum exit (`2/5` for fixed `R = 4`, `3/5` for fixed `R = 8`, `1/5` for generous adaptive, and `2/5` for higher-hazard adaptive; two-sided 95% Wilson CI for `2/5` is `[11.8%, 76.9%]`; Table 4). Five-seed aggregate accuracy on `H4` (`66.0 ± 27.7%`) and counterfactual pairs (`43.5 ± 28.0%`) for the higher-hazard adaptive model trails the fixed `R_train = 8, R_eval = 9` baseline (`83.0 ± 21.3%` on `H4`, `55.8 ± 26.8%` counterfactual), yielding no aggregate accuracy advantage on this benchmark.

| Architecture (`1.03M` params, `R_eval = 9` / `E9`) | Conv. (`H4 >= 90%`) | `H4` Acc (ID) | `H5` Acc (OOD) | `H6` Acc (OOD) | `CF` Both (`Delta R`) | Mean Slope (Mean `R^2`) | Block Evals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed Transformer (`4L`, 5-seed) | 0/5 | 47.8 ± 3.0% | 51.5 ± 2.9% | 51.0 ± 3.6% | 16.2 ± 7.5% (0.00) | N/A | 4.00 ± 0.00 |
| Fixed Loop (`R = 4`, 5-seed) | 2/5 | 80.8 ± 17.6% | 46.7 ± 2.1% | 48.0 ± 3.0% | 35.7 ± 8.0% (0.00) | N/A | 5.00 ± 0.00 |
| Fixed Loop (`R_train = 8, R_eval = 9`, 5-seed) | 3/5 | 83.0 ± 21.3% | 73.3 ± 20.5% | 52.8 ± 9.8% | 55.8 ± 26.8% (0.00) | N/A | 10.00 ± 0.00 |
| Adaptive Generous (`p = 0.12`, 5-seed) | 1/5 | 66.2 ± 22.0% | 61.3 ± 20.7% | 58.3 ± 17.6% | 42.5 ± 26.6% (+0.09) | 0.028 (0.511) | 9.92 ± 0.02 |
| **Adaptive Higher-Hazard (`p = 0.50`, 5-seed)** | **2/5** | **66.0 ± 27.7%** | **63.2 ± 16.8%** | **52.2 ± 11.5%** | **43.5 ± 28.0% (+1.70)** | **0.453 (0.676)** | **4.67 ± 1.02** |
| *Exploratory: converged seed `1303`* | *1/1* | *98.3%* | *91.7%* | *70.8%* | *85.0% (+3.95)* | *1.062 (0.999)* | *5.66* |
| *Exploratory: converged seed `1305`* | *1/1* | *94.2%* | *65.0%* | *40.0%* | *55.8% (+3.28)* | *0.815 (0.947)* | *5.88* |

*Table 4: Predicated `Z_4` branching register-VM results (`1.03M` parameters, pure `FP32`, `R_eval = 9`). Five-seed means ± sample SDs include non-converged seeds. Slope and $R^2$ report the five-seed means of per-seed ordinary least-squares fits over `H1–H6` (fitting on five-seed averaged depths instead gives $R^2 \approx 0.950$). Constant-depth baselines report N/A for regression $R^2$. Bottom italicized rows characterize the two individual seeds meeting `H4 >= 90%`.*

The three non-converged adaptive seeds (`1301`, `1302`, `1304`) stalled between `45.0%` and `46.7%` on `H4` and between `46.7%` and `55.0%` on `H5–H6`, with flat halting slopes (`0.11` to `0.14`) and low counterfactual accuracy (`11.7%`, `32.5%`, `32.5%`). To test whether a mastery-gated curriculum holding the learning rate flat at `1.5e-3` until Stage-1 mastery improves reliability, we ran a matched five-seed intervention across all five architectures (`25` runs, caps up to `12,000` steps). Under that combined schedule and learning-rate change, `0/25` runs cleared Stage 1 early, and five-seed mean `H4` accuracy fell across every recurrent arm: fixed `R = 8` dropped from `83.0%` to `38.8%` (`-44.2` pp), fixed `R = 4` from `80.8%` to `47.8%` (`-33.0` pp), generous adaptive from `66.2%` to `43.5%` (`-22.7` pp), and higher-hazard adaptive from `66.0%` to `51.0%` (`-15.0` pp). Because this run changed curriculum gating, stage duration, and learning-rate decay together, it shows that naive flat-LR mastery holding worsens optimization without isolating learning-rate annealing alone.

### 5.3 Exploratory Analysis of the Two Converged Seeds

Both converged seeds (`1303` and `1305`) learned data-dependent depth adaptation, yet diverged sharply in out-of-distribution accuracy. Seed `1303` reaches `100.0%` on `H0` to `H3`, `98.3%` on `H4`, `91.7%` on `H5`, and `70.8%` on `H6`, with mean executed loops `R(0..6) = [2.00, 2.53, 3.48, 4.48, 5.61, 6.77, 7.77]` (`slope = 1.062`, $R^2 = 0.9990$, at least `95.8%` of exits within `+-1` step of the median) and `5.66` per-example block evaluations (`-43.4%` vs. `10.00`). Seed `1305` reaches `100.0%` on `H0` to `H2`, `97.5%` on `H3`, and `94.2%` on `H4`, but drops to `65.0%` on `H5` and `40.0%` on `H6` as its halting depth saturates (`6.88` to `6.87` loops, `slope = 0.815`, $R^2 = 0.947$, `5.88` block evaluations, `-41.2%`).

Holding program instructions and `start_pc` bit-identical while changing only `init_acc` (`N = 120` pairs), both converged seeds increase depth on all `120/120` pairs and expand by at least two loops on `119/120` pairs (`99.2%`). Seed `1303` solves both branches on `102/120` pairs (`85.0%`, 95% Wilson CI `[77.5%, 90.3%]`, `120/120` short and `102/120` long) while raising mean loops from `3.07` to `7.02` (`+3.95` loops). Seed `1305` solves both branches on `67/120` pairs (`55.8%`, 95% Wilson CI `[46.9%, 64.4%]`) while raising mean loops from `3.64` to `6.92` (`+3.28` loops). Adaptive depth therefore responds to runtime execution demands driven by a single initial register token over fixed program text, although this test does not separate step-by-step symbolic simulation from parallel trajectory evaluation over the four-state register space.

Across dead-code program lengths `L = 12`, `18`, and `22` (`40` instances per cell; Appendix A), fitted `H1–H6` slopes stay relatively stable for both seeds (`1303`: `1.076`, `1.075`, `1.047`; `1305`: `0.819`, `0.818`, `0.845`). Prediction accuracy again diverges: seed `1303` maintains `H4 = 97.5%–100.0%` and `H6 = 62.5%–72.5%`, whereas seed `1305` drops by `10.0` pp on `H4` (`97.5%` to `87.5%`), `25.0` pp on `H5` (`75.0%` to `50.0%`), and `20.0` pp on `H6` (`55.0%` to `35.0%`) as length increases from `12` to `22`.

Truncating execution at `R = 2` on `H4–H6` (`N = 360`) lowers accuracy from `86.9%` untruncated to `14.4%` (`52/360`) on seed `1303` and from `66.4%` untruncated to `14.2%` (`51/360`) on seed `1305`, close to the `12.5%` uniform-guessing baseline (`Z_8` return labels), confirming that later latent iterations are required for accuracy. Under confidence-feature perturbation on seed `1303`, unperturbed mean loops (`4.662`) increase to `5.255` (`+0.593`) under `[0, 0]` masking and `5.025` (`+0.363`) under cross-sample permutation (`H0` exits disperse from `120/120` at step `2` to `31/74/15` across steps `2/3/4`), while `H4` (`98.3%`), `H5` (`90.8%–91.7%`), and `H6` (`70.8%`) accuracy stay near baseline. On seed `1305`, unperturbed mean loops (`4.885`) shift to `5.081` (`+0.196`) under zero-masking and `5.063` (`+0.178`) under permutation (`H0` exits shift from `117/3` to `45/73/2` across steps `2/3/4`), leaving `H4–H6` accuracy nearly unchanged (`94.2%`, `65.0%`, `40.8%–41.7%`). Both seeds show measurable exit-timing sensitivity to predictive-confidence features while retaining monotonic depth ordering under permutation.

---

## 6. Discussion and Limitations

Our experiments separate whether a looped Transformer can allocate depth in proportion to algorithmic trace length from whether a training recipe achieves that behavior reliably across seeds and outperforms fixed-depth loops in aggregate accuracy. On globally isomorphic multi-hop graphs, the two-phase geometric-KL recipe achieves `5/5` convergence, near-linear depth allocation with slopes `1.013` to `1.045` ($R^2 \ge 0.998$), a paired five-seed `H6` difference of `+6.67 ± 6.54` pp over fixed `E8`, and `38.6%` fewer per-example block evaluations (`38.9%` pooling `H3`). On the non-commutative `Z_4` branching virtual machine, both converged seeds expand depth on `120/120` same-program counterfactual pairs (`119/120` by at least two loops), while five-seed aggregate accuracy (`66.0%` on `H4`) remains below the fixed-loop baseline (`83.0%`).

Four limitations bound these findings. First, the two-phase recipe was evaluated as a whole, and fixed baselines used uniform all-step supervision whereas adaptive models used Phase-1 late-step supervision; single-factor ablations isolating stop-gradient loss decoupling, split clipping, and supervision depth remain needed. Second, only `2/5` higher-hazard adaptive seeds (`95%` Wilson CI `[11.8%, 76.9%]`) converged on the `Z_4` VM under the fixed schedule, and the combined mastery-gated flat-LR schedule degraded every recurrent baseline. Third, the near-unit-slope regressions fit six hop means (`H1` to `H6`), only two of which (`H5`, `H6`) lie outside the training distribution, and fitted intercepts vary across graph seeds (`0.90` vs. `1.44–1.49`), shifting baseline compute by `~0.4` blocks per query. Fourth, zero-masking `[H_norm, p_max]` produces an invalid confidence pair, and all models span `660K` to `1.03M` parameters on exact algorithmic benchmarks; testing pure hidden-state versus pure confidence halting heads and evaluating decoupled geometric-KL halting at language-model scale alongside fixed-depth methods such as Polyphase looping (Wang et al., 2026) remain open next steps.

Across the two benchmarks, depth allocation and predictive accuracy diverged. On graphs, all five seeds learned approximately one additional iteration per hop. On branching programs, the two converged models consistently allocated more computation to longer execution paths, yet their six-step accuracies differed by `30.8` percentage points. Learning when to continue and learning how to use the additional computation appear to pose distinct challenges for recurrent Transformers.

---

## References

- Banino, A., Balaguer, J., & Blundell, C. (2021). *PonderNet: Learning to Ponder*. arXiv:2107.05407.
- Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2019). *Universal Transformers*. ICLR 2019 (arXiv:1807.03819).
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. NeurIPS 2025 (arXiv:2502.05171).
- Graves, A. (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983.
- Popescu, A. C., Sáez de Ocáriz Borde, H., & Liò, P. (2026). *Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts*. arXiv:2607.20519.
- Wang, Z., Geng, S., Chen, H., Sun, C., Wang, Z., & Ge, Y. (2026). *Polyphase Looped Language Models*. arXiv:2612.39608.
- Zhu, R.-J., et al. (2025). *Scaling Latent Reasoning via Looped Language Models*. arXiv:2510.25741.

---

## Appendix A. Variable-Length Dead-Code Sweep on the Predicated `Z_4` Register VM

Table 5 reports accuracy and ordinary least-squares `H1–H6` halting-depth fits across newly sampled branching programs of lengths `L = 12`, `18`, and `22` (`2`, `3`, and `4` `HALT` instructions respectively; `40` held-out instances per length-depth cell) for both converged higher-hazard seeds (`1303` and `1305`).

| Seed & Program Length | `H4` Acc | `H5` Acc (OOD) | `H6` Acc (OOD) | Slope (`H1–H6`) | Intercept | `R^2` (`H1–H6`) |
|---|---:|---:|---:|---:|---:|---:|
| Seed `1303`, `L = 12` | 100.0% | 100.0% | 62.5% | 1.076 | 1.36 | 0.9944 |
| Seed `1303`, `L = 18` | 100.0% | 100.0% | 67.5% | 1.075 | 1.35 | 0.9961 |
| Seed `1303`, `L = 22` | 97.5% | 87.5% | 72.5% | 1.047 | 1.36 | 0.9993 |
| Seed `1305`, `L = 12` | 97.5% | 75.0% | 55.0% | 0.819 | 2.51 | 0.9440 |
| Seed `1305`, `L = 18` | 90.0% | 70.0% | 50.0% | 0.818 | 2.49 | 0.9371 |
| Seed `1305`, `L = 22` | 87.5% | 50.0% | 35.0% | 0.845 | 2.41 | 0.9496 |

*Table 5: Out-of-distribution accuracy and halting-depth fits across dead-code program lengths on the predicated `Z_4` branching VM (`N = 40` instances per cell).*
