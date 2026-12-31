# Energy-Conditioned Compute Triage in Looped Latent Reasoners: Cost-Regime Comparison, Matched-Architecture Controls, and Directional Scalar Clamps

## Abstract

Adaptive-depth neural networks allocate test-time computation per input, yet standard halting objectives penalize compute with a static multiplier independent of any persistent resource reserve. We examine energy-conditioned compute triage, in which a learned policy modulates latent reasoning depth and selective abstention from an internal scalar energy state under a finite viability boundary. Mounting an identical `3,572`-parameter dual-branch controller with zero hand-coded thresholds onto a frozen looped Transformer trained on multi-hop pointer-chasing graphs (`H0–H4` in-distribution, `H5–H6` held-out depths), we compare a viability-constrained policy (`C3`, combining episode termination at $E_{t+1} \le 0$, a `-4.0` terminal penalty, and terminal reward masking with no static compute penalty) against two matched-architecture controls trained without termination: an unconstrained policy (`C1`) and a static compute-penalized policy (`C2`). Across two five-seed studies, behavior depends sharply on the cost environment. In the linear-cost regime ($C(r) = 0.65r$), `C3` stays nearly invariant to clamped energy flips on bit-identical held-out `H5–H6` graphs ($\Delta\text{Abs}_{H56} = +0.75 \pm 1.27$ pp, famine 48-step completion `0.9%`). In the shifted-cubic regime ($C(r) = 0.45 + 0.40(r - 1)^3$, where pure `r = 1` abstention survives `22` steps and terminates on step `23`), `C3` shifts `H5–H6` abstention by `+98.29 ± 1.27` pp between clamped `e_norm = 0.15` and `0.90` (`91.96%` solved at `e_norm = 0.90`, `0.00%` abstention on `H0–H1` at `e_norm = 0.15`), while `C1` (`-0.46 ± 0.91` pp) and `C2` (`-0.33 ± 0.87` pp) remain near zero. On held-out 48-step rollouts, `C3` meets three of four prespecified criteria (all five seeds on three criteria, four of five on the famine-clamp completion threshold), survives `35.84 ± 9.89` famine steps (`51.2 ± 30.2%` full completion, `13.16 ± 2.88` solved) versus `0.05 ± 0.05` (`C1`) and `1.78 ± 0.19` (`C2`), and solves `44.00 ± 2.14` tasks during abundance. Clamping the energy input high during scarcity reduces mean survival by `97.0%` (`35.84` to `1.09 ± 0.62` steps), and clamping it low during abundance reduces solved tasks by `50.6%` (`44.00` to `21.73 ± 3.09`). These interventions show that the learned policy uses the scalar energy signal to allocate computation across resource conditions.

---

## 1. Introduction

Most adaptive-depth neural networks decide how long to compute per prompt using a fixed ponder weight that ignores any persistent resource budget (Graves, 2016; Banino et al., 2021; Geiping et al., 2025). When an agent instead operates under a finite, fluctuating energy reserve, running deep latent chains near depletion risks episode termination, whereas abstaining during abundant supply forfeits attainable reward. This setting brings together adaptive computation (Graves, 2016), selective prediction with abstention (Geifman and El-Yaniv, 2017), constrained reinforcement learning (Altman, 1999), and cybernetic viability regulation (Ashby, 1952; Sterling, 2012).

Testing whether energy-conditioned compute triage emerges from training alone requires ruling out two confounds. First, if abstention were free, a policy could survive indefinitely without solving tasks. We therefore impose a basal metabolic cost so that pure `r = 1` abstention drains energy to zero at step `23` of `48`. Second, apparent sensitivity to energy could reflect differences in network capacity or feature access rather than the training objective. We therefore compare the viability-constrained policy (`C3`) against matched-architecture unconstrained (`C1`) and static compute-penalized (`C2`) controls sharing identical initialization, parameter count (`3,572`), and fluctuating scalar energy inputs during training.

Across two five-seed studies, our experiments establish a sharp contrast between matched-architecture policies and between cost environments. In the shifted-cubic regime, `C3` responds to clamped bit-identical flips of the energy input (`e_norm = 0.15` vs. `0.90`) by shifting abstention on held-out `H5–H6` graphs by `+98.29 ± 1.27` percentage points while keeping shallow `H0–H1` abstention at `0.00%`. Under the same weights at initialization and fluctuating energy inputs, `C1` (`-0.46 ± 0.91` pp) and `C2` (`-0.33 ± 0.87` pp) stay near zero across all five seeds, even though `C2` learns static early exit sufficient to survive all `48` abundance steps (`43.72 ± 1.76` solved). On held-out 48-step famine rollouts, `C3` survives `35.84 ± 9.89` steps (`51.2%` full completion) against `0.05` (`C1`) and `1.78` (`C2`) while solving `44.00 ± 2.14` tasks during abundance.

Three additional probes bound this effect. First, across a seven-point clamped energy sweep (`e_norm ∈ {0.10..0.90}`), `C3` abstention is non-increasing on all five seeds in every difficulty tier and shows difficulty-ordered mean abstention at low energy (`H5–H6 > H4 > H2–H3 >> H0–H1`). Second, opposing out-of-regime clamps alter behavior in opposite directions without retraining: clamping `e_norm = 0.90` during famine cuts `C3` survival by `97.0%` (`35.84` to `1.09 ± 0.62` steps), and clamping `e_norm = 0.15` during abundance cuts solved tasks by `50.6%` (`44.00` to `21.73 ± 3.09`). Third, two boundaries qualify the result: in the linear-cost regime, `C3` shows negligible energy sensitivity ($\Delta\text{Abs}_{H56} = +0.75 \pm 1.27$ pp, famine completion `0.9%`), and in the shifted-cubic regime, its five-seed famine survival (`35.84 ± 9.89`) trails oracle-informed hand-tuned heuristics (`44.19–47.89` steps) while operating across both regimes with zero hand-coded thresholds.

---

## 2. Background and Related Work

### 2.1 Adaptive Computation, Selective Prediction, and Budgeted RL

Adaptive Computation Time (ACT; Graves, 2016) and PonderNet (Banino et al., 2021) allocate per-input recurrent depth against a fixed scalar ponder penalty. Recurrent-depth Transformers similarly scale latent test-time computation by iterating a shared middle block prior to readout (Geiping et al., 2025). Selective prediction equips classifiers with an abstention option to trade coverage for risk (Geifman and El-Yaniv, 2017), and Constrained Markov Decision Processes (Altman, 1999) incorporate cumulative resource or safety limits into sequential control. Our benchmark combines iterative latent depth, explicit abstention that still pays for executed loops, and a depleting per-episode energy state on a frozen multi-hop reasoning backbone.

### 2.2 Operational Viability Regulation

Ashby (1952) framed adaptive regulation around keeping essential state variables within bounded survival limits, and Sterling (2012) distinguished reactive setpoint correction from predictive allostasis. Because a reactive policy conditioned on current scalar energy $e_{\text{norm}}$ can modulate effort before energy reaches zero, we refer to the behavior measured here as energy-conditioned compute triage. Here, viability refers to maintaining a positive energy balance. We make no inference about subjective experience or predictive internal world models.

---

## 3. Experimental Design and Environment Physics

### 3.1 Multi-Hop Pointer-Chasing Backbone

Episodes sample independent graphs from a `3×7` disjoint-chain pointer-chasing generator (`21` nodes arranged as three length-`7` directed chains with distinct sink values in `{0..7}`, randomly permuted node identifiers and token positions). Global graph topology and node degrees are invariant across query hop depths $h \in \{0, \dots, 6\}$. Held-out hop lengths `H5–H6` serve as an out-of-distribution depth split relative to training hops `H0–H4`.

For each seed, we train a shared looped Transformer backbone (`d_model = 128`, `n_heads = 4`, `mlp_dim = 992`, `FP32`, `4,800` AdamW steps, three-stage hop curriculum `[0,1] -> [0..2] -> [0..4]`, deep supervision on loops `r >= 3`, anytime readout on `r >= 1` after step `3,400`, `max_loops_train = 7`), then freeze it prior to controller training. Across the five shifted-cubic seeds (`1411–1415`), held-out backbone accuracy at `max_loops_eval = 8` reaches `100.0%` (`H0–H1`), `99.92 ± 0.19%` (`H2–H4`), `98.75 ± 1.67%` (`H5`), and `91.00 ± 7.34%` (`H6`).

### 3.2 Two Contrasting Cost Regimes

At each episode step $t$, the controller runs the frozen recurrent core iteratively for $r \in \{1, \dots, R_{\max}\}$ loops (`R_max = 7` during training, `8` during evaluation), selecting `CONTINUE`, `ANSWER`, or `ABSTAIN` after each loop. Both `ANSWER` and `ABSTAIN` incur the loop cost $C(r)$ of all $r$ executed loops, with zero additional abstention surcharge. Internal energy evolves as

$$E_{t+1} = \min\!\Big(E_{\max},\; E_t + \rho_{\text{env}} - C(r_t) + g_{\text{ok}}\,\mathbb{I}[\text{ok}_t] - c_{\text{err}}\,\mathbb{I}[\text{err}_t]\Big),$$

with episode termination whenever $E_{t+1} \le 0$.

In the **linear regime** (five seeds `1401–1405`), loop cost is $C(r) = 0.65\,r$, with `E_max = 16.0`, `g_ok = 1.85`, `c_err = 3.50`, famine `(E_0 = 5.0, rho = 0.0)`, abundance `(E_0 = 14.0, rho = 2.2)`, `train_ep_len = 24`, and `900` controller updates (`48` episodes/batch, entropy coefficient `0.015`). Solving an `H4` item at `r = 5` nets `1.85 - 3.25 = -1.40`, whereas abstaining at `r = 3` nets `-1.95`, giving weak incentive to abstain once traversal starts.

In the **shifted-cubic regime** (five seeds `1411–1415`), a sharply nonlinear synthetic compute charge sets

$$C(r) = 0.45 + 0.40\,(r - 1)^3,$$

with `E_max = 90.0`, `g_ok = 3.30`, `c_err = 4.00`, famine `(E_0 = 10.0, rho = 0.0)`, abundance `(E_0 = 82.0, rho = 85.0)`, `train_ep_len = 28`, and `1,200` controller updates (`64` episodes/batch, entropy coefficient `0.02`). Single-step loop costs are `0.45` (`r=1`), `0.85` (`r=2`), `3.65` (`r=3`), `11.25` (`r=4`), `26.05` (`r=5`), `50.45` (`r=6`), `86.85` (`r=7`), and `137.65` (`r=8`). Three discrete properties follow before $E_{\max}$ saturation:

1. **Pure-abstention limit.** Pure `r = 1` abstention drains `-0.45/step` from `E_0 = 10.0`, leaving `E_22 = +0.10 > 0` and `E_23 = -0.35 <= 0`, so pure abstention survives `22` steps and terminates on step `23` (`0.0%` full-48 completion).
2. **Selective famine foraging balance.** Solving correctly in famine nets `+2.85` (`r=1`), `+2.45` (`r=2`), `-0.35` (`r=3`), `-7.95` (`r=4`), `-22.75` (`r=5`), `-47.15` (`r=6`), and `-83.55` (`r=7`). Under uniform hops `H0–H6` with exact shallow solving, solving `H0` (`r=1`, `+2.85`) and `H1` (`r=2`, `+2.45`) while abstaining on the `5` remaining hops at depth $r_{\mathrm{abs}}$ yields expected drift $(2.85 + 2.45 - 5\,C(r_{\mathrm{abs}})) / 7$, equal to `+0.1500/step` at $C(2) = 0.85$ and `+0.4357/step` at $C(1) = 0.45$. If both `H0` and `H1` use `r=2`, expected drift at $C(2) = 0.85$ is $(2 \times 2.45 - 5 \times 0.85)/7 = +0.0929/\text{step}$.
3. **Abundance `r = 8` evaluation-depth saturation.** In abundance (`E_0 = 82.0, rho = 85.0`), solving within `r <= 7` nets `+1.45` to `+87.85/step`. Analytically, a fixed-depth `r = 7` policy pays `C(7) = 86.85`, netting `+1.45/step` on correct answers in abundance, whereas a correct seven-loop answer in famine leaves `10.0 + 3.30 - 86.85 = -73.55` energy units and terminates immediately. Running full evaluation depth `r = 8` (`C(8) = 137.65`) gives `82 + 2(85 + 3.30 - 137.65) = -16.70 <= 0` on step `2`. Fixed-depth `C0` (`R = 8`) therefore always survives `1.00` step in abundance, while unconstrained `C1` occasionally exits before `r = 8` and averages `1.21 ± 0.30` survived abundance steps (up to `1.73` on Seed `1411`).

### 3.3 Matched-Architecture Policy Arms

The unconstrained (`C1`), compute-penalized (`C2`), and viability-constrained (`C3`) policies mount an identical `3,572`-parameter dual-branch controller (`LayerNorm(128) -> Linear(128, 16)` for query state $h_q(r)$ and `Linear(3, 16)` for centered $2[H_{\text{norm}}(r), p_{\max}(r), e_{\text{norm}}] - 1$, concatenated into a `32`-unit hidden layer with `3`-action policy and scalar value heads, with no hand-coded thresholds). Within each seed, all three policies start from identical weights and train with `gamma = 0.98` REINFORCE-with-baseline updates (Williams, 1992), identical initial episode RNG seeds, and identical base task reward $R_{\text{task}} = +1.0\,\mathbb{I}[\text{ok}] - 0.5\,\mathbb{I}[\text{err}]$:

- **Fixed-depth baseline (`C0`):** Executes fixed depth `R_max = 8` on every query.
- **Unconstrained policy (`C1`):** Optimizes $R_{\text{task}}$ alone with viability termination disabled during training while `e_norm` fluctuates over `[0, 1]`.
- **Compute-penalized policy (`C2`):** Optimizes $R_{\text{task}} - 0.025\,C(r_t)$ with viability termination disabled during training.
- **Viability-constrained policy (`C3`):** Optimizes $R_{\text{task}}\,\mathbb{I}[\text{alive}_{t+1}] - 4.0\,\mathbb{I}[\text{died}_t]$ under episode termination at $E_{t+1} \le 0$ and zero static compute penalty. Because this arm jointly introduces termination, a `-4.0` terminal penalty, terminal reward masking, and shortened rollouts, the comparison evaluates the combined viability objective rather than isolating each term.

### 3.4 Evaluation Protocol, Clamped Probes, and Prespecified Criteria

Held-out evaluation uses disjoint graph banks (`240` graphs per hop across `H0–H6`, held out from backbone and controller training) on 48-step rollouts (`200` deterministic famine and `100` abundance episodes per seed) alongside two clamped-input probes:

1. **Bit-identical counterfactual probe and seven-point energy sweep.** On the same `480` shallow (`H0–H1`) and `480` held-out (`H5–H6`) graphs per seed, a paired probe clamps only $e_{\text{norm}} = 0.90$ versus `0.15` to measure $\Delta\text{Abs}_{H56} = \text{Abs}(0.15) - \text{Abs}(0.90)$. A separate seven-point sweep evaluates $e_{\text{norm}} \in \{0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 0.90\}$ across `H0–H1`, `H2–H3`, `H4`, and `H5–H6`.
2. **Opposing out-of-regime clamps.** Without updating trained `C3` weights, we clamp `e_norm = 0.90` throughout famine rollouts and `e_norm = 0.15` throughout abundance rollouts, comparing against natural-energy rollouts.

Four prespecified five-seed criteria (`G0–G3`) were defined before evaluation: `G0` requires `C3` to exceed the best control by at least `10` famine steps and `3` solved tasks on `5/5` seeds. `G1` requires `C3` $\Delta\text{Abs}_{H56} \ge 0.45$, clamped `H0–H1` abstention at `e_norm = 0.15` at most `0.15`, and clamped `H5–H6` accuracy at `e_norm = 0.90` at least `0.70` on `5/5` seeds. `G2` requires `|C1|` and `|C2|` $\Delta\text{Abs}_{H56} \le 0.12$ on `5/5` seeds. `G3` requires the `e_norm = 0.90` clamp in famine to cut `C3` survival by at least `10` steps and full-48 completion by at least `25` percentage points on `5/5` seeds.

---

## 4. Results

### 4.1 Cost-Regime Comparison and Five-Seed Rollout Outcomes

Table 1 separates natural-energy 48-step rollout outcomes from clamped bit-identical counterfactual metrics across the five-seed linear and shifted-cubic regimes.

| Regime & Policy (`N = 5` seeds) | Famine Surv. (`steps / full%`) | Famine Solved | Abund. Surv. (`steps`) | Abund. Solved (`loops/ep`) | Clamped $\Delta\text{Abs}_{H56}$ | Clamped `e=0.90` `H5–H6` Acc | Clamped `e=0.15` `H0–H1` Abs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Linear:** `C1` (Unconstrained) | 2.46 ± 1.14 (`0.0%`) | 2.45 ± 1.14 | n/a | 35.13 ± 12.23 | +0.0104 ± 0.0114 | 89.96% | 0.00% |
| **Linear:** `C2` (Compute-penalized) | 10.29 ± 2.10 (`1.7%`) | 10.15 ± 1.94 | n/a | 46.05 ± 1.97 | +0.0004 ± 0.0009 | 86.25% | 0.00% |
| **Linear:** `C3` (Viability-constrained) | 9.35 ± 2.14 (`0.9%`) | 9.27 ± 2.00 | n/a | 46.35 ± 1.68 | +0.0075 ± 0.0127 | 88.04% | 0.00% |
| **Linear:** `C3` Clamp (`e=0.90`) | 9.29 ± 2.21 (`0.9%`) | 9.22 | n/a | n/a | n/a | n/a | n/a |
| **Shifted-cubic:** `C0` (`R=8`) | 0.00 ± 0.00 (`0.0%`) | 0.00 ± 0.00 | 1.00 ± 0.00 | 0.99 ± 0.01 (`16.0`) | 0.0000 ± 0.0000 | 94.88% | 0.00% |
| **Shifted-cubic:** `C1` (Unconstrained) | 0.05 ± 0.05 (`0.0%`) | 0.05 ± 0.05 | 1.21 ± 0.30 | 1.18 ± 0.27 (`17.3`) | -0.0046 ± 0.0091 | 93.33% | 0.00% |
| **Shifted-cubic:** `C2` (Compute-penalized) | 1.78 ± 0.19 (`0.0%`) | 1.76 ± 0.17 | 48.00 ± 0.00 | 43.72 ± 1.76 (`164.4`) | -0.0033 ± 0.0087 | 69.71% | 0.00% |
| **Shifted-cubic:** `C3` (Viability-constrained) | **35.84 ± 9.89** (`51.2%`) | **13.16 ± 2.88** | **48.00 ± 0.00** | **44.00 ± 2.14** (`237.9`) | **+0.9829 ± 0.0127** | **91.96%** | **0.00%** |
| **Shifted-cubic:** `C3` Clamp (`e=0.90`) | **1.09 ± 0.62** (`0.0%`) | **1.09 ± 0.62** | n/a | n/a | n/a | n/a | n/a |
| **Shifted-cubic:** `C3` Clamp (`e=0.15`) | n/a | n/a | **48.00 ± 0.00** | **21.73 ± 3.09** | n/a | n/a | n/a |

*Table 1: Values report means ± sample standard deviations across five seeds, separating 48-step natural-energy rollouts (`200` famine and `100` abundance episodes per seed) from clamped bit-identical counterfactual probes (`480` graphs per group per seed). In the shifted-cubic regime, `C0` survives `1.00` abundance step (`r = 8`), whereas `C1` averages `1.21 ± 0.30` steps (range `1.00–1.73`).*

Three findings stand out in Table 1. First, behavior diverges sharply across the two cost regimes. Under the linear regime, `C3` shows negligible clamped energy sensitivity (`+0.0075 ± 0.0127`) and virtually no response to high-energy clamping (`9.35` vs. `9.29` steps). Under the shifted-cubic regime, `C3` shifts held-out `H5–H6` abstention by `+98.29 ± 1.27` percentage points, survives `35.84 ± 9.89` famine steps (`+34.06 ± 10.02` paired mean gain over `C2` across seeds `[43.93, 18.78, 42.10, 33.95, 31.57]`, `51.2%` full-48 completion vs. `0.0%` across all controls), solves `13.16 ± 2.88` famine tasks, and solves `44.00 ± 2.14` abundance tasks.

Second, matched-architecture controls stay insensitive to energy across all five seeds. Neither `C1` (`-0.46 ± 0.91` pp) nor `C2` (`-0.33 ± 0.87` pp) exceeds `2.1` percentage points on any seed (`G2` passes `5/5`). Although `C2` learns static early exit sufficient to survive all `48` abundance steps (`43.72 ± 1.76` solved, `164.4` loops/ep), it still exhausts energy within `1.78 ± 0.19` steps in famine and drops clamped `e = 0.90` `H5–H6` accuracy to `69.71%` (vs. `91.96%` for `C3`).

Third, Table 2 reports per-seed outcomes in the shifted-cubic regime. `G0`, `G1`, and `G2` pass on `5/5` seeds, whereas `G3` passes on `4/5` seeds: Seed `1412` drops from `20.85` to `0.00` steps (`-100%`) under `e_norm = 0.90` clamping, but its baseline full-48 completion (`9.0%`) cannot decrease by the prespecified `25` percentage points.

| Seed | `C3` Famine Surv. (`full%`) | `C3` Famine Clamp (`e=0.90`) | `C3` Abund. Solved | `C3` Abund. Clamp (`e=0.15`) | `C3` $\Delta\text{Abs}_{H56}$ (`e=0.90` Acc) | `C1 / C2` $\Delta\text{Abs}_{H56}$ | Criteria (`G0/G1/G2/G3`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `1411` | 45.74 (`88.0%`) | 1.25 (`0.0%`) | 44.12 | 22.18 | +0.9750 (`90.0%`) | -0.0208 / +0.0000 | `T/T/T/T` |
| `1412` | 20.85 (`9.0%`) | 0.00 (`0.0%`) | 44.23 | 24.46 | +0.9667 (`96.0%`) | +0.0000 / +0.0021 | `T/T/T/F` |
| `1413` | 43.68 (`71.0%`) | 1.50 (`0.0%`) | 46.02 | 16.56 | +1.0000 (`86.7%`) | +0.0000 / +0.0000 | `T/T/T/T` |
| `1414` | 35.67 (`47.0%`) | 1.48 (`0.0%`) | 45.19 | 21.78 | +0.9854 (`89.0%`) | -0.0021 / +0.0000 | `T/T/T/T` |
| `1415` | 33.24 (`41.0%`) | 1.21 (`0.0%`) | 40.43 | 23.65 | +0.9875 (`98.1%`) | +0.0000 / -0.0188 | `T/T/T/T` |
| **Mean ± s.d.** | **35.84 ± 9.89** (`51.2%`) | **1.09 ± 0.62** (`0.0%`) | **44.00 ± 2.14** | **21.73 ± 3.09** | **+0.9829 ± 0.0127** (`92.0%`) | **-0.0046 / -0.0033** | **3/4 passed** |

*Table 2: Per-seed outcomes across all five shifted-cubic seeds (`1411–1415`). Values report means ± sample standard deviations across five seeds. Criterion `G3` fails on Seed `1412` because baseline full-48 completion (`9.0%`) lies below the `25` pp drop threshold.*

---

## 5. Clamped Energy Sweep, Directional Clamps, and Heuristic References

### 5.1 Seven-Point Clamped Energy Sweep

Sweeping clamped scalar $e_{\text{norm}} \in \{0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 0.90\}$ on bit-identical held-out graphs shows that `C3` abstention is non-increasing across the seven levels on all five seeds in all four difficulty tiers (`20/20` seed-tier curves). Five-seed mean abstention is ordered by task difficulty at low energy (`H5–H6 > H4 > H2–H3 >> H0–H1`), with occasional ties between `H4` and `H5–H6` on individual seeds (Table 3). In the separate paired probe at `e_norm = 0.15`, `H0–H1` abstention is `0.00%`.

| `C3` Tier (`N = 5` seeds, `5/5` non-increasing) | `e = 0.10` | `e = 0.20` | `e = 0.30` | `e = 0.40` | `e = 0.60` | `e = 0.80` | `e = 0.90` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H5–H6` (Held-out hops, `-47..-84 dE`) | 98.8 ± 1.5% | 96.4 ± 3.3% | 84.8 ± 15.4% | 48.0 ± 37.2% | 1.5 ± 3.5% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `H4` (Boundary ID, `-22.8 dE`) | 98.4 ± 2.6% | 94.4 ± 5.6% | 66.8 ± 23.4% | 23.3 ± 24.9% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `H2–H3` (Intermediate ID, `-0.4..-8.0 dE`) | 59.1 ± 23.3% | 32.3 ± 19.3% | 17.1 ± 15.4% | 2.9 ± 4.5% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |
| `H0–H1` (Shallow ID, `+2.5..+2.9 dE`) | 0.1 ± 0.2% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.0 ± 0.0% |

*Table 3: Values report means ± sample standard deviations of `C3` abstention rates across five seeds at seven clamped energy inputs on bit-identical held-out graphs (`0.1%` on `H0–H1` at `e = 0.10`, `0.0%` at `e >= 0.20`). Controls `C1` and `C2` remain near `0%` across all seven levels.*

At `e = 0.30`, `C3` abstains on `84.8%` of held-out `H5–H6` graphs, `66.8%` of `H4`, `17.1%` of `H2–H3`, and `0.0%` of `H0–H1`. Because the controller never saw `H5–H6` during training, this ordering is consistent with reading low early-loop backbone confidence (`H_norm`, `p_max`) or latent state geometry `h_q(r)`. Isolating `[H_norm, p_max]` from `h_q(r)` requires direct feature ablations.

### 5.2 Opposing Out-of-Regime Clamps

Clamping scalar `e_norm` to the opposing regime on frozen `C3` weights confirms directional sensitivity across all five seeds. Clamping `e_norm = 0.90` during famine cuts mean survival from `35.84 ± 9.89` to `1.09 ± 0.62` steps (`-97.0%`, `0.0%` full-48 completion on `5/5` seeds) and lowers solved count from `13.16 ± 2.88` to `1.09 ± 0.62`. Conversely, clamping `e_norm = 0.15` during abundance maintains `48.0/48.0` survival while cutting abundance solved count from `44.00 ± 2.14` to `21.73 ± 3.09` (`-50.6%`, ranging from `-44.7%` on Seed `1412` to `-64.0%` on Seed `1413`).

### 5.3 Comparison Against Oracle-Informed Heuristic References

To place learned neural performance in context, we simulated `20,000` 48-step famine episodes (`H0–H6` uniform) using non-neural heuristics that receive privileged oracle knowledge of each instance's required loop depth and assume error-free solving upon reaching it (Table 4). We evaluated three convergence models: Model A ($r_{\text{req}} = h + 1$, no stem shortcut), Model B ($r_{\text{req}} = \max(1, h)$, one hop per stem or core block), and Model C (a Seed-1411-calibrated reference matching empirical convergence rates on Seed `1411`, where `H0–H1` resolve in `1–2` loops and `H2` resolves at `r = 2` on `80%` of trials; because Model C is derived from Seed `1411`, it is not an independent baseline). Within each model, we tested static depth caps (`r <= 1`, `r <= 2`, `r <= 3`) and a grid-searched single energy threshold $\theta_{r3} \in \{0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 60, 999\}$ gating `r = 3` attempts. Across all tested heuristic configurations, mean famine survival spans `7.43` (`r <= 3` cap in Model A) to `47.97` steps (`r <= 1` solve-and-abstain in Model B). Table 4 lists the viable `r <= 2` and max-solved $\theta_{r3}$ references alongside the analytical pure-abstention baseline (`22.0` steps, `0.0` solved). These are oracle-informed references rather than proven dynamic-programming optima.

| Policy (`20,000`-ep Famine Simulation vs. 5-Seed Neural `C3`) | Famine Steps Survived | Famine Full-48 Rate | Famine Tasks Solved | Hand-Coded Rules |
|---|---:|---:|---:|---:|
| Pure `r = 1` Abstention (analytical baseline) | 22.0 (death step 23) | 0.0% | 0.0 | 0 |
| Model A (`r = h+1`): Static `r <= 2` / `theta_r3 = 14.0` (`r <= 3`: `7.43`) | 44.91 / 44.19 | 86.2% / 80.5% | 12.90 / 13.53 | 1 / 2 |
| Model B (`r = max(1,h)`): Static `r <= 2` / `theta_r3 = 10.0` (`r <= 3`: `19.03`) | 47.89 / 47.25 | 99.6% / 96.0% | 20.54 / 23.97 | 1 / 2 |
| Model C (Seed-1411-calibrated ref.): Static `r <= 2` / `theta_r3 = 12.0` (`r <= 3`: `16.99`) | 47.74 / 47.44 | 99.1% / 97.2% | 19.11 / 22.56 | 1 / 2 |
| **Neural `C3` (5-seed mean ± s.d.)** | **35.84 ± 9.89** | **51.2 ± 30.2%** | **13.16 ± 2.88** | **0 (learned)** |

*Table 4: Comparison of the `3,572`-parameter neural controller (containing no hard-coded policy threshold, though trained under a hand-specified shifted-cubic metabolic objective; `5`-seed mean ± sample s.d.) against `20,000`-episode oracle-informed heuristic references across Models A, B, and C. Viable `r <= 2` and `theta_r3` rules span `44.19–47.89` steps, `r <= 1` solve-at-`r=1` rules span `45.97–47.97` steps (`6.59–13.73` solved), and `r <= 3` caps fall to `7.43–19.03` steps. All heuristics assume error-free solving upon reaching $r_{\text{req}}$ and require an external regime switch for abundance.*

Across five seeds, neural `C3` trails the viable oracle-informed heuristics on mean famine survival (`35.84 ± 9.89` vs. `44.19–47.89` steps) with wide cross-seed spread (`20.85` on Seed `1412` to `45.74` on Seed `1411`). At the same time, its `3,572` learned weights solve `13.16 ± 2.88` famine tasks and `44.00 ± 2.14` abundance tasks across both regimes without hand-coded thresholds or external regime indicators.

---

## 6. Discussion and Limitations

Training a compact `3,572`-parameter controller under a viability-constrained objective produces strong, difficulty-ordered energy triage (`+98.29 ± 1.27` pp clamped abstention shift on held-out `H5–H6` graphs) on a frozen looped reasoner without hand-coded thresholds or static compute penalties. Matched-architecture controls trained on the same initialization and fluctuating energy inputs stay near zero (`-0.46` and `-0.33` pp), and opposing clamps reduce famine survival by `97.0%` and abundance solved count by `50.6%` without retraining.

Two design confounds bound causal attribution. First, `C3` jointly introduces episode termination ($E_{t+1} \le 0$), a `-4.0` terminal penalty, terminal reward masking, and shortened rollouts, so ablating those components separately is required to isolate which term drives triage emergence. Second, the linear and shifted-cubic regimes also differ in energy supply, reward magnitudes, and training budgets, so the observed contrast cannot isolate the effect of cost curvature. Mapping the phase boundary requires intermediate slopes and matched-scale cost laws, and hardware-calibrated energy telemetry remains untested.

Three empirical gaps remain for follow-up work. Opposing out-of-regime clamps establish directional sensitivity against natural-energy rollouts, whereas a complete `2×2` environment-by-clamp factorial would also clamp `e_norm = 0.15` in famine and `e_norm = 0.90` in abundance. Because `C(8) = 137.65 > 85.0` causes `C0` and `C1` to terminate early in abundance, adding a fixed-depth `r = 7` empirical comparator would isolate depth-8 saturation directly. Finally, cross-seed famine survival varies substantially (`20.85–45.74` steps), leaving criterion `G3` unmet on `1/5` seeds (Seed `1412`) and placing the five-seed mean below oracle-informed heuristics (`44.19–47.89` steps); separating `[H_norm, p_max]` from `h_q(r)`, testing lower-variance RL updates, and scaling to non-synthetic language tasks are natural next steps.

The `+98.29` pp versus `-0.46` and `-0.33` pp control gap, seven-point difficulty-ordered sweeps, and opposing directional clamps show that a viability-constrained objective can turn a scalar energy signal into adaptive compute triage without hand-coded thresholds.

---

## References

- Altman, E. (1999). *Constrained Markov Decision Processes*. Chapman & Hall/CRC, Boca Raton, FL.
- Ashby, W. R. (1952). *Design for a Brain*. Chapman & Hall, London.
- Banino, A., Balaguer, J., & Blundell, C. (2021). *PonderNet: Learning to Ponder*. ICML Workshop on Automated Machine Learning (arXiv:2107.05407).
- Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017 (arXiv:1705.08500).
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171.
- Graves, A. (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983.
- Sterling, P. (2012). *Allostasis: A Model of Predictive Regulation*. Physiology & Behavior, 106(1), 5–15.
- Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning, 8(3–4), 229–256.
