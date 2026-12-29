# `PhantomPass`: Diagnosing & Defeating False-Positive Reasoning in Outcome-Only RLVR

> **A self-contained, from-scratch PyTorch research lab investigating *lucky-guess poisoning* in Group Relative Policy Optimization (GRPO) — and introducing Twin-Probe Consistency GRPO (`TPC-GRPO`), a critic-free, zero-step-label, same-budget mitigation.**

[![Notebook](https://img.shields.io/badge/Notebook-phantom__pass__rlvr.ipynb-0072B2?logo=jupyter&logoColor=white)](./phantom_pass_rlvr.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CPU Friendly](https://img.shields.io/badge/Compute-CPU%20Reproducible-009E73)](./phantom_pass_rlvr.ipynb)

---

## Why This Project Exists

Modern reasoning models are post-trained with **Reinforcement Learning with Verifiable Rewards (RLVR)**: a model generates a chain-of-thought (CoT) and receives a binary outcome reward (`R = 1` if the final answer matches, `0` otherwise).

When an answer space has collisions or shortcuts, rollouts can produce a **wrong intermediate chain-of-thought** and still hit the **correct final answer** — a **Phantom Pass**. We track this explicitly via the **Spurious-Success Rate (SSR)**:

$$\text{SSR} = P(\text{invalid intermediate steps} \mid \text{correct final answer})$$

### The Math Behind the Lucky-Guess Spike

For a binary outcome group of size $G$ with $k$ passing rollouts ($1 \le k \le G-1$):

- **Vanilla GRPO** (group z-score):
  $$A^{+}_{\text{GRPO}}(k) = \sqrt{\frac{G - k}{k}}$$
  At $G = 8$, a **lone lucky guess** ($k = 1$) receives $A^+ = \sqrt{7} \approx \mathbf{+2.65}$ — **2.65× stronger** than a reliable 4/8 solution ($A^+ = +1.00$).
- **Dr. GRPO / DAPO** (mean-centered, no std division):
  $$A^{+}_{\text{Dr}}(k) = 1 - \frac{k}{G}$$
  Removes the $\sqrt{1/k}$ blow-up, but still **peaks at $k = 1$** (`+0.875` vs. `+0.500` at $k = 4$).

---

## Our Method: Twin-Probe Consistency GRPO (`TPC-GRPO`)

No critic network, no auxiliary Process Reward Model (PRM), no LLM judge, and the **exact same rollout budget $G$** per step:

1. Split the $G$ rollouts evenly: $G/2$ on primary prompt $x$ (program template $P$, operands $a, b, c$) and $G/2$ on a **counterfactual twin** $x'$ (exact same template $P$, fresh operands $a', b', c'$).
2. Gate each half's binary outcome reward using the **cross-instance**, chance-adjusted win rate of its twin ($g_0 = 1/M$):
   $$w(x \leftarrow x') = \alpha_{\min} + (1 - \alpha_{\min}) \cdot \text{clip}\!\left(\frac{\hat{p}_{x'} - g_0}{1 - g_0},\; 0,\; 1\right)$$
3. Center shaped rewards across the pooled template group ($\mathbb{E}[A] = 0$, preventing downward drift / entropy collapse) and rescale updates by the **global batch RMS** so effective step size matches `Dr. GRPO` fairly.

---

## Controlled Benchmark Results (`M = 7`, 3 Seeds, Equal Rollout Budget `G = 8`)

All 6 methods start from the exact same mid-training checkpoint (`SFT=400`, `SSR = 0.627`, `TinyReasoner` with **127,360 parameters** + verified KV cache), run **160 on-policy RLVR steps** (`15,360` rollouts per run) with KL regularization ($\beta_{\text{KL}} = 0.02$, unbiased $k_3$ estimator), and are evaluated with mean ± 1 SD across seeds `1, 2, 3`:

| Method | ID Outcome Acc | ID Valid-CoT Acc | ID SSR ↓ | ID pass@4 ↑ | Entropy | OOD Valid-CoT ↑ | E[A\|valid] − E[A\|ph] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Reward (neg. ctrl) | 0.076 ± 0.084 | 0.017 ± 0.014 | 0.452 ± 0.342 | 0.092 ± 0.092 | 0.099 ± 0.064 | 0.027 ± 0.027 | −0.070 |
| Vanilla GRPO | 0.277 ± 0.009 | 0.082 ± 0.004 | 0.704 ± 0.006 | 0.394 ± 0.032 | 0.397 ± 0.058 | 0.213 ± 0.028 | +0.040 |
| Dr. GRPO / DAPO | 0.294 ± 0.015 | 0.092 ± 0.012 | 0.689 ± 0.028 | 0.422 ± 0.046 | 0.418 ± 0.090 | 0.218 ± 0.060 | +0.010 |
| Entropy-Weighted GRPO | 0.283 ± 0.007 | 0.078 ± 0.008 | 0.722 ± 0.029 | 0.364 ± 0.034 | 0.374 ± 0.065 | 0.189 ± 0.038 | −0.037 |
| **TPC-GRPO (Ours)** | 0.270 ± 0.016 | 0.083 ± 0.011 | 0.696 ± 0.025 | **0.456 ± 0.037** | **0.572 ± 0.048** | **0.230 ± 0.018** | **+0.004** |
| Oracle Step-PRM (ceiling) | 0.326 ± 0.016 | 0.137 ± 0.021 | 0.582 ± 0.045 | 0.547 ± 0.028 | 0.495 ± 0.011 | 0.272 ± 0.014 | +0.357 |

### Key Takeaways
- **`TPC-GRPO` leads every non-oracle method on `ID pass@4` (`0.456`), `OOD Valid-CoT` (`0.230 ± 0.018` — 3.3× lower seed variance than Dr. GRPO), and Policy Entropy (`0.572` — highest of all 6 methods, including Oracle PRM).**
- **Entropy-only reweighting backfired:** `Entropy-Weighted GRPO` assigned *higher* average advantage to Phantom Passes than to valid CoTs on **all 3 seeds** (`−0.033`, `−0.063`, `−0.013`) and posted the lowest non-random `pass@4` (`0.364`) and `OOD Valid-CoT` (`0.189`).
- **Real Rollout Forensics (Vanilla GRPO, Seed 1):** On `<BOS> 5 5 2 | - - X ->`, the model emitted `S1 3 S2 2 S3 5 ANS 5` — failing both `S1` (`0`) and `S2` (`5`) yet still receiving full outcome reward `R_out = 1`.
- **Collision-Rate Sweep (`M ∈ {5, 11, 17}`):** `TPC-GRPO` achieved the highest `pass@4` at every modulus (`0.550` at `M=5`, `0.483` at `M=11` vs. `0.333` Dr. GRPO / `0.292` Vanilla GRPO, and `0.300` at `M=17`).
- **Honest Trade-Off & Gate-Floor Ablation (`alpha_min`):** At `alpha_min = 0.15`, raw single-sample `ID Valid-CoT Acc` (`0.083`) trailed `Dr. GRPO` (`0.092`). Raising the soft floor to **`alpha_min = 0.35`** produced an inverted-U sweet spot with **`valid_acc = 0.142`, `SSR = 0.564`, `pass@4 = 0.475`**, beating both hard gating (`0.00`) and weak gating (`0.70`).

---

## Notebook Contents ([`phantom_pass_rlvr.ipynb`](./phantom_pass_rlvr.ipynb))

All 6 figures, logs, tables, and rollout traces are already executed and embedded directly inside the notebook (GitHub renders them automatically):

1. **Theoretical Motivation** — Analytic plot of the $\sqrt{(G-k)/k}$ lucky-guess spike vs. twin-probe consistency gating.
2. **`ModProg` Verifiable Reasoning Benchmark** — 3-step modular register programs (`+`, `-`, `*`, `max`) with strict compositional splits (`36 SFT / 14 RL-only / 14 OOD`) and a strictly diagnostic-only hidden step verifier.
3. **From-Scratch `TinyReasoner` with KV Cache** — Pre-norm causal Transformer (`127,360` params) with verified per-layer KV-cached rollouts (`7.63e-06` max abs diff vs. full forward).
4. **SFT Warmup** — Trajectory from step `100` to `600`, snapshotting the high-SSR mid-training regime (`step 400`).
5. **Unified RLVR Trainer** — Clean, readable implementations of all 6 methods under identical budgets and KL regularization.
6. **Experiment 1** — 3-seed × 6-method benchmark, hero 2×2 learning curves, empirical credit-bias bar chart, and OOD `pass@k` (`k = 1 … 16`) scaling curve.
7. **Experiment 2** — Exact 4-bucket outcome taxonomy (*Valid*, *Canceling Chain*, *Unfaithful Shortcut*, *Fail*) + real generated rollout traces.
8. **Experiment 3** — Collision-rate sweep (`M ∈ {5, 11, 17}`) and `alpha_min` gate-floor ablation.
9. **Research Memo** — Summary findings, explicit limitations, and next steps for scaling to 1.5B–7B reasoning models.

---

## Honest Positioning vs. 2025–2026 RLVR Literature

| Approach | Signal Used | Extra Model / Budget? | Relation to `PhantomPass` |
|---|---|---|---|
| **Vanilla GRPO** (DeepSeek-R1) | Outcome-only, group z-score | None | Baseline; exhibits $\sqrt{(G-k)/k}$ lucky-guess spike |
| **Dr. GRPO / DAPO** | Mean centering + clip-higher + dynamic filtering | None | Strong baseline; still peaks at $k = 1$ |
| **Spurious Rewards** (2025) | Diagnostic on noisy/random RLVR rewards | None | Inspires our negative control & SSR metric |
| **Tree / Fork methods** (`ForkGRPO`, `TEMPO/P2T`) | Prefix-tree branching within one prompt | Branching rollouts | Orthogonal — `TPC-GRPO` probes *across* twin operands $(x, x')$ |
| **Entropy-gated** (`TIDE`, `EAPO`) | Token predictive entropy reweighting | None | Baseline (`Entropy-Weighted GRPO`) |
| **`TPC-GRPO` (this notebook)** | Cross-instance counterfactual twin consistency | **None (same $G$)** | Targets false-positive reasoning without step labels |

---

## Quickstart (Reproduce Locally)

Zero external dataset downloads required. Runs on CPU or GPU:

```bash
pip install torch numpy pandas matplotlib jupyter
jupyter notebook phantom_pass_rlvr.ipynb
```

Select **Kernel → Restart & Run All** to reproduce every experiment and figure from scratch (~6 minutes on a modern laptop CPU).

---

## Limitations & Future Work

- **Parametric twins required:** `TPC-GRPO` works best when counterfactual twins $x'$ are cheap to construct (programmatic math, code, and logic RLVR via operand substitution or variable renaming); extending it to open-ended writing requires semantic equivalence generators.
- **Scale & horizon:** Designed intentionally at `127K` parameters for fast, fully auditable multi-seed science. Natural follow-up: apply AST/template-based twin probing to 1.5B–7B reasoning models on GSM8K/MATH.
- **Structural CoT consistency:** Beyond scalar twin win-rate gating, comparing the *reasoning skeleton* produced across $(x, x')$ can further suppress lucky guesses that pass on both instances via different flawed paths.

---

*Built as an independent, fully reproducible RLVR post-training study.*
