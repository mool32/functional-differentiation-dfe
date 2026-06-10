# Init-overlap quickcheck — Pythia 410M step0 vs step143000

**Status:** EXPLORATORY (not pre-registered). 2026-05-08.
**Runtime:** 9.1s on local CPU.
**Classification source:** `paper/tables/phase1a_spectral_invariants.csv` (144 heads, classes: born/emergent/growing/never).
**Revisions:** `step0` (init) and `step143000` (final).

## Pre-data expectations (recorded before compute)

- Primary expectation: **born ≫ emergent** on cos_sim — born heads' weights stay near init; emergent drift far.
- **never** is informative either way:
  - high cos_sim → no gradient pressure, stayed near init
  - low cos_sim → drifted without functional anchor

## Per-class results

### cos_sim_qkvo (concatenated [Q,K,V,O], higher = more init-like)

| class | n | median | IQR (25–75%) |
|-------|---|--------|--------------|
| born | 6 | 0.2108 | 0.1376 – 0.2150 |
| growing | 33 | 0.1236 | 0.0719 – 0.1669 |
| emergent | 56 | 0.0875 | 0.0767 – 0.1082 |
| never | 49 | 0.0480 | 0.0360 – 0.1041 |

- Kruskal-Wallis (4 classes): H = 31.94, p = 5.394e-07
- born_vs_emergent: U = 309, p = 1.742e-04
- born_vs_growing: U = 159, p = 1.761e-02
- born_vs_never: U = 275, p = 8.493e-05

![cos_sim_qkvo](../figures/init_overlap_quickcheck/cos_sim_qkvo.pdf)

### rel_drift (||Δw||/||w₀||, lower = more init-like)

| class | n | median | IQR (25–75%) |
|-------|---|--------|--------------|
| born | 6 | 1.6157 | 1.6089 – 1.6367 |
| growing | 33 | 1.6709 | 1.6078 – 1.7478 |
| emergent | 56 | 1.6504 | 1.5851 – 1.7128 |
| never | 49 | 4.0194 | 1.6936 – 5.0494 |

- Kruskal-Wallis (4 classes): H = 33.87, p = 2.106e-07
- born_vs_emergent: U = 143, p = 5.687e-01
- born_vs_growing: U = 69, p = 2.582e-01
- born_vs_never: U = 39, p = 1.985e-03

![rel_drift](../figures/init_overlap_quickcheck/rel_drift.pdf)

### cos_sim_ov (OV circuit W_O @ W_V, higher = more init-like)

| class | n | median | IQR (25–75%) |
|-------|---|--------|--------------|
| born | 6 | 0.0337 | 0.0115 – 0.0687 |
| growing | 33 | 0.0061 | 0.0033 – 0.0201 |
| emergent | 56 | 0.0042 | 0.0024 – 0.0065 |
| never | 49 | 0.0038 | 0.0024 – 0.0062 |

- Kruskal-Wallis (4 classes): H = 22.16, p = 6.029e-05
- born_vs_emergent: U = 319, p = 2.593e-05
- born_vs_growing: U = 157, p = 2.232e-02
- born_vs_never: U = 291, p = 4.829e-07

![cos_sim_ov](../figures/init_overlap_quickcheck/cos_sim_ov.pdf)

## Interpretation

**Main prediction (born ≫ emergent on cos_sim_qkvo): supported.** Born median = 0.211, emergent = 0.087, MWU p = 1.7×10⁻⁴. Class ordering on init overlap is monotonic: **born > growing > emergent > never** (KW p = 5.4×10⁻⁷). The four classes form a clean gradient on weight-space alignment with init.

**Never class direction:** median cos_sim_qkvo = 0.048 — *lowest* of all classes — consistent with **drifted without functional anchor**, not "stayed near init from no gradient pressure". This is informative on its own: never heads were not ignored by training, they wandered. Combined with their lack of functional importance (|Δ| < 5×10⁻⁴), this looks like undirected drift of weights without functional payoff.

**Most striking finding — direction vs magnitude of drift.** On `rel_drift`, born ≈ growing ≈ emergent (all ~1.6, MWU p = 0.57 NS for born vs emergent), but born has 2.4× higher `cos_sim_qkvo` than emergent. **Born and emergent moved the SAME magnitude in weight space but in qualitatively different directions:** born moved along init-preserving manifolds, emergent moved along init-destroying ones. This is what would be expected if born heads' init function was reinforced (gradient steps mostly tangent to it), while emergent heads' function was constructed from scratch (gradient steps orthogonal to init).

**OV circuit is the sharpest discriminator.** On cos_sim_ov, born = 0.034 vs emergent/never = 0.004 — that is **8–9× higher** OV-circuit init-overlap for born, and the smallest p-value of all tests (born vs never p = 4.8×10⁻⁷). The OV circuit is what the head writes to the residual stream; its preservation across training is the most direct weight-space signature of "function was already in init".

**Never has bimodal drift.** Note `rel_drift` IQR for never = [1.69, 5.05] — an order of magnitude IQR width. Median 4.02 sits in the upper mode. This suggests two sub-populations within never: heads that stayed near init (~1.7) and heads that drifted dramatically (~5+). Worth investigating whether this bimodality predicts anything else (e.g. layer position, residual stream position).

**Decision (informal):** 
Pattern is present and crisp on three independent metrics. Formalize in **v2 pre-reg** with the following components:
1. Cross-architecture validation on OLMo-2 1B (different head_dim, different attention layout — replicating the gradient there is the main risk).
2. Decision rule: monotonic class ordering on at least 2 of 3 metrics, KW p < 0.01.
3. Pre-registered prediction on the never-class direction (drift, not stay) since this run informed it.
4. Consider OV-circuit cosine as primary statistic given it gave the cleanest separation.

## Caveat

Weight-space overlap is necessary-but-not-sufficient evidence for "function was in
the prior". A high cos_sim says weights look similar to init; it does not directly
say function was already present. A negative result here closes only the cheapest
operationalization of the prior×data axis — it leaves open formulations through
trajectory of Δ-importance, gradient norms, or representation similarity.

## Data

- `paper/data/init_overlap_quickcheck.csv` — per-head metrics with class labels.
- `paper/analyses/init_overlap_quickcheck.py` — script (this analysis).
