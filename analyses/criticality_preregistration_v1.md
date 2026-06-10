# Pre-registration v1 — Criticality framework for Pythia 410M head trajectories

**Status:** LOCKED 2026-05-08.
**Repo:** `/Users/teo/Desktop/research/DFE research/` (paper main).
**Pre-reg commit hash:** the commit that introduces this file (Rule 6). Frozen copy: `criticality_preregistration_v1.LOCKED.md`. Tag: `criticality_prereg_v1_locked`. Hash baked into `criticality_phase1_verdict.json` at run time.
**Compute platform:** local CPU; ≤30 min to complete Phase 1 over 144 heads × 8 checkpoints. All 8 Pythia 410M revisions confirmed in HF cache (no network needed). Hardware: arm64 Apple Silicon, torch 2.7.1, transformers 5.5.3.

---

## 0. Inheritance from main project

Six binding rules from main DFE pre-reg apply unchanged:

1. Direction predicted in advance.
2. Single primary test per pre-reg. Supplementary tests have their own pre-regs.
3. Numeric thresholds locked.
4. Null is a legitimate outcome.
5. Post-hoc reformulation prohibited (new finding requires new pre-reg).
6. Pre-reg commit hash baked into verdict JSON.

Methodology rules (float32 + TF32, SHA-256 weight verification, bootstrap CIs) inherited from `Epistasis/analyses/tier1_preregistration_v1_pythia_410m.md`.

---

## 1. Background and what is **not** at issue

### 1.1 Three already-observed timing windows

Across the existing Paper 2 + Paper 3 + Epistasis trajectory data on Pythia 410M (8 checkpoints: 512, 1000, 2000, 4000, 8000, 16000, 64000, 143000), three distinct training-time transitions have been documented:

| Window | Step interval | Signature                                               | Source                |
|--------|---------------|---------------------------------------------------------|-----------------------|
| W1     | 512–1000      | DFE β crystallization (Student's *t* shape stabilizes)  | Paper 2 §3.3, §3.4   |
| W2     | 2000–4000     | Same-layer pair-epistasis sign-gradient onset           | Epistasis Phase 3     |
| W3     | 4000–8000     | L8H9 ablation effect ×20 in one checkpoint interval     | Paper 2 §3.5         |

These three windows are at minimum two and possibly three distinct training-time transitions. **A "single critical phase transition" reading is therefore inconsistent with existing data** independent of any new measurement.

### 1.2 What this pre-reg does **not** test

This pre-reg does not test whether Pythia 410M passes through "the" edge of chaos. That hypothesis (call it H1: single critical-line crossing co-temporal with all three timing windows) is already falsified by the timing distinctness in §1.1.

This pre-reg tests a **weaker** version of the criticality framework that survives §1.1.

### 1.3 Cross-sectional motivating observation (post-hoc, not confirmatory)

At step 143,000 only, computed in `tables/phase1a_spectral_invariants.csv`:

| class    | n  | ⟨σ_OV_max⟩ | CV(σ_OV) | ⟨σ_QK_max⟩ | CV(σ_QK) |
|----------|----|------------|----------|------------|----------|
| born     | 6  | 0.683      | 0.13     | 1.61       | 0.12     |
| emergent | 56 | 0.889      | 0.34     | 2.03       | 1.80     |
| growing  | 33 | 0.902      | 0.54     | 4.33       | 2.00     |
| never    | 49 | 0.758      | 0.60     | 13.65      | 1.16     |

Born-critical heads have the lowest within-class CV on both spectra by a factor ≥2.5 over every other class. This cross-sectional observation **motivates** the trajectory-stationarity hypothesis below; it is **not** the primary test (Rule 5 forbids using post-hoc observation as confirmation).

---

## 2. Hypotheses

### H2 (primary, **multi-stage sparse criticality**)

A subset of attention heads in Pythia 410M occupy a **stationary near-critical spectral regime** across training, while other heads do not. Specifically:

> **The within-class trajectory variance of σ_OV_max** (computed across the 8 checkpoints) **is strictly smaller for the born-critical class than for any of the emergent / growing / never-critical classes**, by a factor ≥2.

The framework attaches an interpretation to this fact (born-critical = stuck-at-criticality from initialization, hence functionally specialized but not differentiating during training), but the test itself is purely on stationarity, not on absolute σ values or "edge of chaos" claims.

### H3 (null, **non-criticality**)

Trajectory variance of σ_OV_max is comparable across all four classes (no class has variance ≥2× smaller than another) — i.e. the cross-sectional CV difference observed at step 143,000 is either (a) a final-checkpoint accident, or (b) trajectory-flat across all classes in roughly equal measure. Under H3, σ_OV is uninformative about criticality even in the weakened multi-stage form.

### What is locked vs. what is exploratory

| Element                                          | Locked here? |
|--------------------------------------------------|--------------|
| H2 vs H3 decision rule on born-critical σ_OV CV  | LOCKED       |
| Same test on σ_QK_max as **secondary** decision  | LOCKED       |
| Pre-registered direction (born CV < other CV)    | LOCKED       |
| Per-checkpoint σ_OV_max as the primary statistic | LOCKED       |
| Activation-space Jacobian computation            | EXPLORATORY (Phase 3, gated on Phase 1 PASS) |
| Hill estimator on per-class DFE                  | EXPLORATORY (Phase 2, parallel to Phase 1)   |
| Timing co-localization with W1/W2/W3 windows     | EXPLORATORY (Phase 4, gated on Phase 3)      |

Phases 2–4 will be pre-registered separately if Phase 1 passes. Their inclusion in §6 is for context, not commitment.

---

## 3. Model, checkpoints, statistic

**Model.** `EleutherAI/pythia-410m-deduped`, 24 layers × 16 heads, hidden=1024, head_dim=64.

**Tracked heads.** 144 total: heads {0, 3, 6, 9, 12, 15} at each layer. Same set as Paper 2 + Paper 3.

**Checkpoints.** 8 total: 512, 1000, 2000, 4000, 8000, 16000, 64000, 143000. HF revision SHAs to be pinned at lock time, recorded in `criticality_phase1_verdict.json`.

**Class assignment.** Reproduced from `data/all_ablations.csv` via the **published phase1a logic** in `paper/analyses/phase1a_spectral.py:build_outcome_table`. We do not redefine; we re-import:

```
if fin < 5e-4:                        c = 'never'
elif init > 5e-4 and fin > 5e-4:      c = 'born'
elif init < 1e-4 and fin > 5e-4:      c = 'emergent'
else:                                  c = 'growing'
```

(`init` = |Δ|@step512; `fin` = |Δ|@step143000.) Counts confirmed by re-running this code: **born=6, emergent=56, growing=33, never=49** (144 total). Heads that crossed threshold transiently but ended below it are absorbed into `never` by this logic; the 4 classes are exhaustive.

This commits to phase1a's published definition (Paper 3 §3.1) — using a different threshold scheme post-hoc is a Rule-5 violation.

**Spectral statistic.** σ_OV_max(layer, head, step) = top singular value of W_O[:, h*64:(h+1)*64] @ W_V[h*64:(h+1)*64, :]. Computation already implemented in `paper/analyses/phase1a_spectral.py` for step 143,000; Phase 1 extends it across all 8 checkpoints.

**Per-head trajectory variance.** For each (layer, head), define
$$
\mathrm{TV}(\sigma_{\mathrm{OV}}; l, h) = \mathrm{std}_{t \in T}\big( \log \sigma_{\mathrm{OV},\max}(l, h, t) \big),
$$
the standard deviation across the 8 log-σ values. Logarithm chosen because σ values vary across orders of magnitude across heads (born ≈ 0.7, never can be ≈ 0.3 to ≈ 2.8); log-variance is the scale-invariant trajectory measure.

---

## 4. Primary test

For each class C ∈ {born, emergent, growing, never}, compute the median TV across the heads in that class:
$$
\widetilde{\mathrm{TV}}_C = \mathrm{median}_{(l,h) \in C}\, \mathrm{TV}(\sigma_{\mathrm{OV}}; l, h).
$$

**Decision statistic.**
$$
R = \min_{C \in \{\text{emergent, growing, never}\}}\, \widetilde{\mathrm{TV}}_C \;\big/\; \widetilde{\mathrm{TV}}_{\text{born}}.
$$

**Decision rule (single primary, single decision).**

- **PASS (H2 supported):** R > 2.0 AND median bootstrap 95% CI of R has lower bound > 1.0. Bootstrap is over heads within each class (resample with replacement, 10,000 iterations, fixed seed 20260508), preserving class sizes (n_born=6, n_emergent=56, n_growing=33, n_never=49).
- **FAIL (H3 supported):** R ≤ 2.0 OR R bootstrap CI lower bound ≤ 1.0.
- **No "ambiguous" verdict.** A binary decision is mandatory.

The R > 2.0 threshold is set to require born-class trajectory variance to be at least half that of *every* other class — a conservative reading of the cross-sectional CV observation in §1.3 (where the minimum cross-class CV ratio was 2.6 at final checkpoint).

**Direction is pre-registered:** R > 1 means born is *more* stationary, the predicted direction. R < 1 (born *less* stationary than other classes) is a sign-reversal failure — equivalent to FAIL_REVERSED in the Robustness pre-reg, but for symmetry of decision-tree we count it as ordinary FAIL.

### Secondary test (locked, but does not affect primary decision)

Same test on σ_QK_max with R_QK threshold > 2.0 and bootstrap CI lower bound > 1.0. Reported alongside primary; if R passes and R_QK fails (or vice versa), Discussion notes asymmetry between OV and QK circuits — but Phase 1 verdict is determined by the primary OV test alone.

---

## 5. Falsification criteria and post-hoc protections

### 5.1 What FAIL means

A FAIL on Phase 1 (R ≤ 2.0 or CI excludes 1) closes the criticality framework as a unifying interpretation for the existing Paper 2 + Paper 3 + Epistasis data. Specifically:

- The cross-sectional CV observation in §1.3 will be interpreted as a final-checkpoint statistical accident, not a stationarity signature.
- Phases 2–4 (Hill estimator, activation Jacobian, timing co-localization) will not be undertaken as part of this program.
- The "edge of chaos" framing will not appear in any paper Discussion section.

A FAIL is a legitimate scientific outcome and will be reported as such.

### 5.2 Forbidden post-hoc moves

- **Threshold relaxation.** R > 2.0 is locked. If results give R = 1.8, the verdict is FAIL even if directionally consistent.
- **Class-redefinition.** The 4 classes are locked at the §3 definitions. Adding a 5th class post-hoc to absorb residual structure is a Rule-5 violation.
- **Per-checkpoint subselection.** All 8 checkpoints participate in TV computation. Excluding any checkpoint post-hoc to improve the result is a Rule-5 violation.
- **Statistic substitution.** σ_OV_max is the locked statistic. Replacing it with σ_OV_geometric_mean, OV_PR, or any other spectral measure post-hoc is a Rule-5 violation.

### 5.3 Permitted post-hoc moves

- Computing R for individual layer ranges (early / mid / late) is permitted as **descriptive supplement** to the verdict, not as a re-decision.
- Reporting per-class CV at each individual checkpoint (8 separate snapshots) is permitted as descriptive supplement.
- Discussing the 14 `transient` class heads is permitted as descriptive supplement.

---

## 6. Phases 2–4 (sketched, not pre-registered here)

Phase 1 is a single pre-registration. Subsequent phases each get their own pre-reg if Phase 1 passes.

**Phase 2 (Hill-estimator on partitioned DFE).** Tests the *sparse-criticality* mechanism: are heavy DFE tails in Pythia 410M generated specifically by the born + emergent classes (consistent with sparse criticality), or distributed across all classes (consistent with whole-population shape effect)? Concretely: Hill estimator α on |Δ| values restricted to each class at step 143,000; compare to whole-population α and Student's *t* df from existing fits. Cheap; uses existing data.

**Phase 3 (activation-space Jacobian).** If Phase 1 passes, replace weight-space σ_OV with the full activation-space Jacobian per head: ∂h_{l+1}/∂h_l averaged over a fixed eval batch, top singular value extracted. This is the proper dynamical edge-of-chaos measurement; weight-space σ is its weight-only proxy. Decision: does activation-space-λ stationarity reproduce the Phase 1 σ_OV stationarity result? If yes, framework strengthened. If no, weight-space stationarity is a structural property of the OV circuit but not a dynamical-criticality signature, and "edge of chaos" language is dropped.

**Phase 4 (timing co-localization).** If Phase 3 passes, test whether activation-space-λ for each emergent head crosses zero (or enters the near-critical band) within the W1/W2/W3 windows of §1.1. This is the strongest-form prediction of multi-stage criticality. Phase 4 is the most expensive (per-input Jacobian × per-checkpoint × per-head) and only worthwhile if Phases 1–3 have already supported the framework.

A negative result at any of Phases 2–4 has its own falsification rule, defined in the corresponding pre-reg if and when written.

---

## 7. Estimated compute and timeline

- Phase 1 implementation: extend `phase1a_spectral.py` from 1 checkpoint to 8; recompute. ≤30 min on CPU. No GPU required.
- Phase 1 verdict: a single bootstrap test, JSON output. ≤5 min.
- Decision: Phase 1 passes/fails within a single working session.

This is small enough that it can run in parallel with §4 of the main paper without disrupting that workflow.

---

## 8. Outputs

- `paper/data/criticality_phase1_spectral_8ckpt.parquet` — per (layer, head, checkpoint) σ_OV, σ_QK and derived quantities.
- `paper/analyses/criticality_phase1_verdict.json` — class-level TV, R statistic, bootstrap CI, PASS/FAIL flag, pre-reg commit SHA, HF revision SHAs.
- `paper/figures/criticality_phase1_class_trajectories.pdf` — per-class log-σ trajectories with median + IQR ribbon.

JSON schema (locked):
```json
{
  "preregistration_commit": "<sha>",
  "model": "EleutherAI/pythia-410m-deduped",
  "checkpoint_revisions": { "step512": "<sha>", ..., "step143000": "<sha>" },
  "n_checkpoints": 8,
  "class_counts": { "born": 6, "emergent": 56, "growing": 33, "never": 49 },
  "primary_OV": {
    "tv_median_by_class": { ... },
    "R": <float>,
    "R_ci95": [<float>, <float>],
    "verdict": "PASS|FAIL"
  },
  "secondary_QK": { ... },
  "compute_seconds": <float>
}
```

---

## 9. Authorship and lock procedure

Written: 2026-05-08. To be locked once user signs off (typically same session). Lock procedure:

1. User confirms "lock".
2. Rename file to `criticality_preregistration_v1.LOCKED.md` (parallel to Epistasis convention).
3. Commit with message `lock criticality pre-reg v1`.
4. Tag commit `criticality_prereg_v1_locked`.
5. From this point any substantive change is a Rule-1 violation; only the SHA recording line at the top is permitted as a post-lock edit.
