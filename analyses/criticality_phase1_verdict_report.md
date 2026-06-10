# Criticality framework Phase 1 — verdict report

**Pre-registration:** `paper/analyses/criticality_preregistration_v1.LOCKED.md`
**Pre-reg seal (SHA-256 of LOCKED file):** `eb1702d01cf43ea5718dda5c6f61bace36201db2d3112493c61c9a9742768d69`
**Data collected:** 2026-05-08, local arm64 (M-series), torch 2.7.1, transformers 5.5.3, float32 CPU
**Compute:** 29 min wall-clock (1742 s), 8 Pythia 410M revisions cached locally, no network
**No deviations from pre-registration.**

---

## Verdict: FAIL on primary, FAIL on secondary

| Test          | Statistic    | Locked threshold | Observed                     | CI 95%             | Verdict |
|---------------|--------------|------------------|------------------------------|--------------------|---------|
| Primary OV    | R(σ_OV_max)  | R > 2.0 AND CI lower > 1.0 | R = **1.235**     | [1.029, 1.419]     | **FAIL** |
| Secondary QK  | R(σ_QK_max)  | R > 2.0 AND CI lower > 1.0 | R = **1.154**     | [0.877, 1.301]     | **FAIL** |

R defined as min over {emergent, growing, never} of (TV_class / TV_born), where TV is the standard deviation of log σ_max across the 8 checkpoints. R > 1 means born is *more* stationary than the most-stationary other class.

Direction is **correct** on both metrics (R > 1) but quantitatively well below threshold. This is FAIL, not FAIL_REVERSED.

---

## Per-class trajectory variance (median of log-σ std across 8 checkpoints)

| class    | n  | TV(σ_OV_max) | TV(σ_QK_max) |
|----------|----|--------------|--------------|
| born     |  6 | 0.808        | 0.336        |
| emergent | 56 | 1.094        | 0.388        |
| growing  | 33 | 0.998        | 0.429        |
| never    | 49 | 1.033        | 0.818        |

Born has the smallest TV on both metrics, but the gap to emergent is small (factor 1.35× on OV, 1.15× on QK). Pre-reg required factor ≥ 2 over *every* other class.

In raw σ space, born log-σ std = 0.81 corresponds to a factor exp(0.81) ≈ 2.2 multiplicative variation across training — born heads do evolve, just slightly less than the others.

---

## What this falsifies

1. **The cross-sectional CV pattern at step 143,000 is not a stationarity signature.** At the final checkpoint alone, born CV(σ_OV) = 0.13 vs others 0.34–0.60 — a factor ≥2.6 ratio that motivated the pre-reg in §1.3. The trajectory test shows this concentration is a *final-checkpoint statistical effect*, not a persistent property.
2. **The criticality unification framework is closed for Pythia 410M in this formulation.** Per pre-reg §5.1: Phases 2-4 (Hill estimator, activation-space Jacobian, timing co-localization) are not undertaken. Edge-of-chaos framing does not appear in any Paper 2/3 Discussion.
3. **The 3 already-known timing windows (W1: step 512–1000 DFE β crystallization; W2: step 2000–4000 sign-gradient; W3: step 4000–8000 L8H9 phase transition) remain as separate phenomena.** They are not unified by a multi-stage criticality reading.

H1 (single critical transition unifying all three windows) was already declared falsified pre-data by the timing-distinctness in pre-reg §1.1.
H2 (multi-stage sparse criticality, born heads stationary on σ) is the version tested here and failed.
H3 (no criticality signature on σ) is the supported reading.

---

## Descriptive supplement (NOT re-decision — Rule 5)

One observation worth documenting that the primary-min-rule masks:

**On σ_QK_max, born vs never alone gives ratio 0.818 / 0.336 = 2.43× — above threshold.** The reason this didn't translate into R_QK > 2 is that emergent (TV = 0.388) and growing (TV = 0.429) sit close to born on QK, and R_QK takes the min over all three other classes.

This is a "born ≈ emergent < growing ≪ never" pattern on σ_QK, distinct from "born stationary, all others variable". A reasonable post-hoc reading: specialized circuits (born + emergent) develop tighter QK structure across training, while never-critical heads' QK matrices wander more freely. This belongs to Paper 3 territory (functional differentiation), not criticality.

If pursued, this would be a **new pre-registration** with a different decision rule (e.g. R_QK_specialized_vs_unspecialized > X), not a reformulation of the present test.

---

## Pre-registration discipline check

| Rule | Specification | Honored? |
|------|---------------|----------|
| 1 | Direction predicted in advance (R > 1, larger TV in non-born classes) | YES — direction observed, just below magnitude threshold |
| 2 | Single primary test, single decision | YES — primary OV decided FAIL; QK descriptive |
| 3 | Numeric thresholds locked pre-data | YES — R > 2.0, CI lower > 1.0 (set 2026-05-08 before any compute) |
| 4 | Null is legitimate | YES — H3 supported, reported as such |
| 5 | No post-hoc reformulation | YES — born-vs-never ratio NOT used to flip verdict |
| 6 | Pre-reg seal baked into verdict JSON | YES — SHA-256 `eb1702d0…` in `criticality_phase1_verdict.json` |

Same epistemic shape as Norman aggregate FAIL_REVERSED, DFE pilot TinyLlama FAIL_WRONG_DIRECTION, Paper 4.2 Phase 1 HCC FAIL — pre-reg caught a unifying narrative that was descriptively suggestive but not supported by the locked test.

---

## Outputs and how to read them

| File                                                                                          | Purpose |
|-----------------------------------------------------------------------------------------------|---------|
| `paper/analyses/criticality_preregistration_v1.LOCKED.md`                                     | Frozen pre-reg, SHA-256 above |
| `paper/analyses/criticality_phase1_trajectory_spectral.py`                                    | Computation script |
| `paper/analyses/criticality_phase1_run.log`                                                   | Full execution log (per-checkpoint timing, per-class TV, R, CI) |
| `paper/analyses/criticality_phase1_verdict.json`                                              | Machine-readable verdict (per-class TV, R, CI, FAIL flag) |
| `paper/data/criticality_phase1_spectral_8ckpt.parquet`                                        | 1152 rows = 144 heads × 8 checkpoints, σ_OV/σ_QK + PR/entropy |
| `paper/figures/criticality_phase1_class_trajectories.pdf`                                     | Per-class log-σ_OV trajectory (median + IQR) |
| `paper/figures/criticality_phase1_class_trajectories_QK.pdf`                                  | Per-class log-σ_QK trajectory |
| `paper/analyses/criticality_phase1_verdict_report.md` (this file)                             | Narrative summary |

Phase 1 is closed. No follow-up phases per the pre-reg's own falsification protocol.
