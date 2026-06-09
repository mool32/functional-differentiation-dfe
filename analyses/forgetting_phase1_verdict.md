# Forgetting Phase 1 — VERDICT: INCONCLUSIVE-BY-DV (+ exploratory null)

**Pre-reg:** `forgetting_prereg_v1.md`, SHA-256 `d282f228f784dcf234610dca6bd30997030b7ae16d68b4497cfeee934331a723`.
**Date:** 2026-06-09. **Data:** `paper/data/forgetting_Ah_by_head_seed.csv` (384 heads × 3 seeds).
**Analysis:** `paper/analyses/forgetting_phase1_analysis.py`. No post-hoc rescue (Rule 5, failed-hypothesis discipline).

## Fine-tune succeeded (Phase 1 floor gate PASS)
Russian-Wikipedia FT of Pythia-410m@step143000 induced real task-A forgetting:
task-A loss 2.8918 → {3.0443, 3.0812, 3.0568} across 3 seeds (total_forget {+0.153, +0.189, +0.165};
ppl rise +16–21%). Forgetting is real and well above the noise floor.

## DV-VALIDITY GATE: FAILED (the pre-registered locked outcome)
`Σ_h A_h / total_forgetting` per seed = **0.052 / 0.033 / 0.027**, **median 0.033 ≪ 0.30 gate.**
Summing single-head output-dense restorations recovers only ~4% of the forgetting
(Σ A_h median 0.00626 vs total ~0.17 nats). → per pre-reg §1, **H1 = INCONCLUSIVE-BY-DV**:
single-head restoration-attribution does not capture this forgetting, so the per-head
trajectory hypothesis cannot be tested with this instrument.

## Exploratory (NOT a verdict — on a 4% signal, reported for completeness)
Even the available 4% signal carries **no** class/trajectory structure:
- Continuous init-effect (critical heads): partial F **p=0.968**, partial η²=**0.0000**, β_log_init≈0.
- Matched emergent-vs-growing (van Elteren, 29 strata): **Z=−0.23, p=0.818**.
- A_h by class (median): born 1.0e-5 / emergent 2.2e-5 / growing 1.6e-5 / never 1.2e-5 — flat.
- Concentration: top-30 |A_h| heads = 14% of Σ A_h, signs cancel (top-10 ≈ −1%) → no localized
  forgetting-carrying head set even within attention-output.
There is no hidden effect being masked by the DV limitation.

## Interpretation (two readings the locked DV cannot separate)
1. **Distributed:** forgetting is spread across the full network (QKV/MLP/embeddings), consistent
   with the verified 78% synthetic-lethal epistasis regime — no single head's weights carry it.
2. **Wrong-locus:** reverting only a head's *output-projection* undoes a tiny fraction of the FT
   weight change; forgetting may live in weights this DV doesn't touch (attention QKV, MLP).
The DV-validity gate did its job: it caught that per-head restoration is the wrong instrument here.

**Methodological lesson:** restoration-attribution works for ablation-IMPORTANCE (zeroing a head =
large, meaningful intervention) but NOT for fine-tuning FORGETTING (reverting a head's small weight
delta = tiny), when forgetting is distributed. Granularity mismatch.

## Status
H1/H3-via-single-head-restoration CLOSED as INCONCLUSIVE-BY-DV + exploratory null. Distinguishing
"distributed" vs "wrong-locus" requires a NEW question + pre-reg (Rule 5): a weight-GROUP
localization diagnostic (joint-revert attn-out / attn-all / MLP / per-layer-cumulative) to find
whether forgetting is localizable at ANY granularity. Not a reformulation of this pre-reg.
