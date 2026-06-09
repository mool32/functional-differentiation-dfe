# Pre-registration DRAFT v1 — does developmental trajectory predict fine-tuning fragility?

**STATUS: v1 — LOCKED 2026-06-09** (Teo accepted the reframe + synthesized design).
Synthesized from a 3-design judge panel + adversarial critique. SHA-256 recorded in
`forgetting_prereg_v1.sha256`. Post-lock changes only via a hash-chained v1.1 amendment
(Rule 5: no silent post-hoc reformulation).

Model: Pythia-410m-deduped (384 heads). Built on `functional-differentiation-dfe`
+ `epistasis-transformer-heads`. Full-384 taxonomy: `paper/data/head_classes_384.csv`.

---

## 0. The reframe the panel forced (read first)

The naive plan ("born = cortex; does class predict forgetting?") has a confound the
panel proved is *deeper* than depth alone:

**The classes are DEFINED by task-A importance.** From the locked rule:
`never = |Δ|_final<5e-4`; the three "critical" classes (final≥5e-4) differ only in
**INIT** importance — `emergent` (init<1e-4) < `growing` (init∈[1e-4,5e-4]) < `born`
(init>5e-4). So:

- Controlling for task-A **final** importance ⇒ `never` becomes the importance-floor
  itself (AUC(never|importance)=1.0) → **not identifiable**, and not interesting
  (never = "just unimportant", no trajectory claim).
- `born` is ~78% early-layer (14/18 in L0–5) → **confounded with depth**; born-specific
  inference is restricted to the early band only.
- The **clean, identifiable signal** is therefore: *among critical heads, does a head's
  INIT (early-training) importance predict its fine-tuning fragility, beyond its FINAL
  (current) importance and its layer depth?* This is exactly the **developmental-origin
  thesis in its sharpest form**: does the trajectory shape (init→final) carry information
  the endpoint (final) does not?

This is a sharpening, not a retreat: it isolates "developmental origin matters beyond
current state" as a falsifiable question, and makes the null ("trajectory is
epiphenomenal — forgetting is a current-importance + depth story") equally clean.

---

## 1. Forgetting DV (primary)

**Restoration-attribution.** Fine-tune θ_pre → θ_ft on task B (task-A loss rises =
forgetting). For head *h*:

    A_h = L_A(θ_ft) − L_A(θ_ft with head h's OUTPUT-PROJECTION columns restored to θ_pre)

- Restores **only `attention.dense.weight[:, h*64:(h+1)*64]`** — the exact slice the
  taxonomy/ablation primitive already uses (SHA-256-verified). This deliberately AVOIDS
  the fused `query_key_value` per-head-restore problem the panel flagged, and keeps the
  DV on the same operational axis as the importance measure.
- L_A on the **locked** wikitext-103 eval corpus (25×4×2048, seed 42, fp32+TF32) — the
  same tokens as the taxonomy (baseline 2.8918, validated).
- A_h ≥ 0 = causal task-A loss recovered by reverting head *h*'s read-out = its
  contribution to forgetting.

**Secondary (discriminator, reported not gating):** importance-drift =
|Δ|_taskA(θ_ft) − |Δ|_taskA(θ_pre). Restoration-attribution measures *damage*;
importance-drift conflates damage with benign *adaptation*. A dissociation is a finding,
not a relabel trigger.

**DV-VALIDITY GATE (blocking, pre-data).** Because verified epistasis is 78%
synthetic-lethal, single-head restorations may not reconstruct total forgetting. Gate:
`Σ_h A_h / total_forgetting ≥ 0.30`. If below → forgetting is DISTRIBUTED, the per-head
DV is "DV-limited", H1 is **INCONCLUSIVE-BY-DV** (a pre-specified outcome) and the
program pivots to H3 (epistatic forgetting) as primary. No rescue.

**Seeds:** A_h computed under **3 independent fine-tune seeds** (data order); primary
statistics on the per-head median A_h, with seed-variance reported. A NULL must survive
all 3 seeds (no seed is run only after a PASS).

---

## 2. Hypotheses

### H1 (PRIMARY) — trajectory-origin effect, continuous
Among the **critical heads** (final |Δ| ≥ 5e-4; n≈268 = born+emergent+growing; `never`
excluded by design), restoration-attribution depends on INIT importance beyond FINAL
importance + depth.

- **Model:** `y_h ~ rcs(layer, df=3) + log10(|Δ|_final) + log10(|Δ|_init)`, OLS on
  signed-sqrt(A_h). `rcs` = restricted cubic spline, knots at layer {3,9,15,21}.
- **Primary statistic:** partial effect of `log10(|Δ|_init)` — the trajectory-origin
  term — via Type-II LRT, decided by a **layer-cluster residual bootstrap** (24 layer
  clusters, 10k) AND a **stratified permutation** of init within (layer-band × final-
  importance-decile) cells. INIT and FINAL are distinct measurements (no aliasing).
- **Direction:** EXPLORATORY. The CLS "born=protected" prior is dead (apex head is
  emergent/growing; born mid-tier). No directional gate; direction reported descriptively.

### H1-confirm (co-primary, confound-immune) — matched emergent-vs-growing
The single contrast that is both well-powered AND immune-by-construction (panel's
highest-scored element): **emergent (n=162) vs growing (n=88)**, matched within
(layer-band {0–7,8–15,16–23} × final-importance-decile). emergent and growing share
final-importance range and span all depths; they differ in init importance → this IS the
trajectory-shape test, non-parametrically.

- **Test:** van-Elteren-stratified Wilcoxon of A_h, emergent vs growing, conditioning on
  (band × final-decile); two-sided.
- **Decision rule:** H1 is **SUPPORTED** only if BOTH the continuous init-effect (H1) and
  the matched em-vs-gr test (H1-confirm) clear their locked bars. Agreement across a
  powered-continuous and a confound-immune-matched test is the anti-confound guarantee.

### H1b (SECONDARY, scope-limited) — born within early band
born vs matched non-born, **within the early band (L0–7) only** (born not identifiable
elsewhere). Stratified by final-importance-decile. Reported as scope-limited; cannot
carry the headline (panel: born ≈ depth).

### H2 (GATED behind H1 SUPPORTED + DV-validity PASS) — selective consolidation
Does freezing heads by **trajectory class** beat freezing by **current Fisher/magnitude**
at matched frozen-parameter count? (Now clean: freeze-by-class and freeze-by-magnitude
are largely disjoint — born only 4/30 in the top-30-by-importance set.) Conditions:
C0 none / C1 freeze the H1-predicted-fragile class / C2 random / C3 top-Fisher /
C4 freeze never (predicted-safe sanity). Outcome = task-A-retained vs task-B-gained
Pareto, ≥5 seeds, bootstrap CIs. PASS: C1 dominates C2 AND C3 with non-overlapping CIs.

### H3 (GATED, and PROMOTED if DV-limited) — epistatic forgetting
Do high-ablation-ε pairs forget super-additively? `ε_forget_AB = A_AB − A_A − A_B`
(restore both vs each). Now testable: 435 pairs 100% classified. Pre-locked cells (≥48):
emergent×growing 168, growing×growing 91, emergent×emergent 66, born×growing 56,
born×emergent 48. (born×born n=6 → declared NON-TESTABLE a priori.)
- Test A: does pretraining ablation-ε predict ε_forget (cross-operation)?
- Test B: does ε_forget differ by class-pair type, stratified by (band-pair × importance-pair)?

---

## 3. Locked thresholds & kill conditions

All thresholds below are **LOCKED NOW**, except the forgetting-floor *numeric* value:
its RULE (rise > 2·SE) is locked now; the numeric magnitude is measured from a 50-step
pilot and recorded at Phase 1 in a hash-chained note before any H1 fitting.

- **Forgetting-floor gate (Phase 1, blocking):** task-A perplexity rise > 2·SE
  (bootstrap on 25-batch per-batch losses). Else task B too close → switch B.
- **DV-validity gate:** Σ_h A_h / total_forgetting ≥ 0.30, else INCONCLUSIVE-BY-DV → H3.
- **H1 PASS (both required):** continuous init-effect — cluster-bootstrap p < 0.01 AND
  partial η² ≥ 0.03; AND matched em-vs-gr — stratified p < 0.01 AND CLES deviation ≥ 0.10.
- **H1 KILL (clean null):** init-effect p > 0.05 OR partial η² < 0.03, AND/OR matched
  em-vs-gr p > 0.05 → "trajectory origin is epiphenomenal; forgetting is a
  current-importance + depth story." Recorded killed, reduced model reported, no rescue.
- **AMBIGUOUS band** (0.01≤p<0.05 with η²≥0.03): honest "weak/underpowered", no rescue.

---

## 4. Phased protocol (gates)

- **Phase 0** — witness: reproduce a few task-A per-head Δ at θ_pre within 2·SE of the
  frozen CSV (already passed locally for the taxonomy; re-confirm in the FT codebase).
- **Phase 1** — establish forgetting (full FT on task B); forgetting-floor gate.
- **Phase 1b** — DV-validity gate (Σ A_h vs total).
- **Phase 2** — H1 + H1-confirm. Gate → Phase 3.
- **Phase 3** — H2 Pareto (≥5 seeds).
- **Phase 4** — H3 (run regardless if DV-limited).
- **Phase 5** — replicate H1 on OLMo-2 1B (full 384 reclassification first), only if 2–4 pass.

## 5. Task A / B (LOCKED)
- **A** = wikitext-103-raw-v1 LM (taxonomy-aligned; locked corpus, baseline 2.8918).
- **B (PRIMARY)** = **Russian natural-language corpus** (Cyrillic / non-Latin script →
  strong distributional shift from English wikitext, abundant, and learnable so
  task-B-gain is measurable; streamed ru slice of mC4 or Russian Wikipedia, seed + shape
  locked at Phase 1). task-B-gain = held-out Russian LM loss.
- **Escalation chain (pre-specified, NOT post-hoc):** if the Phase-1 floor gate fails
  (forgetting ≤ 2·SE), switch to a more distant script (zh → ar), then to a synthetic
  structured task. Each switch is documented; the chain is fixed now so a switch is not a
  reformulation. Code is **excluded** as B (it is in the Pile → muted forgetting).

## 6. Discipline (binding)
Six rules (direction pre-specified where applicable; single primary; numeric thresholds
locked; null legitimate; no post-hoc reformulation; commit-hash in verdict). fp32+TF32.
SHA-256 weight save/restore. Bootstrap CIs everywhere. Failed predictions → killed, no
rescue language. Pre-reg committed BEFORE Phase 2.

## 7. What each outcome means
| Outcome | Meaning |
|---|---|
| H1+H1-confirm pass | Developmental origin predicts plasticity beyond current state + depth — novel, task-independent signal |
| H1 killed | Forgetting is a current-importance + depth story; trajectory epiphenomenal — clean negative, saves the field a wrong prior |
| DV-limited → H3 | Forgetting is distributed/epistatic; pivot to interaction-level (bridges both repos) |
| H2 pass | Trajectory-class freezing beats Fisher — practical continual-learning criterion |
