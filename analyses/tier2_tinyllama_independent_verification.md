# TinyLlama-1.1B independent verification — Phase 1 verdict

**Pre-registration:** `invariants_preregistration_v6_tinyllama.md` (locked commit `7523931`).
**Verdict source:** `data/tier2_tinyllama_verdict.json` (computed in Colab notebook).
**Independent verification:** matches verdict.json to 4 decimal places (this file).

## Primary test (Spearman ρ at step-10k, n=176)

| Quantity | verdict.json | independent recompute |
|---|---|---|
| ρ(OV_PR, \|Δ\|) | +0.4360 | +0.4360 |
| p | 1.47e-9 | 1.47e-9 |
| n | 176 | 176 |
| 95% bootstrap CI | [+0.302, +0.569] | [+0.302, +0.569] |
| Null gate span | [−0.138, +0.128] | [−0.138, +0.128] |
| Null gate label | CAUTION | CAUTION |

**Decision rule application** (pre-reg v6 §3, §4):
- Direction: **POSITIVE** (Rule 1 prerequisite NEGATIVE → fails immediately).
- Magnitude: \|ρ\| = 0.4360 ≥ 0.10 → meets FAIL_WRONG_DIRECTION threshold.
- CAUTION-adjusted PASS threshold (0.35) is irrelevant because direction gate fails first.

**Verdict: FAIL_WRONG_DIRECTION.** Confirmed.

## Trajectory (exploratory, secondary, not decision-defining)

| ck | revision | fraction trained | ρ_OV | ρ_QK |
|---|---|---|---|---|
| 10 | step-10k-token-21B | 0.7 % | +0.4360 | +0.6317 |
| 20 | step-20k-token-42B | 1.4 % | +0.3870 | +0.5192 |
| 40 | step-40k-token-84B | 2.8 % | +0.4071 | +0.5394 |
| 80 | step-80k-token-168B | 5.6 % | +0.3543 | +0.3991 |
| 160 | step-160k-token-336B | 11.2 % | +0.1255 | +0.0539 |
| 640 | step-640k-token-1342B | 44.7 % | +0.1177 | +0.0402 |
| 1431* | step-720k-token-1510B | ~50 %* | +0.1194 | +0.0014 |

\* requested step-1431k unavailable; substituted closest-available step-720k-token-1510B (distance 711k). Per pre-reg v6 §1: substitution allowed and logged. **This affects only the final-checkpoint exploratory point**, not primary.

Pattern: **monotone positive → decay toward zero**. Never crosses to negative.

**Comparison to Pythia/OLMo two-phase structure:**
- Pythia 160M/410M/1.4B + OLMo-2 1B: negative at step-1k (~0.7 %), peak negative at ~step-2k, sign-flip 4k–8k, positive late.
- TinyLlama-1.1B: positive at all measured checkpoints, no sign flip, decay magnitude only.

The two-phase structure does **not** replicate in TinyLlama. This is a qualitative regime difference, not a magnitude difference.

## QK active-vs-dead gap at final available checkpoint (ck=1431 → step-720k actually)

- top 25% QK_PR: 39.34
- bottom 25% QK_PR: 12.52
- gap = **+26.8**

Reference (final checkpoints):
- Pythia 160M: +17
- Pythia 410M: +20
- Pythia 1.4B: +41
- OLMo-2 1B (step-16k = 43% trained): +13

TinyLlama gap at ~50% trained (step-720k) = +27 — between 410M and 1.4B in magnitude. The QK active-vs-dead developmental discrimination DOES emerge in TinyLlama, just at smaller magnitude than 1.4B and at a different rate. This is consistent with QK structure being scale-related, separate from the OV_PR sign question.

## Structural implications (pre-reg v6 §8 explicit)

> "If v6 FAILS, ML cross-architecture claim becomes 'Pythia + OLMo (transformer family A & B)' only. TinyLlama-style Llama family would be excluded. Honest result."

Effective post-TinyLlama scope:

**Locked invariant claim, four scales × two architecture families × two teams:**
- Pythia 160M / 410M / 1.4B (GPT-NeoX, Pile, EleutherAI): ρ ∈ [−0.55, −0.42]
- OLMo-2 1B (OLMo-2, Dolma, AllenAI): ρ = −0.49

The negative-ρ early-checkpoint regime is **not** a universal property of gradient-trained transformers. It is a property that holds within the GPT-NeoX-like + OLMo-2 family on Pile-like + Dolma data, but breaks on Llama+GQA+RoPE trained on SlimPajama+StarCoder.

**Three confounded variables differ between TinyLlama and the 4-scale set:**
1. **Architecture:** Llama (RMSNorm, SwiGLU, RoPE, **GQA**) vs GPT-NeoX/OLMo-2.
2. **Data:** SlimPajama+StarCoder (substantial code content) vs Pile/Dolma.
3. **Team:** Singapore U / TinyLlama Project vs EleutherAI/AllenAI.

Per Rule 5 (no post-hoc reformulation): **the cause cannot be assigned without a new pre-registration that isolates one of these variables**. Plausible candidates for v7+ would be:
- A non-GQA Llama-architecture model on Pile-like data (isolates GQA + RMSNorm + SwiGLU + RoPE from data).
- TinyLlama trained on Pile-only (isolates data from architecture).
- A different code-heavy training run on GPT-NeoX (isolates code-content from architecture).

These are NOT pre-registered now and any such test requires a new locked pre-reg before any data are touched.

## What is NOT being claimed

- This is not "Robustness sign-shift hypothesis confirmed". The Robustness project (`Robustness/`, pre-reg `7a5bab4`) tests a different claim on a different model; positive ρ in TinyLlama is not pre-registered evidence for that hypothesis.
- This is not a magnitude problem rescued by tightening thresholds. ρ=+0.44 is large, p<10⁻⁹, well outside any noise interpretation. The result is real.
- This is not a methodology bug. Independent recompute matches verdict.json. Null gate CAUTION (max_abs=0.138) is the same gate label OLMo and Pythia 1.4B saw — not a TinyLlama-specific artefact.

## Outcome

The TinyLlama-1.1B test is **closed under Rules 1–6**. Result is `FAIL_WRONG_DIRECTION`. Cross-architecture claim downgrades to four scales × two architecture families × two teams. Honest scope.
