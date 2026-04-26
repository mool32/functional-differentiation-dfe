# TinyLlama-1.1B vs GPT-NeoX/OLMo-2 — architectural diff (hypothesis space record)

**Created 2026-04-26.** Companion to `tier2_tinyllama_independent_verification.md`
and the `scope_qualified_v1` narrative update.

**Purpose.** Records the candidate hypothesis space for explaining the
TinyLlama-1.1B sign reversal (ρ=+0.44 vs the 4-scale set's [−0.55, −0.42]).
**This document does not assign causation.** Per Rule 5, attribution requires
a new pre-registration that isolates one variable.

---

## Per-feature comparison

| feature | Pythia 160M/410M/1.4B | OLMo-2 1B | TinyLlama-1.1B | shared with OLMo-2 PASS? |
|---|---|---|---|---|
| Norm | LayerNorm + bias | RMSNorm | RMSNorm | ✓ |
| MLP activation | GELU | SwiGLU | SwiGLU | ✓ |
| Positional encoding | RoPE | RoPE | RoPE | ✓ |
| Attention block layout | parallel residual (NeoX) | sequential | sequential | ✓ |
| Bias terms (attn/MLP) | yes | no | no | ✓ |
| **Grouped-query attention** | no (full MHA) | **no (full MHA)** | **yes** (n_kv_heads=4, n_heads=32) | **✗ UNIQUE** |
| Tokenizer | NeoX 50k | Dolma | Llama-2 32k | partial |
| Hidden size | 768 / 1024 / 2048 | 2048 | 2048 | similar to 1B/1.4B scales |
| n_layers | 12 / 24 / 24 | 16 | 22 | similar order |

## Architectural conclusion

**RMSNorm, SwiGLU, RoPE — shared between OLMo-2 (PASS) and TinyLlama (FAIL).**
None of these three features can singly explain the sign reversal because
they are present in both PASS and FAIL models.

**GQA is the unique structural differentiator.** TinyLlama is the only one of
the 5 tested models with grouped-query attention (n_kv_heads=4 sharing across
n_heads=32, i.e. 8 query heads share each KV head's W_K/W_V).

This changes the per-head OV_PR computation: in standard MHA each head has its
own W_V slice, so W_OV_h = W_O[:, h·d:(h+1)·d] @ W_V[h·d:(h+1)·d, :] is unique
per head. In GQA, 8 query heads share one W_V slice; the per-head W_OV is
constructed from a *shared* W_V re-used across the KV-group. The effective
spectral structure of W_OV under GQA may differ qualitatively from MHA.

## Non-architectural confounds (NOT part of "architectural" hypothesis)

These differ between TinyLlama and the 4-scale set independently of
architecture and must be enumerated for clean future pre-registrations:

- **Training data composition.** SlimPajama (627B tokens, code-light) +
  StarCoderData (heavy code). NL:code ratio ≈ 7:3 per TinyLlama documentation.
  Pile (Pythia) and Dolma (OLMo-2) have substantially less code-density.
- **Training duration.** TinyLlama trained on 3T tokens. Pythia 1.4B trained
  on ≈300B (Pile single epoch). Long horizon may matter.
- **Team / codebase.** Singapore U / TinyLlama Project codebase is independent
  from EleutherAI's GPT-NeoX and AllenAI's OLMo. Different config defaults,
  different optimization details (ZeRO, FSDP variants, etc.).
- **Distillation status.** TinyLlama is **not** distilled (trained from scratch
  on SlimPajama+StarCoderData). This was initially mis-stated in some session
  notes; corrected here. Llama-2 architecture template was used, but training
  is from scratch. So distillation cannot be invoked to explain TinyLlama
  behavior.

## Candidate hypotheses (each requires its own pre-reg if pursued)

These are listed as the **hypothesis space** seeded by the TinyLlama outcome.
None are claimed; each would require pre-registration before any data
collection per Rules 1–6.

### H_GQA — Grouped-query attention inverts early-checkpoint OV ρ sign

**Mechanism (speculative, generative source only):** Sharing W_V across query
heads in GQA changes the structure of W_OV in a way that systematically
alters the spectral-invariant predictivity sign at early checkpoints.

**Test design (would require pre-reg):** Train (or find) a non-GQA
Llama-architecture model on Pile-like data, with intermediate checkpoints
covering ~0.7% of training. Apply identical sampling, same eval, same
correlation test as v6.

**Feasibility:** No clean public candidate currently known. Would require
custom training run (~$500–2000 compute estimated) or finding non-GQA
Llama-style intermediate checkpoints.

### H_data — Code-heavy training data inverts early-checkpoint OV ρ sign

**Mechanism (speculative):** Code data has different statistical structure
(syntactic regularity, narrower entropy) than natural language. Heads that
specialize on code may exhibit different spectral signatures at early
training, including a different relationship to ablation impact.

**Test design (would require pre-reg):** Train (or find) a GPT-NeoX
architecture model with intermediate checkpoints on a code-heavy data
mixture (e.g. SlimPajama+StarCoder ratio matched to TinyLlama, but
GPT-NeoX architecture). Or: continue Pythia 160M from step1000 on a
code-heavy data subset (small N, exploratory).

**Feasibility:** Pythia continuation route is cheaper. Estimated $100–300
for short continuation. Notably **this overlaps with the Robustness/
infrastructure** but tests a different hypothesis (data-effect vs
training-objective-effect). Would be a separate pre-reg.

### H_team — Codebase-level optimizer/init defaults invert ρ sign

**Mechanism (speculative):** Different team codebases use different default
hyperparameters (LR schedule warmup, β₁/β₂, weight decay, init scale, etc.)
that may compose into different early-training spectral structure.

**Test design (would require pre-reg):** Train two identical-architecture
models with same data, one with TinyLlama-Project codebase defaults, one
with EleutherAI defaults. Compare early-checkpoint ρ.

**Feasibility:** Compute-heavy. Lowest priority; the team-effect hypothesis
is generally less interesting unless the other two fail to explain.

## Out of scope for current testing

- **H_distillation** — would have been: "distillation creates implicit
  regularization that inverts ρ sign". **Inapplicable to TinyLlama** because
  TinyLlama is not distilled. If someone wants to test distillation effects,
  they need a different model and separate pre-reg. Llama-3.2-1B is partially
  distilled (KD from Llama 3.1 8B/70B logits) but Meta has not released
  intermediate checkpoints, blocking direct early-window comparison.

## Rule 5 binding

This document is a **hypothesis space record** for future planning. It does
not constitute evidence for any hypothesis. None of H_GQA, H_data, H_team
have been pre-registered. None can be cited as "supported by TinyLlama
outcome" without pre-registration first.

The TinyLlama outcome is what it is: ρ=+0.44 under pre-reg v6, FAIL_WRONG_DIRECTION,
closed under Rules 1–6. Future pre-regs can use the TinyLlama observation as
*motivation*, not as *evidence*.

## Cross-reference

- Pre-reg v6: `analyses/invariants_preregistration_v6_tinyllama.md` (locked
  commit `7523931`, closed commit `a323bb8`).
- Independent verification: `analyses/tier2_tinyllama_independent_verification.md`.
- Robustness sister project (orthogonal pre-reg `7a5bab4` testing ALUM
  continuation on Pythia 160M): does **not** test H_GQA / H_data / H_team.
  Robustness verdict will not be cited as evidence for these hypotheses
  per Rule 5.
