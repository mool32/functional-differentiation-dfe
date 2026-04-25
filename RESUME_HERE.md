# Resume here — for next session

**Last context end:** 2026-04-25, post-TinyLlama landing + Robustness pre-reg lock.
**Latest commit on main (paper):** `a323bb8` (TinyLlama-1.1B cross-team replication: PRIMARY FAIL_WRONG_DIRECTION).
**Sister repo:** `Robustness/` locked at `7a5bab4` + Phase 0 prep at `642e383`.

## TinyLlama outcome — closed

ρ(OV_PR @ step-10k, |Δ|) = **+0.4360** (n=176, p=1.5e-9, CI [+0.302, +0.569]).
Direction positive → Rule 1 prerequisite fails → **FAIL_WRONG_DIRECTION** under
locked pre-reg v6 (commit `7523931`). Independent verification matches verdict
JSON to 4 decimal places.

Effective scope: **4 scales × 2 architecture families × 2 teams** (Pythia
GPT-NeoX 160M/410M/1.4B + OLMo-2 1B). Negative-ρ regime is not universal
across gradient-trained transformers; breaks on Llama+GQA+SlimPajama.

Three confounded variables differ between TinyLlama and the 4-scale set
(architecture, data, team). Cause unattributable without new pre-reg
(Rule 5).

See `analyses/tier2_tinyllama_independent_verification.md` for full
trajectory + QK gap + decision rule application.

## What's running right now

Nothing on the paper side. TinyLlama landed and is closed (commit `a323bb8`).

Robustness sister project is **post-lock, pre-Phase-0**:
- Pre-reg v1 locked at `Robustness/` commit `7a5bab4`.
- Phase 0 V-checks notebook ready at `Robustness/notebooks/00_phase0_vchecks.ipynb` (commit `642e383`).
- Awaiting: `gh repo create` + push to GitHub before Colab notebook can clone.
- Then Colab Pro+ runs Phase 0 → if all PASS, v1.1 hash-chain anchor update → Phase 1 main run.

## What to do in next session

### Step 1 — read state
1. Read `PROJECT_MASTER_INDEX.md` (single source of truth across project)
2. Read this file (RESUME_HERE.md)
3. Check git log on both repos: `paper/` → main commit `a323bb8`; `Robustness/` → main commit `642e383`.

### Step 2 — paper-side: writeup decision pending

TinyLlama is closed `FAIL_WRONG_DIRECTION`. Per pre-reg v6 §8 explicit:
"ML cross-architecture claim becomes Pythia + OLMo (family A & B) only."

Two reasonable directions, awaiting user choice:
- **(a) Honest 4-scale paper.** Reframe central claim to "early-checkpoint
  negative-ρ regime within GPT-NeoX/OLMo-2 family on Pile-like data; broken
  in Llama+GQA+SlimPajama (TinyLlama counter-example)". The TinyLlama result
  is INCLUDED as a structural finding, not buried.
- **(b) Defer paper, isolate cause.** Open new pre-reg v7 to disentangle
  the three confounded variables (architecture / data / team) — e.g., run
  a non-GQA Llama on Pile, or TinyLlama on a clean subset. Compute heavy.
  Rule 5 binding: each new variable isolation = own locked pre-reg.

Recommendation: (a) is the high-integrity path. The negative result is
content. The breakdown at TinyLlama is a *finding*, not a setback. The
paper gets a sharp scope and a clean counterexample, instead of a vague
universality claim.

### Step 3 — Robustness side: Phase 0 readiness

Pre-reg v1 locked at `Robustness/` commit `7a5bab4`. Phase 0 V-checks
notebook ready at `notebooks/00_phase0_vchecks.ipynb` (commit `642e383`).
Compute platform: Colab Pro+.

To run Phase 0:
1. From `Robustness/` directory: `gh repo create mool32/robustness-signshift --private --source=. --push` (or push to existing remote).
2. Update `REPO_URL` in the Colab notebook if repo name differs.
3. Run notebook in Colab Pro+ A100. Halts on any V-check failure.
4. On all-PASS: pull V1, V2 anchors from `data/phase0/phase0_summary.json`,
   commit as `v1.1-anchors` to lock numerical baselines into the pre-reg.
5. Then build and run Phase 1 notebook (separate, not yet built).

### Tempting but Rule 5–prohibited

The TinyLlama positive ρ at early checkpoint AND the Robustness H1
(positive Δρ from ALUM continuation) point in the same direction. Tempting
to claim "TinyLlama supports the robustness hypothesis". **No.** TinyLlama
was pre-registered as a universality test under v6; the test was negative
for the universal claim. The Robustness project was pre-registered
separately under `7a5bab4` on Pythia 160M ALUM continuation. They cannot
be merged post-hoc. Each pre-reg stands or falls on its own pre-registered
test.

## Pre-registration discipline still binding

**Six rules locked since session 2026-04-24:**
1. Direction NEGATIVE absolute. Positive = FAIL.
2. Single primary test per pre-reg.
3. Numeric thresholds locked.
4. Null is legitimate.
5. Post-hoc reformulation prohibited (new finding = new pre-reg).
6. Pre-reg commit hash in verdict JSON.

## What NOT to do (without explicit user approval)

- Do not start new biology tests.
- Do not write paper text.
- Do not modify locked pre-registration documents.
- Do not run new ML model tests beyond TinyLlama without locking new pre-reg.

## Key file paths (quick reference)

```
paper/PROJECT_MASTER_INDEX.md            ← navigation
paper/SESSION_STATE_2026_04_24.md        ← ML deep history
paper/SESSION_STATE_BIOLOGY_2026_04_24.md ← biology deep history
paper/analyses/phase1a_findings_framing.md ← canonical language for writeup
paper/analyses/invariants_preregistration_v{1,2,3,4,5,6}*.md ← all pre-regs
paper/analyses/tier2_olmo_verdict.json   ← template for tinyllama_verdict
paper/data/tier2_pre1p4b_*.csv           ← Pythia 1.4B raw
paper/data/tier2_olmo_*.csv              ← OLMo raw
paper/tier2_tinyllama_validation.ipynb   ← currently-running notebook
```

---

*Resume by reading this file first, then PROJECT_MASTER_INDEX.md, then git log.*
