# Init-overlap quickcheck — layer-aware follow-up

**Status:** EXPLORATORY follow-up to `init_overlap_quickcheck.md` (2026-05-08).
**Why this file is separate:** the original report's interpretation section reflects the reading available *before* layer-stratification. The two-axis decomposition below was *discovered* by a confound check, not formulated in advance. Keeping this as a separate file preserves provenance — important for any future paper that hypothesizes the decomposition, since the honest precedent must be cited.

---

## 1. The confound — brief, with reference

Original report: cos_sim_qkvo class ordering born > growing > emergent > never (KW p = 5.4×10⁻⁷), interpreted as gradient of prior×data weight in functional specialization.

Layer stratification reveals:

- **All 6 born heads sit in early layers (0-7).** Mid and late born-bins are empty.
- **All classes drift more in late layers** (Spearman ρ(layer, rel_drift): never +0.70, growing +0.37, emergent +0.26).
- **Class effect within early bin survives** (KW p = 3.7×10⁻³ on cos_sim_qkvo within early), so the gradient is not purely a layer artifact.
- **Class effect within late bin** is dominated by never having 2.7× higher rel_drift than growing/emergent (KW p = 1.5×10⁻⁴).

Numerical detail: see original report and `paper/figures/init_overlap_quickcheck/never_bimodality_layers.pdf`, `never_layer_histogram.pdf`.

---

## 2. The born-depth association — central interpretive question

That all 6 born heads in Pythia 410M are in early layers is a *structural fact about the class definition as observed*, not about the sample. Two distinct readings:

**(A) Intrinsic** — born functionality is *only possible* in early layers, by structural reasons related to information flow and gradient attenuation. Born heads necessarily acquire their function near the input where the residual stream is closer to raw embeddings and far from loss-driven gradient pressure. Under (A), "born-ness" is *constitutively* an early-layer phenomenon, and the class label cannot be separated from layer position.

**(B) Sample-specific** — born functionality is in principle possible at any depth; in Pythia 410M it happened to crystallize in early layers due to particulars of architecture, data, or initialization. Other models could exhibit born heads in middle or late layers.

**These readings have very different implications.** Under (A), the prior×data axis we hypothesized in the original report is *confounded with depth as a definition*, and the original interpretation needs reformulation: born is not "weight prior dominates over data" generally, but specifically "early-layer functional anchor". Under (B), the original interpretation can hold, with the Pythia depth-restriction being an empirical particular.

**This is the central question that cross-architecture replication discriminates.** Not a secondary check — the primary epistemic purpose.

---

## 3. Two-axis decomposition as working hypothesis

The follow-up data suggests two distinct properties were conflated in the original "init-overlap" reading:

| Property | Operationalization | Currently observed in |
|---|---|---|
| **1. Init function preserved** | high cos_sim_ov | born only |
| **2. Coherent gradient channeling under high pressure** | low rel_drift in late layers | growing + emergent (vs never's wildness) |

Born holds both properties simultaneously. *We cannot decompose the two on Pythia 410M alone* — they correlate by virtue of born being the only class with both depth-restriction AND functional anchor.

To empirically separate, we need observations in the corners that don't currently exist in our sample:

- **(corner i)** *high cos_sim_ov, late layer*: a head with init-anchored OV function *not* protected by early-layer depth. Tests whether anchor alone preserves cos_sim under late-layer gradient pressure.
- **(corner ii)** *low cos_sim_ov, early layer, low drift*: a head without anchor in the depth-protected regime. Tests whether depth alone produces coherent drift without functional anchor.

If neither corner exists in any architecture we test, the two axes are not empirically separable in standard transformers — which is itself a content-rich finding. If corners do exist in OLMo-2 1B (different head_dim, different attention layout), the decomposition is real and the original prior×data reading needs to be replaced by the joint structure.

---

## 4. Layer effect as new operationalization candidate

Spearman ρ = +0.70 for never on (layer, rel_drift), with the natural reading: late layers receive higher-magnitude gradient (closer to loss, less attenuation), and heads without functional anchor channel that gradient incoherently — wide, undirected drift. Heads with anchor channel the same magnitude in structured directions.

This is **a different kind of measurement than σ_max in Phase 1.** σ_max was instantaneous, weight-only, per-checkpoint. The drift-by-depth pattern is **integrated over the full training trajectory** and is sensitive to the *coherence* of gradient updates, not their instantaneous spectral norm.

This is plausibly the right substrate for the criticality framework that Phase 1 closed-failed on. Integrated gradient coherence is explicitly a temporal-trajectory measurement; σ_max stationarity was a static-substrate measurement. The Phase 1 FAIL closes σ_max as an operationalization but does not close the underlying conceptual hypothesis. **It does, however, mean any new operationalization needs its own pre-registration and decision rule, separate from Phase 1.**

We do not pursue this here. Logged as a candidate for a separate follow-up program if the v2 below establishes that the depth-coherence pattern replicates.

**Bridge to §5.** The "channeling test" in the v2 sketch below, and the "bandwidth observable" listed there as exploratory secondary, both *follow from this coherence framing* — not from independent observations. The channeling test asks "do non-anchored heads in late layers show wider rel_drift than anchored ones?" — that is the directly-observable consequence of the incoherence-vs-coherence distinction. The bandwidth observable (drift IQR-width) is the statistical compression of the same consequence into a single number. Both are operationalizations of §4's coherence reading using only weight-snapshot data, no gradient computation. If the coherence reading is wrong, both should fail to replicate; if it is right, the channeling test is the cleaner test (paired contrast) and the bandwidth is the compressed proxy.

---

## 5. v2 pre-registration sketch

Not yet a pre-reg document — sketch of components for one. To be formalized after v2 design lock.

**Two primary tests, both must PASS for replication success:**

| Test | Restriction | Statistic | Direction | Decision rule |
|---|---|---|---|---|
| Anchor | within early bin | MWU(cos_sim_ov, born vs (growing ∪ emergent ∪ never)) | one-sided, born higher | p < 0.01 AND median ratio ≥ 2× |
| Channeling | within late bin (born absent here by construction) | MWU(rel_drift, never vs (growing ∪ emergent)) | one-sided, never higher | p < 0.01 AND median ratio ≥ 1.5× |

Decision rules numerical thresholds **to be locked from the Pythia 410M effect sizes** — anchor observed ratio cos_sim_ov: born/growing within early bin = 0.034/0.017 ≈ 2.0×; channeling observed ratio rel_drift: never/(growing+emergent) within late bin = 4.95/1.80 ≈ 2.7×. Setting v2 thresholds slightly below (2× and 1.5×) gives moderate margin against inflated Pythia effect sizes.

**Sample size constraint to lock pre-data.** n_born on Pythia 410M = 6 (and all 6 in early bin). If OLMo-2 1B yields n_born ≈ 6–10 in early bin, MWU power for cos_sim_ov ratio 2× detection is marginal. **Pre-data calculation: minimum detectable effect size for one-sided MWU at α = 0.01, power = 0.80, with the expected n_born and n_other.** If MDE > 2×, replication is *underpowered for the locked threshold* and an inconclusive verdict is possible — must be acknowledged before run, not reformulated post-data.

**Locked secondary predictions for OLMo-2:**

- *Depth-drift gradient*: Spearman ρ(layer_idx, rel_drift) for never ≥ +0.50. Tests whether the depth-coherence pattern replicates across architectures or is Pythia-specific.
- *Born depth distribution*: ≥ 75% of OLMo-2 born heads in the first half of layers. Tests reading (A) vs (B) directly. (A) predicts strong concentration; (B) predicts roughly uniform distribution.

These are descriptive predictions — they do not gate the primary anchor/channeling decision, but their direction informs the (A)/(B) discrimination regardless of primary verdict.

**Exploratory secondary (not pre-registered for decision):**

- Late-layer drift IQR-width in never as proxy for gradient incoherence. Logged because it is operationalizable without computing gradients themselves. Becomes primary in a hypothetical v3 *iff* it correlates with directly-measured gradient projections in a supplementary analysis. We do not commit to that supplementary analysis in v2.

**Cross-architecture target:** OLMo-2 1B (`allenai/OLMo-2-1124-7B` or 1B variant; pin SHA at lock time). Different head_dim (64 in Pythia 410M, 64 in OLMo-2 1B by spec — verify), different attention layout (Llama-style), different training data. Replication on this substrate addresses both reading-(A)-vs-(B) and the architectural specificity of depth-coherence.

---

## 6. Provenance note

The two-axis decomposition (anchor + channeling) and the integrated-gradient-coherence reading of late-layer never drift are **post-hoc findings from confound analysis**, not pre-registered hypotheses of the original quickcheck. Any future paper that frames "we hypothesized X" must cite this file as the precedent where X first appeared and acknowledge that the decomposition emerged from data-driven follow-up, not initial design.

The original quickcheck (`init_overlap_quickcheck.md`) tested a single one-axis hypothesis (prior×data gradient on weight overlap). It returned positive on that test. The layer-aware re-reading does not invalidate the original positive result — it re-interprets what the positive result means structurally.

---

## Files

- `paper/analyses/init_overlap_quickcheck.md` — original baseline report (one-axis hypothesis, positive verdict).
- `paper/analyses/init_overlap_quickcheck.py` — script that produced the underlying data.
- `paper/data/init_overlap_quickcheck.csv` — per-head metrics (raw data for both reports).
- `paper/figures/init_overlap_quickcheck/never_bimodality_layers.pdf` — scatter rel_drift × layer.
- `paper/figures/init_overlap_quickcheck/never_layer_histogram.pdf` — per-mode layer distribution.
