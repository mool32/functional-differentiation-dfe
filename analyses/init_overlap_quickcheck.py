"""Init-overlap quickcheck: do born/emergent/growing/never classes correspond
to a gradient of weight-space overlap with Pythia 410M initialization?

Exploratory, NOT pre-registered. Decides whether the prior×data axis is worth
formalizing in a v2 pre-reg with cross-architecture validation.

Pre-data expectations (recorded BEFORE compute, informally):
  - Main prediction: born ≫ emergent on cos_sim. Born heads' weights should
    sit near init (their function was "in the prior"); emergent heads should
    have drifted far (their function was constructed from data).
  - Never is informative either way:
      high cos_sim → never heads received no gradient pressure, stayed near init
      low cos_sim  → never heads drifted without functional anchor

Method:
  - Load Pythia 410M revisions step0 and step143000 (both cached locally).
  - For each of 144 tracked heads (layer × head from phase1a_spectral_invariants.csv):
      Extract W_Q, W_K, W_V (each 64×1024) from query_key_value
      Extract W_O slice (1024×64) from dense
  - Compute three metrics per head:
      cos_sim_qkvo  = cos(flatten([Q,K,V,O])_init, flatten([Q,K,V,O])_final)
      rel_drift     = ||final - init|| / ||init||  (on same flattened vector)
      cos_sim_ov    = cos(flatten(W_O @ W_V)_init, flatten(W_O @ W_V)_final)
        — OV circuit on residual stream, the standard 1024×1024 form;
          user wrote "W_V @ W_O" notationally — both refer to same circuit,
          we use W_O @ W_V matching phase1a_spectral.py convention.
  - Group by class; report median + IQR.
  - Stats: Kruskal-Wallis across 4 classes per metric;
           Mann-Whitney U pairwise born-vs-{emergent, growing, never}.
           No multiple-testing correction (quick check, not decision-defining).
  - Violins: 3 metrics, classes ordered born → growing → emergent → never.

Outputs:
  - paper/data/init_overlap_quickcheck.csv  (per-head, all 3 metrics + class)
  - paper/figures/init_overlap_quickcheck/{cos_qkvo,rel_drift,cos_ov}.pdf
  - paper/analyses/init_overlap_quickcheck.md (report)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
FIGS = ROOT / 'figures' / 'init_overlap_quickcheck'
FIGS.mkdir(parents=True, exist_ok=True)

MODEL_NAME = 'EleutherAI/pythia-410m-deduped'
REV_INIT = 'step0'
REV_FINAL = 'step143000'
N_LAYERS = 24
D_HEAD = 64
HIDDEN = 1024
FIXED_HEADS = [0, 3, 6, 9, 12, 15]  # Paper 2 / 3 sample
CLASS_ORDER = ['born', 'growing', 'emergent', 'never']
CLASS_COLORS = {'born': '#1f77b4', 'growing': '#ff7f0e',
                'emergent': '#d62728', 'never': '#999999'}


# ---------------------------------------------------------------------------
# Per-head weight extraction
# ---------------------------------------------------------------------------

def extract_head_weights(model, layer: int, head: int) -> dict:
    """Return W_Q, W_K, W_V (each 64×1024) and W_O (1024×64) as numpy."""
    block = model.gpt_neox.layers[layer]
    qkv = block.attention.query_key_value.weight.detach().to(torch.float32).cpu().numpy()
    Wo = block.attention.dense.weight.detach().to(torch.float32).cpu().numpy()
    h = head
    qkv_slice = qkv[3 * D_HEAD * h: 3 * D_HEAD * (h + 1), :]
    return {
        'Q': qkv_slice[0:D_HEAD, :],
        'K': qkv_slice[D_HEAD:2 * D_HEAD, :],
        'V': qkv_slice[2 * D_HEAD:3 * D_HEAD, :],
        'O': Wo[:, h * D_HEAD:(h + 1) * D_HEAD],
    }


def collect_per_head_weights(revision: str, head_list) -> dict:
    """Returns {(layer, head): {'Q', 'K', 'V', 'O'}} for the given revision."""
    from transformers import AutoModelForCausalLM
    print(f'[load] {MODEL_NAME} revision={revision}', flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, revision=revision, torch_dtype=torch.float32
    ).eval()
    print(f'[load]   loaded in {time.time()-t0:.1f}s', flush=True)
    out = {}
    for L, H in head_list:
        out[(L, H)] = extract_head_weights(model, L, H)
    del model
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float('nan')
    return float(np.dot(a, b) / (na * nb))


def rel_drift(init: np.ndarray, final: np.ndarray) -> float:
    init_f = init.flatten().astype(np.float64)
    final_f = final.flatten().astype(np.float64)
    n0 = np.linalg.norm(init_f)
    if n0 == 0:
        return float('nan')
    return float(np.linalg.norm(final_f - init_f) / n0)


def per_head_metrics(w_init: dict, w_final: dict) -> dict:
    cat_init = np.concatenate([w_init[k].flatten() for k in 'QKVO'])
    cat_final = np.concatenate([w_final[k].flatten() for k in 'QKVO'])
    ov_init = w_init['O'] @ w_init['V']      # (1024, 1024)
    ov_final = w_final['O'] @ w_final['V']
    return {
        'cos_sim_qkvo': cos_sim(cat_init, cat_final),
        'rel_drift': rel_drift(cat_init, cat_final),
        'cos_sim_ov': cos_sim(ov_init, ov_final),
    }


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def per_class_summary(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = []
    for cls in CLASS_ORDER:
        sub = df[df['class'] == cls][metric].dropna()
        if len(sub) == 0:
            rows.append({'class': cls, 'n': 0, 'median': np.nan,
                         'q25': np.nan, 'q75': np.nan})
            continue
        rows.append({
            'class': cls, 'n': len(sub),
            'median': float(sub.median()),
            'q25': float(sub.quantile(0.25)),
            'q75': float(sub.quantile(0.75)),
        })
    return pd.DataFrame(rows)


def kw_and_pairwise(df: pd.DataFrame, metric: str) -> dict:
    by_class = {c: df[df['class'] == c][metric].dropna().values
                for c in CLASS_ORDER}
    kw = sp.kruskal(*[by_class[c] for c in CLASS_ORDER if len(by_class[c]) > 0])
    pairwise = {}
    born = by_class['born']
    for other in ['emergent', 'growing', 'never']:
        u_stat, p = sp.mannwhitneyu(born, by_class[other], alternative='two-sided')
        pairwise[f'born_vs_{other}'] = {'U': float(u_stat), 'p': float(p),
                                        'born_n': len(born),
                                        f'{other}_n': len(by_class[other])}
    return {'kruskal_wallis': {'H': float(kw.statistic), 'p': float(kw.pvalue)},
            'pairwise_mwu': pairwise}


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def violin_plot(df: pd.DataFrame, metric: str, title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [df[df['class'] == c][metric].dropna().values for c in CLASS_ORDER]
    parts = ax.violinplot(data, showmedians=True, showextrema=False,
                          widths=0.78)
    for i, body in enumerate(parts['bodies']):
        body.set_facecolor(CLASS_COLORS[CLASS_ORDER[i]])
        body.set_alpha(0.55)
        body.set_edgecolor('black')
        body.set_linewidth(0.6)
    if 'cmedians' in parts:
        parts['cmedians'].set_color('black')
        parts['cmedians'].set_linewidth(1.5)
    # overlay individual heads as small dots, jittered
    rng = np.random.default_rng(20260508)
    for i, vals in enumerate(data):
        x = i + 1 + rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(x, vals, color=CLASS_COLORS[CLASS_ORDER[i]],
                   edgecolor='black', s=14, alpha=0.6, linewidth=0.4)
    ax.set_xticks(range(1, len(CLASS_ORDER) + 1))
    ax.set_xticklabels([f'{c}\n(n={len(d)})' for c, d in zip(CLASS_ORDER, data)])
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    cls_csv = TABLES / 'phase1a_spectral_invariants.csv'
    print(f'[class] reading {cls_csv}', flush=True)
    cls_df = pd.read_csv(cls_csv)[['layer_idx', 'head_idx', 'class']].copy()
    head_list = list(zip(cls_df['layer_idx'].tolist(), cls_df['head_idx'].tolist()))
    print(f'[class] {len(head_list)} heads, classes: '
          f'{cls_df["class"].value_counts().to_dict()}', flush=True)

    # Load both revisions, extract weights
    w_init = collect_per_head_weights(REV_INIT, head_list)
    w_final = collect_per_head_weights(REV_FINAL, head_list)

    # Per-head metrics
    print('[metrics] computing per-head metrics...', flush=True)
    rows = []
    for L, H in head_list:
        m = per_head_metrics(w_init[(L, H)], w_final[(L, H)])
        rows.append({'layer_idx': L, 'head_idx': H, **m})
    metrics_df = pd.DataFrame(rows).merge(cls_df, on=['layer_idx', 'head_idx'])

    out_csv = DATA / 'init_overlap_quickcheck.csv'
    metrics_df.to_csv(out_csv, index=False)
    print(f'[metrics] wrote {out_csv}', flush=True)

    # Per-class summary + stats
    print('\n=== Per-class summary (median, IQR) ===')
    summaries = {}
    stats = {}
    for metric in ['cos_sim_qkvo', 'rel_drift', 'cos_sim_ov']:
        summ = per_class_summary(metrics_df, metric)
        summaries[metric] = summ
        print(f'\n{metric}:')
        print(summ.to_string(index=False))
        stats[metric] = kw_and_pairwise(metrics_df, metric)
        kw = stats[metric]['kruskal_wallis']
        print(f'  Kruskal-Wallis: H={kw["H"]:.2f}, p={kw["p"]:.3e}')
        for k, v in stats[metric]['pairwise_mwu'].items():
            print(f'  {k}: U={v["U"]:.0f}, p={v["p"]:.3e}')

    # Plots
    print('\n[plot] writing violin figures...', flush=True)
    titles = {
        'cos_sim_qkvo': 'cos(flatten[Q,K,V,O]) init→final, by class',
        'rel_drift': '||final - init|| / ||init||  (on flatten[Q,K,V,O])',
        'cos_sim_ov': 'cos(flatten(W_O @ W_V)) init→final  (OV circuit)',
    }
    for metric, title in titles.items():
        violin_plot(metrics_df, metric, title, FIGS / f'{metric}.pdf')

    # Markdown report
    print('[report] writing markdown...', flush=True)
    write_markdown(metrics_df, summaries, stats, FIGS, time.time() - t0)
    print(f'[done] total {time.time() - t0:.1f}s', flush=True)


def write_markdown(metrics_df, summaries, stats, figs_dir, elapsed):
    p = HERE / 'init_overlap_quickcheck.md'
    rel_figs = figs_dir.relative_to(ROOT.parent)

    def fmt_summary(metric):
        s = summaries[metric]
        lines = ['| class | n | median | IQR (25–75%) |',
                 '|-------|---|--------|--------------|']
        for _, row in s.iterrows():
            iqr = (f'{row["q25"]:.4f} – {row["q75"]:.4f}'
                   if pd.notna(row['q25']) else '—')
            med = f'{row["median"]:.4f}' if pd.notna(row['median']) else '—'
            lines.append(f'| {row["class"]} | {int(row["n"])} | {med} | {iqr} |')
        return '\n'.join(lines)

    def fmt_stats(metric):
        st = stats[metric]
        kw = st['kruskal_wallis']
        out = [f'- Kruskal-Wallis (4 classes): H = {kw["H"]:.2f}, p = {kw["p"]:.3e}']
        for k, v in st['pairwise_mwu'].items():
            out.append(f'- {k}: U = {v["U"]:.0f}, p = {v["p"]:.3e}')
        return '\n'.join(out)

    interp = generate_interpretation(summaries, stats)
    text = f"""# Init-overlap quickcheck — Pythia 410M step0 vs step143000

**Status:** EXPLORATORY (not pre-registered). 2026-05-08.
**Runtime:** {elapsed:.1f}s on local CPU.
**Classification source:** `paper/tables/phase1a_spectral_invariants.csv` (144 heads, classes: born/emergent/growing/never).
**Revisions:** `step0` (init) and `step143000` (final).

## Pre-data expectations (recorded before compute)

- Primary expectation: **born ≫ emergent** on cos_sim — born heads' weights stay near init; emergent drift far.
- **never** is informative either way:
  - high cos_sim → no gradient pressure, stayed near init
  - low cos_sim → drifted without functional anchor

## Per-class results

### cos_sim_qkvo (concatenated [Q,K,V,O], higher = more init-like)

{fmt_summary('cos_sim_qkvo')}

{fmt_stats('cos_sim_qkvo')}

![cos_sim_qkvo]({rel_figs}/cos_sim_qkvo.pdf)

### rel_drift (||Δw||/||w₀||, lower = more init-like)

{fmt_summary('rel_drift')}

{fmt_stats('rel_drift')}

![rel_drift]({rel_figs}/rel_drift.pdf)

### cos_sim_ov (OV circuit W_O @ W_V, higher = more init-like)

{fmt_summary('cos_sim_ov')}

{fmt_stats('cos_sim_ov')}

![cos_sim_ov]({rel_figs}/cos_sim_ov.pdf)

## Interpretation

{interp}

## Caveat

Weight-space overlap is necessary-but-not-sufficient evidence for "function was in
the prior". A high cos_sim says weights look similar to init; it does not directly
say function was already present. A negative result here closes only the cheapest
operationalization of the prior×data axis — it leaves open formulations through
trajectory of Δ-importance, gradient norms, or representation similarity.

## Data

- `paper/data/init_overlap_quickcheck.csv` — per-head metrics with class labels.
- `paper/analyses/init_overlap_quickcheck.py` — script (this analysis).
"""
    p.write_text(text)
    print(f'[report] wrote {p}', flush=True)


def generate_interpretation(summaries, stats) -> str:
    s_qkvo = summaries['cos_sim_qkvo'].set_index('class')
    s_drift = summaries['rel_drift'].set_index('class')
    s_ov = summaries['cos_sim_ov'].set_index('class')

    def med(s, c): return s.loc[c, 'median']

    born_qkvo = med(s_qkvo, 'born')
    em_qkvo = med(s_qkvo, 'emergent')
    nev_qkvo = med(s_qkvo, 'never')
    gw_qkvo = med(s_qkvo, 'growing')

    kw_p = stats['cos_sim_qkvo']['kruskal_wallis']['p']
    born_em_p = stats['cos_sim_qkvo']['pairwise_mwu']['born_vs_emergent']['p']
    born_nev_p = stats['cos_sim_qkvo']['pairwise_mwu']['born_vs_never']['p']

    direction_main = 'YES' if born_qkvo > em_qkvo else 'NO'
    never_signal = ('high init-overlap (no gradient pressure)'
                    if nev_qkvo > em_qkvo else 'drifted without functional anchor')

    lines = [
        f'**Main prediction (born ≫ emergent on cos_sim_qkvo): {direction_main}.** '
        f'Born median = {born_qkvo:.4f}, emergent median = {em_qkvo:.4f}. '
        f'Mann-Whitney U p = {born_em_p:.2e}.',
        '',
        f'**Never class direction:** median cos_sim_qkvo = {nev_qkvo:.4f} → '
        f'consistent with **{never_signal}**. Mann-Whitney U vs born p = {born_nev_p:.2e}.',
        '',
        f'**Class ordering on cos_sim_qkvo** (high → low init overlap): '
        + ' > '.join(sorted(['born', 'growing', 'emergent', 'never'],
                            key=lambda c: -s_qkvo.loc[c, 'median'])),
        '',
        f'**Cross-class Kruskal-Wallis on cos_sim_qkvo: p = {kw_p:.3e}.**',
        '',
        '**Decision (informal):** ',
    ]
    if direction_main == 'YES' and born_em_p < 0.05 and kw_p < 0.05:
        lines.append('Pattern present — formalize in v2 pre-reg with cross-architecture (OLMo-2 1B) validation.')
    elif direction_main == 'YES' and (born_em_p < 0.1 or kw_p < 0.1):
        lines.append('Direction correct, weak signal — consider larger-N replication (more heads, additional models) before pre-reg.')
    else:
        lines.append('Hypothesis not supported on this operationalization — '
                     'static weight-overlap does not separate the four classes. '
                     'If pursued, reformulate via trajectory or activation-space measures.')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
