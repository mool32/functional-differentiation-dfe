"""Criticality Phase 1: trajectory spectral invariants on Pythia 410M.

Pre-registration: paper/analyses/criticality_preregistration_v1.md
Statistic: per-head log-σ trajectory standard deviation, per class.
Decision: R = min_{C ≠ born} TV~_C / TV~_born.
PASS iff R > 2.0 AND bootstrap 95% CI lower bound > 1.0.

Inputs:
  - paper/data/all_ablations.csv  (for class assignment, reproduces phase1a)
  - HuggingFace Pythia 410M revisions step{512,1000,2000,4000,8000,16000,64000,143000}

Outputs:
  - paper/data/criticality_phase1_spectral_8ckpt.parquet
  - paper/analyses/criticality_phase1_verdict.json
  - paper/figures/criticality_phase1_class_trajectories.pdf

Compute: ~30 min CPU total, dominated by 8 checkpoint loads of Pythia 410M.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'data'
TABLES = ROOT / 'tables'
FIGS = ROOT / 'figures'
TABLES.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

# Reuse helpers from phase1a (avoid duplication of OV/QK extraction logic)
sys.path.insert(0, str(HERE))
from phase1a_spectral import (  # noqa: E402
    head_spectral_invariants,
    build_outcome_table,
    FIXED_HEADS,
    N_LAYERS,
    MODEL_NAME,
)

CHECKPOINTS = [512, 1000, 2000, 4000, 8000, 16000, 64000, 143000]
RNG_SEED = 20260508
N_BOOT = 10_000

# Decision thresholds — LOCKED in pre-reg §4.
R_THRESHOLD = 2.0
R_CI_LOWER_THRESHOLD = 1.0

# Class definitions — LOCKED in pre-reg §3.
CRIT = 5e-4
BORN_LOW = 1e-4

# All four classes participate in the test; transient is descriptive only.
PRIMARY_CLASSES = ['born', 'emergent', 'growing', 'never']


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def compute_per_checkpoint_spectral(checkpoints=CHECKPOINTS) -> pd.DataFrame:
    """Run head_spectral_invariants over (checkpoints × 144 heads). Returns long-form DF."""
    from transformers import AutoModelForCausalLM

    rows = []
    for step in checkpoints:
        revision = f'step{step}'
        print(f'[ckpt {step}] loading {MODEL_NAME} revision={revision}...', flush=True)
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, revision=revision, torch_dtype=torch.float32
        ).eval()
        print(f'[ckpt {step}]   loaded in {time.time()-t0:.1f}s', flush=True)
        for L in range(N_LAYERS):
            for H in FIXED_HEADS:
                inv = head_spectral_invariants(model, L, H)
                rows.append({
                    'checkpoint': step,
                    'layer_idx': L, 'head_idx': H,
                    **inv,
                })
            if L % 6 == 0:
                print(f'[ckpt {step}]   layer {L} done', flush=True)
        del model
    return pd.DataFrame(rows)


def assign_classes_from_ablations() -> dict:
    """Re-derive (layer, head) → class using LOCKED thresholds. Returns dict."""
    _, classes = build_outcome_table()  # phase1a uses same CRIT and BORN_LOW
    return classes


# ---------------------------------------------------------------------------
# Trajectory variance and decision statistic
# ---------------------------------------------------------------------------

def per_head_tv(spectral_df: pd.DataFrame, column: str) -> pd.Series:
    """TV(σ; l, h) = std_t(log σ(l, h, t)) across the 8 checkpoints."""
    pivot = spectral_df.pivot_table(
        index=['layer_idx', 'head_idx'],
        columns='checkpoint',
        values=column,
    )
    # Numerical safety: σ values are positive by construction; tiny noise floor.
    log_pivot = np.log(np.clip(pivot.values, 1e-12, None))
    return pd.Series(log_pivot.std(axis=1, ddof=1), index=pivot.index)


def class_median_tv(tv: pd.Series, class_assignments: dict) -> dict:
    """Per-class median TV. Restricted to PRIMARY_CLASSES."""
    out = {}
    for cls in PRIMARY_CLASSES:
        members = [k for k, v in class_assignments.items() if v == cls]
        if not members:
            out[cls] = float('nan')
            continue
        vals = tv.reindex(members).dropna().values
        out[cls] = float(np.median(vals)) if len(vals) else float('nan')
    return out


def decision_R(tv: pd.Series, class_assignments: dict) -> tuple[float, dict]:
    """R = min_{C ≠ born} TV~_C / TV~_born. Returns (R, per_class_medians)."""
    medians = class_median_tv(tv, class_assignments)
    born_med = medians['born']
    if not np.isfinite(born_med) or born_med <= 0:
        return float('nan'), medians
    others = [medians[c] for c in PRIMARY_CLASSES if c != 'born']
    others = [v for v in others if np.isfinite(v) and v > 0]
    if not others:
        return float('nan'), medians
    return float(min(others) / born_med), medians


def bootstrap_R_ci(tv: pd.Series, class_assignments: dict,
                   n_boot=N_BOOT, seed=RNG_SEED) -> tuple[float, float]:
    """95% bootstrap CI for R, resampling within-class with replacement."""
    rng = np.random.default_rng(seed)
    by_class = {
        c: tv.reindex([k for k, v in class_assignments.items() if v == c]).dropna().values
        for c in PRIMARY_CLASSES
    }
    Rs = np.empty(n_boot)
    for i in range(n_boot):
        meds = {}
        for c, vals in by_class.items():
            if len(vals) == 0:
                meds[c] = np.nan
                continue
            sample = rng.choice(vals, size=len(vals), replace=True)
            meds[c] = float(np.median(sample))
        born_m = meds['born']
        if not np.isfinite(born_m) or born_m <= 0:
            Rs[i] = np.nan
            continue
        others = [meds[c] for c in PRIMARY_CLASSES if c != 'born' and np.isfinite(meds[c])]
        Rs[i] = min(others) / born_m if others else np.nan
    Rs = Rs[np.isfinite(Rs)]
    return float(np.percentile(Rs, 2.5)), float(np.percentile(Rs, 97.5))


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_class_trajectories(spectral_df: pd.DataFrame, class_assignments: dict,
                            column: str, out_path: Path):
    pivot = spectral_df.pivot_table(
        index=['layer_idx', 'head_idx'], columns='checkpoint', values=column,
    )
    pivot = np.log(pivot.clip(lower=1e-12))
    colors = {'born': '#1f77b4', 'emergent': '#d62728',
              'growing': '#ff7f0e', 'never': '#999999'}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for cls in PRIMARY_CLASSES:
        members = [k for k, v in class_assignments.items() if v == cls]
        cls_data = pivot.reindex(members).dropna(how='all')
        if len(cls_data) == 0:
            continue
        med = cls_data.median(axis=0)
        q25 = cls_data.quantile(0.25, axis=0)
        q75 = cls_data.quantile(0.75, axis=0)
        ax.plot(med.index, med.values, color=colors[cls],
                label=f'{cls} (n={len(cls_data)})', lw=2, marker='o', markersize=5)
        ax.fill_between(med.index, q25.values, q75.values,
                        color=colors[cls], alpha=0.18)
    ax.set_xscale('log')
    ax.set_xlabel('Training step')
    ax.set_ylabel(rf'$\log\,\sigma_{{\mathrm{{{column.split("_")[0]}}}}}^{{\max}}$')
    ax.set_title(f'Per-class trajectory of {column} (median + IQR ribbon)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_pre_reg_seal() -> dict:
    """
    Return the cryptographic seal of the LOCKED pre-reg file.
    Primary: SHA-256 of file content. Supplementary: git commit SHA if available.
    The content hash is the authoritative pre-data seal; git SHA is convenience.
    """
    import hashlib
    locked_path = HERE / 'criticality_preregistration_v1.LOCKED.md'
    try:
        with open(locked_path, 'rb') as f:
            content_sha = hashlib.sha256(f.read()).hexdigest()
    except Exception as e:
        content_sha = f'READ_ERROR: {e}'
    try:
        git_sha = subprocess.check_output(
            ['git', 'log', '-1', '--pretty=%H', '--',
             'paper/analyses/criticality_preregistration_v1.LOCKED.md'],
            cwd=ROOT.parent, text=True, stderr=subprocess.DEVNULL,
        ).strip() or 'NOT_COMMITTED'
    except Exception:
        git_sha = 'GIT_UNAVAILABLE'
    return {
        'locked_file': str(locked_path.relative_to(ROOT.parent)),
        'content_sha256': content_sha,
        'git_commit_sha': git_sha,
    }


def get_revision_shas() -> dict:
    """Pin HF revision SHAs at runtime (Rule 6 baking)."""
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        return {f'step{s}': api.model_info(MODEL_NAME, revision=f'step{s}').sha
                for s in CHECKPOINTS}
    except Exception as e:
        return {'error': str(e)}


def main():
    t_start = time.time()

    print('=== Criticality Phase 1: per-checkpoint spectral computation ===', flush=True)
    spectral_df = compute_per_checkpoint_spectral()
    out_parquet = DATA / 'criticality_phase1_spectral_8ckpt.parquet'
    spectral_df.to_parquet(out_parquet, index=False)
    print(f'wrote {out_parquet}  ({len(spectral_df)} rows)', flush=True)

    print('\n=== Class assignment ===', flush=True)
    classes = assign_classes_from_ablations()
    counts = {c: sum(1 for v in classes.values() if v == c) for c in PRIMARY_CLASSES}
    transient_count = 144 - sum(counts.values())
    print(f'  {counts},  transient (descriptive): {transient_count}', flush=True)

    print('\n=== Per-head trajectory variance and decision statistic R ===', flush=True)
    tv_OV = per_head_tv(spectral_df, 'sigma_OV_max')
    tv_QK = per_head_tv(spectral_df, 'sigma_QK_max')

    R_OV, medians_OV = decision_R(tv_OV, classes)
    R_QK, medians_QK = decision_R(tv_QK, classes)

    print(f'  σ_OV_max:  per-class median TV = {medians_OV}', flush=True)
    print(f'  σ_OV_max:  R = {R_OV:.3f}', flush=True)
    print(f'  σ_QK_max:  per-class median TV = {medians_QK}', flush=True)
    print(f'  σ_QK_max:  R = {R_QK:.3f}', flush=True)

    print('\n=== Bootstrap 95% CI on R (n_boot=10k) ===', flush=True)
    ci_OV = bootstrap_R_ci(tv_OV, classes)
    ci_QK = bootstrap_R_ci(tv_QK, classes)
    print(f'  σ_OV_max:  95% CI = [{ci_OV[0]:.3f}, {ci_OV[1]:.3f}]', flush=True)
    print(f'  σ_QK_max:  95% CI = [{ci_QK[0]:.3f}, {ci_QK[1]:.3f}]', flush=True)

    verdict_OV = ('PASS' if (R_OV > R_THRESHOLD and ci_OV[0] > R_CI_LOWER_THRESHOLD)
                  else 'FAIL')
    verdict_QK = ('PASS' if (R_QK > R_THRESHOLD and ci_QK[0] > R_CI_LOWER_THRESHOLD)
                  else 'FAIL')

    print(f'\n=== VERDICT (primary OV): {verdict_OV} ===', flush=True)
    print(f'=== VERDICT (secondary QK, descriptive): {verdict_QK} ===', flush=True)

    plot_class_trajectories(spectral_df, classes, 'sigma_OV_max',
                            FIGS / 'criticality_phase1_class_trajectories.pdf')
    plot_class_trajectories(spectral_df, classes, 'sigma_QK_max',
                            FIGS / 'criticality_phase1_class_trajectories_QK.pdf')

    verdict = {
        'preregistration_seal': get_pre_reg_seal(),
        'model': MODEL_NAME,
        'checkpoint_revisions': get_revision_shas(),
        'n_checkpoints': len(CHECKPOINTS),
        'class_counts': {**counts, 'transient': transient_count},
        'thresholds_locked': {'R': R_THRESHOLD, 'R_ci_lower': R_CI_LOWER_THRESHOLD},
        'primary_OV': {
            'tv_median_by_class': medians_OV,
            'R': R_OV,
            'R_ci95': list(ci_OV),
            'verdict': verdict_OV,
        },
        'secondary_QK': {
            'tv_median_by_class': medians_QK,
            'R': R_QK,
            'R_ci95': list(ci_QK),
            'verdict': verdict_QK,
        },
        'compute_seconds': time.time() - t_start,
    }
    out_json = HERE / 'criticality_phase1_verdict.json'
    with open(out_json, 'w') as f:
        json.dump(verdict, f, indent=2)
    print(f'\nwrote {out_json}', flush=True)


if __name__ == '__main__':
    main()
