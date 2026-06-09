"""Extend the Paper-2 head taxonomy from the strided 144 (heads {0,3,6,9,12,15})
to ALL 384 heads of Pythia-410m-deduped, by re-running the IDENTICAL
output-zeroing ablation on the 240 missing heads at the two checkpoints the
classification rule uses (init=512, final=143000).

Methodology is frozen to reproduce `main_pilot_colab.ipynb` exactly:
  - eval corpus  : reuse the saved token tensor (wikitext-103 train, 25x4x2048,
                   seed 42) -> data/colab_main_pilot/validation_tokens.pt
  - primitive    : output-zeroing of attention.dense.weight[:, h*64:(h+1)*64]
  - delta        : -(loss - baseline) / abs(baseline)   (classification uses |delta|)
  - dtype        : float32
  - rule         : per_class_dfe.classify_heads, CRIT=5e-4, BORN_LOW=1e-4,
                   init = first ckpt (512), final = last ckpt (143000)

WITNESS GATE (run first): recompute delta for a spread of EXISTING heads that
are already in all_ablations.csv; the local (MPS/CPU fp32) result must
reproduce the stored (Colab CUDA-TF32) delta within tolerance, else the |delta|
for new heads would not be comparable.

Usage:
  python reclassify_384_scan.py witness            # validate harness vs stored
  python reclassify_384_scan.py full               # scan 240 missing heads
"""
import os, sys, time, csv, hashlib, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # .../paper
RESEARCH_ROOT = os.path.dirname(ROOT)             # .../DFE research
TOKENS_PATH = os.path.join(RESEARCH_ROOT, 'data', 'colab_main_pilot', 'validation_tokens.pt')
ALL_ABL = os.path.join(ROOT, 'data', 'all_ablations.csv')
OUT_CSV = os.path.join(ROOT, 'data', 'extended_384_missing240.csv')

MODEL_NAME = 'EleutherAI/pythia-410m-deduped'
N_LAYERS, N_HEADS = 24, 16
STRIDED = [0, 3, 6, 9, 12, 15]                    # the original 144
MISSING = [h for h in range(N_HEADS) if h not in STRIDED]  # the 240 to add (10/layer)
INIT_CKPT, FINAL_CKPT = 512, 143000

DEVICE = ('mps' if torch.backends.mps.is_available()
          else 'cuda' if torch.cuda.is_available() else 'cpu')


def log(m): print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


@torch.no_grad()
def evaluate_loss(model, batches):
    # Per-sequence to bound MPS memory; all sequences are 2048 tokens (equal
    # length, no padding) so the mean over 100 sequence-losses is bit-for-bit
    # the same average as the original (25 batches x mean-over-4) up to float
    # associativity. Peak logits tensor is (1, 2048, vocab) instead of (4, ...).
    seqs = batches.reshape(-1, batches.shape[-1])      # (100, 2048)
    total = 0.0
    for i in range(seqs.shape[0]):
        ids = seqs[i:i + 1].to(DEVICE)
        total += model(input_ids=ids, labels=ids).loss.item()
        if DEVICE == 'mps' and i % 25 == 24:
            torch.mps.empty_cache()
    return total / seqs.shape[0]


def load_model(step):
    m = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=f'step{step}',
                                             dtype=torch.float32).to(DEVICE)
    m.eval()
    return m


def ablate_head(model, layer, head):
    hd = model.config.hidden_size // model.config.num_attention_heads
    s, e = head * hd, (head + 1) * hd
    w = model.gpt_neox.layers[layer].attention.dense.weight
    saved = w.data.clone()
    w.data[:, s:e] = 0
    return (layer, saved)


def restore(model, handle):
    layer, saved = handle
    model.gpt_neox.layers[layer].attention.dense.weight.data.copy_(saved)


def delta_of(model, baseline, layer, head):
    h = ablate_head(model, layer, head)
    loss = evaluate_loss(model, model_tokens)
    restore(model, h)
    return -(loss - baseline) / abs(baseline), loss


# ---------------------------------------------------------------------------
model_tokens = torch.load(TOKENS_PATH, weights_only=True)
log(f'device={DEVICE}  tokens={tuple(model_tokens.shape)}')


def witness():
    """Recompute a spread of existing heads at FINAL ckpt; compare to stored."""
    abl = pd.read_csv(ALL_ABL)
    h = abl[(abl.perturbation_type == 'head') & (abl.checkpoint == FINAL_CKPT)].copy()
    h['absd'] = h.delta.abs()
    h = h.sort_values('absd', ascending=False)
    # spread across magnitude: top 3, middle 3, bottom 2
    pick = pd.concat([h.head(3), h.iloc[len(h)//2 - 1: len(h)//2 + 2], h.tail(2)])
    pick = pick.drop_duplicates(['layer_idx', 'head_idx'])
    log(f'witness on {len(pick)} existing heads @ step{FINAL_CKPT}')

    model = load_model(FINAL_CKPT)
    baseline = evaluate_loss(model, model_tokens)
    log(f'baseline_loss(local) = {baseline:.6f}   stored baseline = {pick.baseline_loss.iloc[0]:.6f}')
    # bitwise save/restore sanity
    w = model.gpt_neox.layers[5].attention.dense.weight
    hb = tensor_hash(w.data); hh = ablate_head(model, 5, 6); ha = tensor_hash(w.data)
    restore(model, hh); hr = tensor_hash(w.data)
    log(f'SHA save/restore: before==after {hb == hr}  changed_on_ablate {hb != ha}')

    rows = []
    for r in pick.itertuples():
        t0 = time.time()
        d_new, loss_new = delta_of(model, baseline, int(r.layer_idx), int(r.head_idx))
        dt = time.time() - t0
        rows.append((int(r.layer_idx), int(r.head_idx), r.delta, d_new, abs(d_new - r.delta), dt))
        log(f'  L{int(r.layer_idx):2d}H{int(r.head_idx):2d}  stored={r.delta:+.6f}  '
            f'local={d_new:+.6f}  |diff|={abs(d_new-r.delta):.2e}  ({dt:.1f}s/eval)')
    df = pd.DataFrame(rows, columns=['layer', 'head', 'stored', 'local', 'absdiff', 'sec_per_eval'])
    print('\n=== WITNESS SUMMARY ===')
    print(f'max |diff|           : {df.absdiff.max():.3e}')
    print(f'median |diff|        : {df.absdiff.median():.3e}')
    print(f'Pearson(stored,local): {df[["stored","local"]].corr().iloc[0,1]:.6f}')
    print(f'mean sec/eval        : {df.sec_per_eval.mean():.1f}s  '
          f'-> full 240x2 ~= {df.sec_per_eval.mean()*482/3600:.1f} h')
    tol = 2e-3
    ok = df.absdiff.max() < tol
    print(f'VERDICT: {"PASS" if ok else "FAIL"} (tol max|diff| < {tol})')
    return ok


def full():
    done = set()
    if os.path.exists(OUT_CSV):
        d = pd.read_csv(OUT_CSV)
        done = {(int(a), int(b), int(c)) for a, b, c in
                zip(d.checkpoint, d.layer_idx, d.head_idx)}
        log(f'resuming: {len(done)} rows already done')
    fields = ['checkpoint', 'perturbation_type', 'subtype', 'layer_idx', 'head_idx',
              'seed', 'baseline_loss', 'perturbed_loss', 'delta', 'elapsed_sec']
    for step in (INIT_CKPT, FINAL_CKPT):
        todo = [(L, H) for L in range(N_LAYERS) for H in MISSING
                if (step, L, H) not in done]
        if not todo:
            log(f'step{step}: done'); continue
        log(f'step{step}: {len(todo)} heads to scan')
        model = load_model(step)
        baseline = evaluate_loss(model, model_tokens)
        log(f'step{step} baseline_loss = {baseline:.6f}')
        for k, (L, H) in enumerate(todo, 1):
            t0 = time.time()
            d, loss = delta_of(model, baseline, L, H)
            with open(OUT_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if f.tell() == 0:
                    w.writeheader()
                w.writerow({'checkpoint': step, 'perturbation_type': 'head',
                            'subtype': 'output_zeroing', 'layer_idx': L, 'head_idx': H,
                            'seed': -1, 'baseline_loss': baseline, 'perturbed_loss': loss,
                            'delta': d, 'elapsed_sec': time.time() - t0})
            if k % 20 == 0:
                log(f'  step{step} [{k}/{len(todo)}]')
        del model
        if DEVICE == 'mps':
            torch.mps.empty_cache()
    log('FULL SCAN COMPLETE')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'witness'
    if mode == 'witness':
        witness()
    elif mode == 'full':
        full()
    else:
        print('usage: reclassify_384_scan.py [witness|full]')
