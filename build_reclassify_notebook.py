"""Emit `reclassify_384_colab.ipynb` — a self-contained Colab notebook that
extends the Paper-2 head taxonomy from the strided 144 to all 384 heads of
Pythia-410m-deduped, by re-running the IDENTICAL output-zeroing ablation on the
240 missing heads at the two checkpoints the classification rule uses
(init=512, final=143000).

Faithful to main_pilot_colab.ipynb: same eval corpus (wikitext-103 train,
25x4x2048, seed 42; reused bitwise from Drive), same primitive
(attention.dense[:, h*64:(h+1)*64] = 0), same delta = -(loss-baseline)/|baseline|,
float32 + TF32. Locally witness-validated 2026-06-09: baseline reproduced to
2.891823 vs 2.891820 stored; L8H9 delta diff 2.4e-5.
"""
import json, os

DRIVE = "/content/drive/MyDrive/DFE_research/data/main_pilot"

def md(s):   return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}

cells = []

cells.append(md(
"""# Reclassify all 384 heads — Pythia-410m-deduped

Extends the Paper-2 taxonomy (strided 144 = heads {0,3,6,9,12,15}) to the **240
missing heads** (10/layer), so born/emergent/growing/never is defined for the
full head set. Same methodology as `main_pilot_colab.ipynb`, witness-gated.

Needs on Drive (from the original main pilot):
`MyDrive/DFE_research/data/main_pilot/validation_tokens.pt` and `all_ablations.csv`.
Runtime on A100 ~20 min.
"""))

cells.append(code(
"""from google.colab import drive
drive.mount('/content/drive')
!pip -q install -U transformers"""))

cells.append(code(
f"""import os, time, csv, hashlib, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRIVE        = "{DRIVE}"
TOKENS_PATH  = os.path.join(DRIVE, 'validation_tokens.pt')
ALL_ABL      = os.path.join(DRIVE, 'all_ablations.csv')
OUT_CSV      = os.path.join(DRIVE, 'extended_384_missing240.csv')

MODEL_NAME = 'EleutherAI/pythia-410m-deduped'
N_LAYERS, N_HEADS = 24, 16
STRIDED = [0, 3, 6, 9, 12, 15]
MISSING = [h for h in range(N_HEADS) if h not in STRIDED]   # 10/layer -> 240
INIT_CKPT, FINAL_CKPT = 512, 143000
EVAL_N_BATCHES, EVAL_BATCH_SIZE, EVAL_SEQ_LEN, SEED = 25, 4, 2048, 42

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print('device', device, torch.cuda.get_device_name() if device=='cuda' else '')

def log(m): print(f'[{{time.strftime("%H:%M:%S")}}] {{m}}', flush=True)
def tensor_hash(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]"""))

cells.append(code(
"""# Eval corpus: reuse the EXACT saved tokens (bitwise identical to all_ablations).
if os.path.exists(TOKENS_PATH):
    token_batches = torch.load(TOKENS_PATH, weights_only=True)
    log(f'loaded saved tokens {tuple(token_batches.shape)}')
else:
    log('saved tokens NOT on Drive -> re-tokenizing wikitext-103 train seed42')
    from datasets import load_dataset
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train', streaming=True)
    need = EVAL_N_BATCHES * EVAL_BATCH_SIZE * EVAL_SEQ_LEN
    buf = []
    for ex in ds:
        t = ex.get('text', '')
        if len(t.strip()) < 50: continue
        ii = tok(t, return_tensors='pt', truncation=False)['input_ids'].squeeze()
        if ii.dim() == 0: continue
        buf.append(ii)
        if sum(x.numel() for x in buf) >= need * 1.2: break
    token_batches = torch.cat(buf)[:need].reshape(EVAL_N_BATCHES, EVAL_BATCH_SIZE, EVAL_SEQ_LEN)
    torch.save(token_batches, TOKENS_PATH)
    log(f're-tokenized {tuple(token_batches.shape)} (verify baseline ~2.8918 below)')"""))

cells.append(code(
"""@torch.no_grad()
def evaluate_loss(model, batches):
    total = 0.0
    for i in range(batches.shape[0]):
        ids = batches[i].to(device)
        total += model(input_ids=ids, labels=ids).loss.item()
    return total / batches.shape[0]

def load_model(step):
    m = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=f'step{step}',
                                             dtype=torch.float32).to(device)
    m.eval(); return m

def ablate_head(model, layer, head):
    hd = model.config.hidden_size // model.config.num_attention_heads
    s, e = head*hd, (head+1)*hd
    w = model.gpt_neox.layers[layer].attention.dense.weight
    saved = w.data.clone(); w.data[:, s:e] = 0
    return (layer, saved)

def restore(model, h):
    layer, saved = h
    model.gpt_neox.layers[layer].attention.dense.weight.data.copy_(saved)

def delta_of(model, baseline, L, H):
    h = ablate_head(model, L, H)
    loss = evaluate_loss(model, token_batches)
    restore(model, h)
    return -(loss - baseline)/abs(baseline), loss"""))

cells.append(code(
"""# WITNESS GATE — recompute existing heads, must match all_ablations (baseline + per-head)
m = load_model(FINAL_CKPT)
base = evaluate_loss(m, token_batches)
abl = pd.read_csv(ALL_ABL)
h143 = abl[(abl.perturbation_type=='head') & (abl.checkpoint==FINAL_CKPT)].copy()
print(f'baseline local={base:.6f}  stored={h143.baseline_loss.iloc[0]:.6f}  '
      f'diff={abs(base-h143.baseline_loss.iloc[0]):.2e}')
hb=tensor_hash(m.gpt_neox.layers[5].attention.dense.weight.data)
hh=ablate_head(m,5,6); ha=tensor_hash(m.gpt_neox.layers[5].attention.dense.weight.data)
restore(m,hh); hr=tensor_hash(m.gpt_neox.layers[5].attention.dense.weight.data)
print('SHA save/restore ok', hb==hr and hb!=ha)
h143['absd']=h143.delta.abs(); pick=pd.concat([h143.nlargest(3,'absd'), h143.nsmallest(2,'absd')])
mx=0.0
for r in pick.itertuples():
    d,_=delta_of(m, base, int(r.layer_idx), int(r.head_idx))
    mx=max(mx, abs(d-r.delta))
    print(f'  L{int(r.layer_idx):2d}H{int(r.head_idx):2d} stored={r.delta:+.6f} local={d:+.6f} |diff|={abs(d-r.delta):.2e}')
print('WITNESS', 'PASS' if mx<2e-3 else 'FAIL', f'(max|diff|={mx:.2e})')
del m; torch.cuda.empty_cache()"""))

cells.append(code(
"""# FULL SCAN — 240 missing heads x {512, 143000}, resumable
done=set()
if os.path.exists(OUT_CSV):
    d=pd.read_csv(OUT_CSV); done={(int(a),int(b),int(c)) for a,b,c in zip(d.checkpoint,d.layer_idx,d.head_idx)}
    log(f'resume: {len(done)} done')
fields=['checkpoint','perturbation_type','subtype','layer_idx','head_idx','seed','baseline_loss','perturbed_loss','delta','elapsed_sec']
for step in (INIT_CKPT, FINAL_CKPT):
    todo=[(L,H) for L in range(N_LAYERS) for H in MISSING if (step,L,H) not in done]
    if not todo: log(f'step{step} done'); continue
    log(f'step{step}: {len(todo)} heads')
    model=load_model(step); base=evaluate_loss(model, token_batches)
    log(f'step{step} baseline={base:.6f}')
    for k,(L,H) in enumerate(todo,1):
        t0=time.time(); d,loss=delta_of(model, base, L, H)
        write_header=not os.path.exists(OUT_CSV)
        with open(OUT_CSV,'a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            if write_header: w.writeheader()
            w.writerow({'checkpoint':step,'perturbation_type':'head','subtype':'output_zeroing',
                        'layer_idx':L,'head_idx':H,'seed':-1,'baseline_loss':base,
                        'perturbed_loss':loss,'delta':d,'elapsed_sec':time.time()-t0})
        if k%40==0: log(f'  step{step} [{k}/{len(todo)}]')
    del model; torch.cuda.empty_cache()
log('DONE -> ' + OUT_CSV)"""))

cells.append(md(
"""## Next
Download `extended_384_missing240.csv` and hand it back. Merge with the strided
144 from `all_ablations.csv`, then apply `per_class_dfe.classify_heads`
(CRIT=5e-4, BORN_LOW=1e-4, init=512, final=143000) over all 384 -> full taxonomy,
then re-run the H3 head-set / epistasis-class join."""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reclassify_384_colab.ipynb')
with open(out, 'w') as f:
    json.dump(nb, f, indent=1)
print('wrote', out, '|', len(cells), 'cells')
