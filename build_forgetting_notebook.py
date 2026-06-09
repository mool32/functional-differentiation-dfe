"""Emit `forgetting_phase01_colab.ipynb` — Phase 0/1 of the locked forgetting pre-reg
(forgetting_prereg_v1.md, SHA d282f228). Self-contained Colab/A100 notebook:

  Phase 0  : witness theta_pre task-A baseline reproduces the locked 2.8918.
  Build B  : stream Russian Wikipedia, tokenize, pack (fixed seed/shape, saved to Drive).
  Pilot    : FT seed-0 to a budget, log task-A forgetting curve, FLOOR GATE (>2*SE),
             auto-pick N by a pre-locked AGGREGATE rule (first step with ppl rise >= +25%;
             aggregate-only, does not peek at per-head/class structure).
  Phase 1  : for 3 seeds, FT theta_pre -> theta_ft(N) on Russian; record forgetting +
             task-B gain; then restoration-attribution sweep over ALL 384 heads
             A_h = L_A(theta_ft) - L_A(theta_ft with head h's OUTPUT-DENSE cols <- theta_pre);
             DV-VALIDITY GATE: sum_h A_h / total_forgetting >= 0.30.
  Out      : forgetting_Ah_by_head_seed.csv + forgetting_summary.json on Drive.
             H1 stats (init-effect + matched emergent-vs-growing) computed locally afterward.

FT regime (Teo-approved 2026-06-09): AdamW lr=2e-5 cosine 10% warmup, FT seq 1024 x batch 8,
fp32+TF32, 3 data-order seeds. task-A eval = locked validation_tokens.pt (wikitext 25x4x2048).
"""
import json, os

DRIVE = "/content/drive/MyDrive/DFE_research/data/main_pilot"

def md(s):   return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}

cells = []

cells.append(md(
"""# Forgetting Phase 0/1 — Pythia-410m, locked pre-reg v1 (SHA d282f228)

Does developmental trajectory predict fine-tuning fragility? This notebook produces the
restoration-attribution DV per head per seed. Runtime A100 ~2-4h.
Needs on Drive: `MyDrive/DFE_research/data/main_pilot/{validation_tokens.pt, all_ablations.csv, head_classes_384.csv}`.
"""))

cells.append(code(
"""from google.colab import drive
drive.mount('/content/drive')
!pip -q install -U transformers datasets"""))

cells.append(code(
f"""import os, time, json, csv, hashlib, math, warnings
warnings.filterwarnings('ignore')
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

DRIVE       = "{DRIVE}"
TOKENS_PATH = os.path.join(DRIVE, 'validation_tokens.pt')        # locked task-A eval corpus
CLASS_CSV   = os.path.join(DRIVE, 'head_classes_384.csv')
RU_POOL     = os.path.join(DRIVE, 'ru_wiki_pool.pt')             # cached task-B tokens
AH_CSV      = os.path.join(DRIVE, 'forgetting_Ah_by_head_seed.csv')
SUMMARY     = os.path.join(DRIVE, 'forgetting_summary.json')

MODEL_NAME, THETA_PRE = 'EleutherAI/pythia-410m-deduped', 143000
N_LAYERS, N_HEADS, HEAD_DIM = 24, 16, 64

# FT regime (LOCKED, Teo 2026-06-09)
LR, WARMUP_FRAC = 2e-5, 0.10
FT_SEQ, FT_BATCH = 1024, 8
SEEDS = [1, 2, 3]                 # data-order seeds for the analysis
PILOT_SEED, PILOT_BUDGET = 0, 400 # separate seed for N-selection, not an analysis seed
PILOT_LOG_EVERY = 50
N_PPL_RISE_TARGET = 0.25          # N = first logged step with task-A ppl rise >= +25% (aggregate rule)
DV_VALIDITY_MIN = 0.30            # sum A_h / total_forgetting must be >= this
EVAL_BS = 20                      # A100: batch task-A eval (mean CE batch-invariant for equal-len seqs)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
print('device', device, torch.cuda.get_device_name() if device=='cuda' else '')
def log(m): print(f'[{{time.strftime("%H:%M:%S")}}] {{m}}', flush=True)
def th(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
tok = AutoTokenizer.from_pretrained(MODEL_NAME)"""))

cells.append(code(
"""# task-A eval (locked corpus) + batched evaluator (A100)
taskA = torch.load(TOKENS_PATH, weights_only=True).reshape(-1, 2048)   # (100, 2048)
print('task-A eval tokens', tuple(taskA.shape))

@torch.no_grad()
def eval_loss(model, seqs, bs=EVAL_BS):
    model.eval(); tot, n = 0.0, 0
    for i in range(0, seqs.shape[0], bs):
        ids = seqs[i:i+bs].to(device)
        tot += model(input_ids=ids, labels=ids).loss.item() * ids.shape[0]
        n += ids.shape[0]
    return tot / n

def load_pre():
    m = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=f'step{THETA_PRE}', dtype=torch.float32).to(device)
    m.eval(); return m"""))

cells.append(code(
"""# PHASE 0 witness: theta_pre reproduces locked task-A baseline 2.8918
m0 = load_pre()
La_pre = eval_loss(m0, taskA)
print(f'theta_pre task-A loss = {La_pre:.6f}  (locked baseline 2.891820, diff {abs(La_pre-2.891820):.2e})')
assert abs(La_pre - 2.891820) < 5e-3, 'task-A baseline mismatch -> wrong tokens/model'
# snapshot theta_pre output-dense weights (for restoration-attribution)
PRE_DENSE = [m0.gpt_neox.layers[L].attention.dense.weight.data.clone() for L in range(N_LAYERS)]
del m0
if device=='cuda': torch.cuda.empty_cache()
print('theta_pre dense snapshot taken; Phase-0 witness PASS')"""))

cells.append(code(
"""# BUILD task-B: Russian Wikipedia -> tokenized 1024-chunks (cached, fixed)
if os.path.exists(RU_POOL):
    ru = torch.load(RU_POOL, weights_only=True)
    log(f'loaded cached ru pool {tuple(ru.shape)}')
else:
    from datasets import load_dataset
    log('streaming Russian Wikipedia (wikimedia/wikipedia 20231101.ru)...')
    ds = load_dataset('wikimedia/wikipedia', '20231101.ru', split='train', streaming=True)
    NEED = (PILOT_BUDGET + 1200) * FT_BATCH * FT_SEQ + 60 * FT_SEQ   # train budget + held-out eval
    buf, tot = [], 0
    for ex in ds:
        t = ex.get('text', '')
        if len(t.strip()) < 200: continue
        ii = tok(t, return_tensors='pt', truncation=False)['input_ids'].squeeze()
        if ii.dim() == 0: continue
        buf.append(ii); tot += ii.numel()
        if tot >= NEED * 1.05: break
    ru = torch.cat(buf)[:(NEED // FT_SEQ) * FT_SEQ].reshape(-1, FT_SEQ)
    torch.save(ru, RU_POOL)
    log(f'tokenized ru pool {tuple(ru.shape)} = {ru.numel():,} tokens, cached')
# fixed held-out task-B eval (last 50 chunks), rest is the FT train pool
ruB_eval = ru[-50:]
ru_train = ru[:-50]
print('ru_train', tuple(ru_train.shape), '| ru_eval', tuple(ruB_eval.shape))"""))

cells.append(code(
"""def finetune(seed, n_steps, log_curve=False):
    torch.manual_seed(seed); np.random.seed(seed)
    m = load_pre(); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_FRAC*n_steps), n_steps)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(ru_train.shape[0] // FT_BATCH, generator=g)
    curve, step = [], 0
    while step < n_steps:
        for bi in order.tolist():
            ids = ru_train[bi*FT_BATCH:(bi+1)*FT_BATCH].to(device)
            loss = m(input_ids=ids, labels=ids).loss
            loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if log_curve and step % PILOT_LOG_EVERY == 0:
                La = eval_loss(m, taskA); m.train()
                curve.append((step, La, math.exp(La)))
                log(f'  step {step}: task-A loss {La:.4f} ppl {math.exp(La):.2f} '
                    f'(rise {math.exp(La)/math.exp(La_pre)-1:+.1%})')
            if step >= n_steps: break
    m.eval()
    return m, curve

# PILOT: forgetting curve on PILOT_SEED, floor gate, auto-pick N
_mp = load_pre(); _cl = [eval_loss(_mp, taskA[i:i+EVAL_BS]) for i in range(0, 100, EVAL_BS)]
del _mp
if device=='cuda': torch.cuda.empty_cache()
se_pre = float(np.std(_cl) / np.sqrt(len(_cl)))
log(f'task-A baseline SE ~ {se_pre:.5f} (floor gate = task-A loss rise must exceed 2*SE)')
_, curve = finetune(PILOT_SEED, PILOT_BUDGET, log_curve=True)
ppl_pre = math.exp(La_pre)
floor_ok = any((La - La_pre) > 2*se_pre for _, La, _ in curve)
N = next((s for s, La, p in curve if p/ppl_pre - 1 >= N_PPL_RISE_TARGET), PILOT_BUDGET)
print(f'\\nFLOOR GATE: {"PASS" if floor_ok else "FAIL -> escalate task B (zh/ar/synthetic)"}')
print(f'AUTO-PICKED N = {N} steps (first with task-A ppl rise >= {N_PPL_RISE_TARGET:.0%}; else budget)')
print('Set N_OVERRIDE below if you want to pin a different N before Phase 1.')
del _
if device=='cuda': torch.cuda.empty_cache()"""))

cells.append(code(
"""# PHASE 1: 3 seeds x [FT to N] + [restoration-attribution sweep over 384 heads]
N_OVERRIDE = None
N_use = N_OVERRIDE or N
assert floor_ok, 'floor gate failed; switch task B before running Phase 1'

fields = ['seed','layer','head','A_h','La_ft','La_restore']
if not os.path.exists(AH_CSV):
    with open(AH_CSV,'w',newline='') as f: csv.writer(f).writerow(fields)
summary = {'N': int(N_use), 'La_pre': La_pre, 'floor_se': se_pre, 'seeds': {}}

for seed in SEEDS:
    log(f'=== seed {seed}: FT to N={N_use} ===')
    m, _ = finetune(seed, N_use)
    La_ft = eval_loss(m, taskA)
    Lb_pre = eval_loss(load_pre(), ruB_eval); Lb_ft = eval_loss(m, ruB_eval)
    total_forget = La_ft - La_pre
    log(f'seed {seed}: task-A {La_pre:.4f}->{La_ft:.4f} (forget {total_forget:+.4f}) | '
        f'task-B {Lb_pre:.4f}->{Lb_ft:.4f} (gain {Lb_pre-Lb_ft:+.4f})')
    # SHA-verify restore primitive on (5,6)
    w = m.gpt_neox.layers[5].attention.dense.weight
    hb = th(w.data); sv = w.data[:,6*HEAD_DIM:7*HEAD_DIM].clone()
    w.data[:,6*HEAD_DIM:7*HEAD_DIM] = PRE_DENSE[5][:,6*HEAD_DIM:7*HEAD_DIM]; hc = th(w.data)
    w.data[:,6*HEAD_DIM:7*HEAD_DIM] = sv; ha = th(w.data)
    log(f'  SHA restore ok: before==after {hb==ha}, changed {hb!=hc}')
    # sweep all 384 heads
    sumA, t0 = 0.0, time.time()
    for L in range(N_LAYERS):
        for H in range(N_HEADS):
            s, e = H*HEAD_DIM, (H+1)*HEAD_DIM
            w = m.gpt_neox.layers[L].attention.dense.weight
            saved = w.data[:, s:e].clone()
            w.data[:, s:e] = PRE_DENSE[L][:, s:e]          # restore theta_pre columns
            La_r = eval_loss(m, taskA)
            w.data[:, s:e] = saved                          # restore theta_ft
            A_h = La_ft - La_r
            sumA += A_h
            with open(AH_CSV,'a',newline='') as f:
                csv.writer(f).writerow([seed, L, H, A_h, La_ft, La_r])
        if L % 6 == 5: log(f'  seed {seed} swept through layer {L} ({time.time()-t0:.0f}s)')
    dv = sumA / total_forget if total_forget != 0 else float('nan')
    log(f'seed {seed}: sum_A_h={sumA:.4f}  total_forget={total_forget:.4f}  DV-ratio={dv:.3f} '
        f'({"PASS" if dv>=DV_VALIDITY_MIN else "DV-LIMITED -> H3 primary"})')
    summary['seeds'][str(seed)] = {'La_ft':La_ft,'total_forget':total_forget,'Lb_pre':Lb_pre,
                                   'Lb_ft':Lb_ft,'sum_A_h':sumA,'dv_ratio':dv}
    del m
    if device=='cuda': torch.cuda.empty_cache()

json.dump(summary, open(SUMMARY,'w'), indent=2)
dvs = [v['dv_ratio'] for v in summary['seeds'].values()]
print(f'\\nDONE. DV-ratios per seed: {[round(x,3) for x in dvs]} '
      f'(median {np.median(dvs):.3f}; gate {DV_VALIDITY_MIN})')
print(f'-> {AH_CSV}\\n-> {SUMMARY}')"""))

cells.append(md(
"""## Next
Download `forgetting_Ah_by_head_seed.csv` + `forgetting_summary.json` and hand back.
H1 computed locally: (a) continuous init-effect — A_h ~ rcs(layer,3)+log|Δ|_final+log|Δ|_init
on critical heads; (b) confound-immune matched emergent-vs-growing (van Elteren, stratified by
layer-band × final-importance-decile). DV-ratio gate decides H1 vs H3-primary."""))

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forgetting_phase01_colab.ipynb')
with open(out, 'w') as f: json.dump(nb, f, indent=1)
print('wrote', out, '|', len(cells), 'cells')
