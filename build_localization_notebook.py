"""Emit `forgetting_localization_colab.ipynb` — EXPLORATORY type-decomposition of
fine-tuning forgetting by WEIGHT-GROUP (coverage, not granularity). NOT a hypothesis
test, NO locked pre-reg: a bare "where does forgetting live" measurement.

Phase-1 verdict was H1 INCONCLUSIVE-BY-DV: single-head attention.dense restoration
recovered only ~4% of forgetting. That DV was limited in COVERAGE (only attention-output)
as well as granularity. This notebook reverts whole disjoint weight-TYPE groups of theta_ft
back to theta_pre and measures task-A recovery, partitioning ALL params:
  {embeddings, layernorm, QKV, attention-output, MLP}  + full-revert sanity.
Sum of the five vs total forgetting = additivity-BY-TYPE check.

Reads three clean outcomes:
  - attention (QKV/output) carries a meaningful share -> per-layer-within-attention follow-up
    is justified, developmental question revives at layer level.
  - forgetting lives in MLP/embeddings -> head-class->forgetting is dead cleanly (not an
    attention phenomenon). Close per (B).
  - sum does not reconstruct total at the type level -> forgetting is DELOCALIZED across
    weight types (super-additive) -> strong conceptual result: discrete DFE/importance
    modularity does NOT transfer to plasticity modularity (bridges epistasis repo).

Needs theta_ft, which Phase-1 did NOT persist -> ONE deterministic re-FT (seed 1 to N from
summary.json), the cheap part. No 384-head sweep.
"""
import json, os
DRIVE = "/content/drive/MyDrive/DFE_research/data/main_pilot"

def md(s):   return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}
cells = []

cells.append(md(
"""# Forgetting localization — type-decomposition (EXPLORATORY, no pre-reg)

Reverts whole weight-TYPE groups of theta_ft back to theta_pre and measures task-A recovery.
Answers "where (by weight type) does the forgetting live" before any further design.
Needs on Drive: `validation_tokens.pt`, `ru_wiki_pool.pt`, `forgetting_summary.json`. Runtime ~1h (one re-FT + ~6 evals)."""))

cells.append(code(
"""from google.colab import drive
drive.mount('/content/drive')
!pip -q install -U transformers"""))

cells.append(code(
f"""import os, time, json, math, warnings
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # reduce fragmentation
warnings.filterwarnings('ignore')
import numpy as np, torch
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

DRIVE       = "{DRIVE}"
TOKENS_PATH = os.path.join(DRIVE, 'validation_tokens.pt')
RU_POOL     = os.path.join(DRIVE, 'ru_wiki_pool.pt')
SUMMARY     = os.path.join(DRIVE, 'forgetting_summary.json')

MODEL_NAME, THETA_PRE = 'EleutherAI/pythia-410m-deduped', 143000
LR, WARMUP_FRAC, FT_SEQ, FT_BATCH = 2e-5, 0.10, 1024, 8
SEED = 1                                   # one deterministic re-FT for the diagnostic
EVAL_BS = 10                                # smaller for 22GB GPUs (loss is batch-invariant)
LA_PRE = 2.891820                          # locked task-A baseline

device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
print('device', device)
def log(m): print(f'[{{time.strftime("%H:%M:%S")}}] {{m}}', flush=True)

taskA = torch.load(TOKENS_PATH, weights_only=True).reshape(-1, 2048)
ru = torch.load(RU_POOL, weights_only=True); ru_train = ru[:-50]
N = int(json.load(open(SUMMARY))['N'])
La_ft_expected = json.load(open(SUMMARY))['seeds'][str(SEED)]['La_ft']
log(f'N={{N}} (from summary); expected seed-{{SEED}} La_ft={{La_ft_expected:.5f}}; ru_train {{tuple(ru_train.shape)}}')"""))

cells.append(code(
"""@torch.no_grad()
def eval_loss(model, seqs, bs=EVAL_BS):
    model.eval(); tot, n = 0.0, 0
    for i in range(0, seqs.shape[0], bs):
        ids = seqs[i:i+bs].to(device)
        tot += model(input_ids=ids, labels=ids).loss.item()*ids.shape[0]; n += ids.shape[0]
    return tot/n

def load_pre():
    m = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=f'step{THETA_PRE}', dtype=torch.float32).to(device)
    m.eval(); return m

def finetune(seed, n_steps):
    torch.manual_seed(seed); np.random.seed(seed)
    m = load_pre(); m.train()
    m.gradient_checkpointing_enable(); m.config.use_cache = False   # fits 22GB; theta_ft unchanged (grads identical)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_FRAC*n_steps), n_steps)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(ru_train.shape[0]//FT_BATCH, generator=g)
    step = 0
    while step < n_steps:
        for bi in order.tolist():
            ids = ru_train[bi*FT_BATCH:(bi+1)*FT_BATCH].to(device)
            loss = m(input_ids=ids, labels=ids).loss
            loss.backward(); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step >= n_steps: break
    m.eval(); return m"""))

cells.append(code(
"""# Re-FT seed 1 to N -> theta_ft (deterministic up to CUDA atomics); witness vs summary
log('re-FT seed 1 ...')
ft = finetune(SEED, N)
if device=='cuda': torch.cuda.empty_cache()   # free optimizer states before eval/revert
La_ft = eval_loss(ft, taskA)
total_forget = La_ft - LA_PRE
log(f'theta_ft task-A loss {La_ft:.5f} (expected {La_ft_expected:.5f}, diff {abs(La_ft-La_ft_expected):.2e}); '
    f'total_forget {total_forget:+.5f}')
# snapshot theta_pre params for reverting
pre = load_pre(); PRE = {k: v.detach().clone() for k, v in pre.state_dict().items()}
del pre
if device=='cuda': torch.cuda.empty_cache()"""))

cells.append(code(
"""# Disjoint weight-TYPE partition (covers ALL trainable params)
def grp(name):
    n = name.lower()
    if 'embed_in' in n or 'embed_out' in n: return 'embeddings'
    if 'layernorm' in n or 'layer_norm' in n: return 'layernorm'   # GPTNeoX: input_layernorm + final_layer_norm
    if 'attention.query_key_value' in n:    return 'QKV'
    if 'attention.dense' in n:              return 'attn_output'
    if 'mlp.' in n:                          return 'MLP'
    return 'OTHER'
# verify partition is exhaustive + count params per group
from collections import defaultdict
gc = defaultdict(int)
for k, p in ft.named_parameters(): gc[grp(k)] += p.numel()
assert gc.get('OTHER', 0) == 0, f'unpartitioned params: {dict(gc)}'
print('param counts by group:', {g: f'{v/1e6:.1f}M' for g, v in sorted(gc.items(), key=lambda x:-x[1])})

@torch.no_grad()
def revert_group(model, g):
    saved = {}
    for k, p in model.named_parameters():
        if grp(k) == g:
            saved[k] = p.data.clone(); p.data.copy_(PRE[k])
    L = eval_loss(model, taskA)
    for k, p in model.named_parameters():
        if k in saved: p.data.copy_(saved[k])
    return L

print('\\n=== TYPE-DECOMPOSITION of forgetting (revert group -> theta_pre, measure task-A recovery) ===')
rows, sumR = [], 0.0
for g in ['embeddings','layernorm','QKV','attn_output','MLP']:
    La_rev = revert_group(ft, g)
    R = La_ft - La_rev; sumR += R
    rows.append((g, R, R/total_forget))
    print(f'  revert {g:12s}: task-A {La_ft:.4f}->{La_rev:.4f}  recovery R={R:+.5f}  ({R/total_forget:+.0%} of forgetting)')

# full-revert sanity (all params -> theta_pre): should recover ~100%
@torch.no_grad()
def revert_all(model):
    saved={k:p.data.clone() for k,p in model.named_parameters()}
    for k,p in model.named_parameters(): p.data.copy_(PRE[k])
    L=eval_loss(model, taskA)
    for k,p in model.named_parameters(): p.data.copy_(saved[k])
    return L
La_full = revert_all(ft)
print(f'\\n  full-revert sanity: task-A -> {La_full:.4f} (=theta_pre {LA_PRE:.4f}? recovers {(La_ft-La_full)/total_forget:.0%})')
print(f'\\n  SUM of 5 group recoveries = {sumR:+.5f}  vs total_forget {total_forget:+.5f}  '
      f'=> additivity-by-type ratio = {sumR/total_forget:.2f}')
print('\\n  READ: ratio~1 => forgetting attributable to weight TYPES additively;'
      '\\n        ratio<<1 => DELOCALIZED across types (super-additive, conceptual result);'
      '\\n        which group dominates R => where forgetting lives.')"""))

cells.append(md(
"""## How to read (decide AFTER the five numbers — no pre-reg yet)
- **attn_output / QKV carry a meaningful share** → per-layer-within-attention follow-up justified;
  developmental (class) question revives at the layer level. Then write a locked pre-reg.
- **MLP / embeddings dominate** → forgetting is not an attention phenomenon → close head-class→forgetting
  cleanly (B); do not chase a <10% attention residual (that would be rescue behavior).
- **sum << total (low additivity ratio)** → forgetting is DELOCALIZED across weight types →
  conceptual result: discrete DFE/importance modularity does not transfer to plasticity modularity
  (bridges the epistasis repo's 78% synthetic-lethal regime). Strong positive, publishable.

Send back the five numbers + additivity ratio."""))

nb = {"cells": cells, "metadata": {"kernelspec": {"name":"python3","display_name":"Python 3"},
      "accelerator":"GPU","colab":{"provenance":[]}}, "nbformat":4, "nbformat_minor":0}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'forgetting_localization_colab.ipynb')
with open(out,'w') as f: json.dump(nb, f, indent=1)
print('wrote', out, '|', len(cells), 'cells')
