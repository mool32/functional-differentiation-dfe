"""Merge the new 240-head scan with the strided 144 -> classify ALL 384 heads
with the locked Paper-2 rule, then re-run the H3 head-set / epistasis-class join
on the full set. Compares before (144) vs after (384)."""
import os
import pandas as pd, numpy as np
from collections import Counter
pd.set_option('display.width', 200)

BASE = "/Users/teo/Desktop/research/DFE research"
NEW = "/Users/teo/Downloads/extended_384_missing240.csv"
ALL = f"{BASE}/paper/data/all_ablations.csv"
SINGLES = f"{BASE}/Epistasis/data/analysis/phase2b/singles_full.parquet"
PAIRS = f"{BASE}/Epistasis/data/analysis/tier1/tier1_pairs.parquet"
OUT = f"{BASE}/paper/data/head_classes_384.csv"

CRIT, BORN_LOW = 5e-4, 1e-4
INIT, FINAL = 512, 143000
STRIDED = [0, 3, 6, 9, 12, 15]

# ---- assemble full 384 x {512,143000} head deltas -------------------------
old = pd.read_csv(ALL)
old = old[(old.perturbation_type == 'head') & (old.checkpoint.isin([INIT, FINAL]))][
    ['checkpoint', 'layer_idx', 'head_idx', 'delta', 'baseline_loss']]
new = pd.read_csv(NEW)[['checkpoint', 'layer_idx', 'head_idx', 'delta', 'baseline_loss']]

# VALIDATION
b_old = old.groupby('checkpoint').baseline_loss.first()
b_new = new.groupby('checkpoint').baseline_loss.first()
print("=== VALIDATION: baselines old vs new ===")
for ck in (INIT, FINAL):
    print(f"  step{ck}: old={b_old[ck]:.6f}  new={b_new[ck]:.6f}  diff={abs(b_old[ck]-b_new[ck]):.2e}")
assert set(new.head_idx.unique()) == set(range(16)) - set(STRIDED), "new heads != missing set"
assert len(new) == 480 and len(old) == 288, f"row counts old={len(old)} new={len(new)}"
both = pd.concat([old, new], ignore_index=True)
assert both.groupby('checkpoint')[['layer_idx', 'head_idx']].apply(
    lambda x: x.drop_duplicates().shape[0]).tolist() == [384, 384], "not 384/ckpt"
print(f"  merged: {both.shape[0]} rows = 384 heads x 2 ckpts  [OK]")

# ---- classify all 384 (locked rule) ---------------------------------------
piv = both.pivot_table(index=['layer_idx', 'head_idx'], columns='checkpoint', values='delta').abs()
def classify(r):
    init, fin = r[INIT], r[FINAL]
    if fin < CRIT: return 'never'
    if init > CRIT and fin > CRIT: return 'born'
    if init < BORN_LOW and fin > CRIT: return 'emergent'
    return 'growing'
piv['class'] = piv.apply(classify, axis=1)
piv = piv.reset_index()

print("\n=== FULL 384 CLASSIFICATION ===")
print("counts:", dict(Counter(piv['class'])))
print("(orig 144 was: born 6 / emergent 56 / growing 33 / never 49)")

# sanity: original 144 keep labels
io = pd.read_csv(f"{BASE}/paper/data/init_overlap_quickcheck.csv").rename(columns={'layer_idx': 'L', 'head_idx': 'H'})
io_cls = {(int(l), int(h)): c for l, h, c in zip(io.L, io.H, io['class'])}
new_cls = {(int(l), int(h)): c for l, h, c in zip(piv.layer_idx, piv.head_idx, piv['class'])}
flips = sum(1 for k, c in io_cls.items() if new_cls.get(k) != c)
print(f"original-144 label flips under merge: {flips}  (must be 0)")

print("\n=== LAYER DISTRIBUTION PER CLASS (does born escape early layers?) ===")
print(piv.groupby('class').layer_idx.agg(['min', 'median', 'max', 'count']).to_string())
born = piv[piv['class'] == 'born']
print(f"\nBORN heads (L,H): {sorted(zip(born.layer_idx.astype(int), born.head_idx.astype(int)))}")
print(f"born layer set: {sorted(born.layer_idx.unique())}")
newborn = born[~born.head_idx.isin(STRIDED)]
print(f"NEW born heads (from the 240): {len(newborn)}  layers: {sorted(newborn.layer_idx.unique())}")

# ---- class x importance on full 384 ---------------------------------------
S = pd.read_parquet(SINGLES)
S['absd'] = S['delta'].abs()
cls = {(int(l), int(h)): c for l, h, c in zip(piv.layer_idx, piv.head_idx, piv['class'])}
S['class'] = [cls.get((int(l), int(h)), '??') for l, h in zip(S['layer'], S['head'])]
Ss = S.sort_values('absd', ascending=False).reset_index(drop=True)
Ss['rank'] = np.arange(1, len(Ss) + 1)
print("\n=== CLASS x IMPORTANCE (|delta|-rank among 384, epistasis mean-abl singles) ===")
for c in ['born', 'emergent', 'growing', 'never']:
    sub = Ss[Ss['class'] == c]
    if len(sub):
        print(f"  {c:9s} n={len(sub):3d} | rank min={int(sub['rank'].min()):3d} med={sub['rank'].median():6.1f} "
              f"max={int(sub['rank'].max()):3d} | med|delta|={sub.absd.median():.3e}")

# ---- H3 re-join on full 384 -----------------------------------------------
print("\n=== H3 HEAD-SET CHECK on FULL 384 ===")
top30 = S.sort_values('absd', ascending=False).head(30)
print("top-30 epistasis heads class composition:", dict(Counter(top30['class'])))
print("  born in top-30:", int((top30['class'] == 'born').sum()))

P = pd.read_parquet(PAIRS)
def ck(l, h): return cls.get((int(l), int(h)), '??')
P['ca'] = [ck(l, h) for l, h in zip(P.layer_a, P.head_a)]
P['cb'] = [ck(l, h) for l, h in zip(P.layer_b, P.head_b)]
P['both_cls'] = (P.ca != '??') & (P.cb != '??')
P['born'] = (P.ca == 'born') | (P.cb == 'born')
P['absz'] = P.z_score.abs()
print(f"\n435 pairs: both-classified {int(P.both_cls.sum())} ({P.both_cls.mean():.0%})  "
      f"[was 8%] | involve born {int(P.born.sum())} [was 29]")
print("class-pair frequency (unordered):")
cnt = Counter(tuple(sorted([a, b])) for a, b in zip(P.ca, P.cb))
for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
    print(f"  {k[0]:9s} x {k[1]:9s}: {v}")

# ---- save -----------------------------------------------------------------
piv[['layer_idx', 'head_idx', INIT, FINAL, 'class']].rename(
    columns={INIT: 'absdelta_init512', FINAL: 'absdelta_final143000'}).to_csv(OUT, index=False)
print(f"\nsaved -> {OUT}")
