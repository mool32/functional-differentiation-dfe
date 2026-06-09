import pandas as pd, numpy as np
from scipy import stats as sp
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
pd.set_option('display.width',200)
LA_PRE=2.891820
BASE="/Users/teo/Desktop/research/DFE research"

d=pd.read_csv("/Users/teo/Downloads/forgetting_Ah_by_head_seed.csv")
cls=pd.read_csv(f"{BASE}/paper/data/head_classes_384.csv")  # layer_idx,head_idx,absdelta_init512,absdelta_final143000,class

# per-head median A_h over 3 seeds
m=d.groupby(['layer','head']).A_h.median().reset_index()
m=m.merge(cls.rename(columns={'layer_idx':'layer','head_idx':'head'}),on=['layer','head'])
m['init']=m.absdelta_init512; m['final']=m.absdelta_final143000
m['log_init']=np.log10(m.init.clip(lower=1e-6)); m['log_final']=np.log10(m.final.clip(lower=1e-6))
m['y']=np.sign(m.A_h)*np.sqrt(m.A_h.abs())
crit=m[m.final>=5e-4].copy()  # exclude never
print(f"heads total {len(m)} | critical (final>=5e-4) {len(crit)} | class counts {dict(m['class'].value_counts())}")

print("\n=== CONCENTRATION of single-head recovery (where IS the recoverable 3%?) ===")
tot_med=np.median([d[d.seed==s].A_h.sum() for s in d.seed.unique()])
print(f"sum A_h (median seed) = {tot_med:.5f} nats  vs total forgetting ~0.16-0.19 (=> ~{tot_med/0.17:.0%})")
srt=m.reindex(m.A_h.abs().sort_values(ascending=False).index)
for k in [5,10,30]:
    print(f"  top-{k} |A_h| heads carry {srt.head(k).A_h.sum()/m.A_h.sum():.0%} of sum A_h | their layers {sorted(srt.head(k).layer.tolist())}")
print("  largest single A_h heads:")
print(srt.head(6)[['layer','head','A_h','class','init','final']].to_string(index=False))

print("\n=== A_h by class (median, DESCRIPTIVE) ===")
print(m.groupby('class').A_h.agg(['median','mean','count']).to_string())

print("\n=== EXPLORATORY H1 (DV-LIMITED 3% signal — NOT a verdict) ===")
# continuous init-effect: FULL vs REDUCED on critical heads
try:
    full=smf.ols("y ~ cr(layer, df=3) + log_final + log_init", data=crit).fit()
    red =smf.ols("y ~ cr(layer, df=3) + log_final", data=crit).fit()
    lr=anova_lm(red,full)
    F=lr['F'].iloc[1]; p=lr['Pr(>F)'].iloc[1]
    ss_init=lr['ss_diff'].iloc[1] if 'ss_diff' in lr else (red.ssr-full.ssr)
    peta=ss_init/(ss_init+full.ssr)
    print(f"  init-effect partial F p={p:.3f}  partial eta^2={peta:.4f}  beta_log_init={full.params.get('log_init',np.nan):+.4f}")
except Exception as e:
    print("  init-effect ERR",e)

# matched emergent vs growing, van Elteren stratified by (band x final-decile)
eg=m[m['class'].isin(['emergent','growing'])].copy()
eg['band']=pd.cut(eg.layer,[-1,7,15,23],labels=['e','m','l'])
eg['fdec']=pd.qcut(eg.final.rank(method='first'),10,labels=False)
num=0.0; den=0.0; ns=0
for (b,fd),g in eg.groupby(['band','fdec'],observed=True):
    if g['class'].nunique()<2 or len(g)<3: continue
    r=sp.rankdata(g.A_h.values); cl=(g['class']=='emergent').values
    n=len(g); w=1.0/(n+1)
    # van Elteren: sum of within-stratum rank-sum deviations, weighted
    S=r[cl].sum(); E=cl.sum()*(n+1)/2.0; V=cl.sum()*(~cl).sum()*(n+1)/12.0
    num+=w*(S-E); den+=w*w*V; ns+=1
Z=num/np.sqrt(den) if den>0 else np.nan
print(f"  matched emergent-vs-growing van Elteren: Z={Z:.2f} p={2*sp.norm.sf(abs(Z)):.3f} over {ns} strata "
      f"(emergent median A_h {eg[eg['class']=='emergent'].A_h.median():.2e} vs growing {eg[eg['class']=='growing'].A_h.median():.2e})")
print("\n(Everything above is EXPLORATORY: the DV explains ~3% of forgetting, so per the locked"
      "\n pre-reg the H1 VERDICT is INCONCLUSIVE-BY-DV, not whatever these numbers say.)")
