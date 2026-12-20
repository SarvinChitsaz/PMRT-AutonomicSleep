"""Recompute per-subject, per-fold and pooled metrics from the saved test predictions.

Usage (from the repository root):  python evaluation/per_subject_metrics.py [run_name ...]
Needs only numpy and pandas. Writes:
  results/per_subject_metrics/<run>.csv   one row per subject
  results/per_fold_metrics/<run>.csv      one row per fold (windows of that fold pooled)
  results/pooled_metrics_recomputed.csv   all folds pooled, one row per run
Definitions follow the paper. The test predictions (test_pred.csv) are written by `python main.py train`
and must be placed under results/ as in the add(...) lines below (for example results/final_model_v3/fold0/test_pred.csv).
Give one or more run names to recompute only those; the pooled file is then updated, not replaced.
"""
import os, glob, sys, json
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
R = os.path.join(ROOT, 'results')
DIS = ['Healthy', 'NFLE', 'RBD', 'PLM', 'Insomnia', 'Narcolepsy']
PCOLS_D = ['p_' + d for d in DIS]
PCOLS_S = ['p_N1', 'p_N2', 'p_N3', 'p_REM']

def auc(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = pd.Series(s).rank(method='average').values
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0: return np.nan
    return float(np.corrcoef(a, b)[0, 1])

def kappa_f1(y, p, k=4):
    cm = np.zeros((k, k))
    np.add.at(cm, (y, p), 1)
    n = cm.sum(); po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    kap = (po - pe) / (1 - pe) if pe < 1 else np.nan
    f1 = []
    for c in range(k):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return po, kap, float(np.mean(f1))

def z(x):
    s = x.std(ddof=0)
    return (x - x.mean()) / s if s > 0 else x * 0

def window_metrics(g, has_stage=True):
    out = {'n_windows': len(g)}
    out['hr_mae'] = float(np.abs(g.hr - g.hr_pred).mean())
    out['hr_r'] = pearson(g.hr, g.hr_pred)
    out['rmssd_mae'] = float(np.abs(g.rmssd - g.rmssd_pred).mean())
    out['rmssd_r'] = pearson(g.rmssd, g.rmssd_pred)
    si = z(g.hr) - z(g.rmssd); sip = z(g.hr_pred) - z(g.rmssd_pred)
    out['stress_prevalence'] = float((si > 1).mean())
    out['stress_auc'] = auc(si > 1, sip)
    out['stress_auc_hr_only'] = auc(z(g.hr) > 1, z(g.hr_pred))
    if has_stage:
        pred = g[PCOLS_S].values.argmax(1)
        acc, kap, f1 = kappa_f1(g.stg.values.astype(int), pred)
        out.update(stage_acc=acc, stage_kappa=kap, stage_macro_f1=f1)
    return out

def load(path):
    df = pd.read_csv(path)
    return df

def summarise(df, name):
    has_stage = all(c in df.columns for c in PCOLS_S)
    has_dis = all(c in df.columns for c in PCOLS_D)
    # stress label and prediction are z-scored inside each subject
    subj = []
    for rec, g in df.groupby('record', sort=False):
        row = {'record': rec, 'group': g.group.iloc[0], 'fold': int(g.fold.iloc[0])}
        row.update(window_metrics(g, has_stage))
        if has_dis:
            pm = g[PCOLS_D].mean().values
            row['p_healthy_mean'] = float(pm[0])
            row['dis_true'] = int(g.dis.iloc[0])
            row['dis_pred'] = int(pm.argmax())
        subj.append(row)
    subj = pd.DataFrame(subj)
    # pooled
    pooled = {'run': name, 'n_subjects': len(subj), 'n_windows': len(df)}
    pooled['hr_mae'] = float(np.abs(df.hr - df.hr_pred).mean())
    pooled['hr_r'] = pearson(df.hr, df.hr_pred)
    pooled['rmssd_mae'] = float(np.abs(df.rmssd - df.rmssd_pred).mean())
    pooled['rmssd_r'] = pearson(df.rmssd, df.rmssd_pred)
    si = df.groupby('record')['hr'].transform(z) - df.groupby('record')['rmssd'].transform(z)
    sip = df.groupby('record')['hr_pred'].transform(z) - df.groupby('record')['rmssd_pred'].transform(z)
    pooled['stress_auc'] = auc(si > 1, sip)
    hz = df.groupby('record')['hr'].transform(z); hzp = df.groupby('record')['hr_pred'].transform(z)
    pooled['stress_auc_hr_only'] = auc(hz > 1, hzp)
    if has_stage:
        acc, kap, f1 = kappa_f1(df.stg.values.astype(int), df[PCOLS_S].values.argmax(1))
        pooled.update(stage_acc=acc, stage_kappa=kap, stage_macro_f1=f1)
    if has_dis:
        lab = subj[subj.dis_true >= 0]
        rec = [ (lab.dis_pred[lab.dis_true == c] == c).mean() for c in range(6) if (lab.dis_true == c).any()]
        pooled['disorder_balanced_acc'] = float(np.mean(rec)); pooled['n_subjects_disorder'] = len(lab)
        pooled['hvd_auc'] = auc((subj.group != 'Healthy').values, 1 - subj.p_healthy_mean.values)
    # per fold
    folds = []
    for f, g in df.groupby('fold'):
        row = {'fold': int(f), 'n_subjects': g.record.nunique()}
        row.update(window_metrics(g, has_stage)); folds.append(row)
    return subj, pd.DataFrame(folds), pooled

RUNS = {}
def add(name, pattern):
    fs = sorted(glob.glob(os.path.join(R, pattern)))
    if fs: RUNS[name] = fs
add('final_model_v3', 'final_model_v3/fold*/test_pred.csv')
add('modality_eegonly', 'modality_ablation/eegonly/fold*/test_pred.csv')
add('modality_emgonly', 'modality_ablation/emgonly/fold*/test_pred.csv')
add('earlier_v1', 'earlier_versions/v1_pmrt_mt_cv5/fold*/test_pred.csv')
add('earlier_v2', 'earlier_versions/v2_pmrt_mt2_cv5/fold*/test_pred.csv')
for d in sorted(glob.glob(os.path.join(R, 'structural_ablation', '*'))):
    add('structural_' + os.path.basename(d), 'structural_ablation/%s/runs/*/fold*/test_pred.csv' % os.path.basename(d))
for d in sorted(glob.glob(os.path.join(R, 'baselines', 'runs', '*'))):
    add('baseline_' + os.path.basename(d), 'baselines/runs/%s/fold?.csv' % os.path.basename(d))

only = sys.argv[1:]
os.makedirs(os.path.join(R, 'per_subject_metrics'), exist_ok=True)
os.makedirs(os.path.join(R, 'per_fold_metrics'), exist_ok=True)
pool = []
for name, fs in RUNS.items():
    if only and name not in only: continue
    df = pd.concat([load(f) for f in fs], ignore_index=True)
    subj, fold, pooled = summarise(df, name)
    subj.to_csv(os.path.join(R, 'per_subject_metrics', name + '.csv'), index=False)
    fold.to_csv(os.path.join(R, 'per_fold_metrics', name + '.csv'), index=False)
    pool.append(pooled)
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pooled.items()}, flush=True)
pf = os.path.join(R, 'pooled_metrics_recomputed.csv')
new = pd.DataFrame(pool)
if os.path.exists(pf) and only:
    old = pd.read_csv(pf); new = pd.concat([old[~old.run.isin(new.run)], new])
new.to_csv(pf, index=False)
