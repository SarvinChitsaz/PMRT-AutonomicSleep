"""Paired Wilcoxon tests on per-subject metrics (reads results/per_subject_metrics/*.csv). Needs pandas, scipy."""
import os, pandas as pd, numpy as np
from scipy.stats import wilcoxon
R = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')), 'results')
L = lambda n: pd.read_csv(os.path.join(R, 'per_subject_metrics', n + '.csv')).set_index('record')
full = L('final_model_v3')
pairs = {'oneconv': 'structural_no_oneconv', 'EEG only': 'modality_eegonly', 'EMG only': 'modality_emgonly',
         'TinySleepNet': 'baseline_tinysleepnet2020'}
rows = []
for lab, n in pairs.items():
    o = L(n).loc[full.index]
    for m, better in [('hr_mae', 'lower'), ('stage_acc', 'higher'), ('stage_kappa', 'higher'), ('stress_auc', 'higher')]:
        a, b = full[m].values, o[m].values
        ok = ~(np.isnan(a) | np.isnan(b))
        p = wilcoxon(a[ok], b[ok]).pvalue
        wins = int((a[ok] < b[ok]).sum()) if better == 'lower' else int((a[ok] > b[ok]).sum())
        rows.append(dict(comparison='full model vs ' + lab, metric=m, n_subjects=int(ok.sum()), full_better_in=wins,
                         full_mean=float(a[ok].mean()), other_mean=float(b[ok].mean()), wilcoxon_p=float(p)))
pd.DataFrame(rows).to_csv(os.path.join(R, 'paired_tests_recomputed.csv'), index=False)
print(pd.DataFrame(rows).to_string())
