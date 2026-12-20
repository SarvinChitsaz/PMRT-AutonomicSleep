import numpy as np, pandas as pd
from scipy.stats import wilcoxon
src=open(__import__('os').path.join(__import__('os').path.dirname(__file__),'per_subject_metrics.py')).read().split('RUNS = {}')[0]
src=src.replace("ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))","ROOT='/tmp'")
exec(src)
U='/mnt/user-data/uploads/'
cp=[U+'results (14)/runs/pmrt_mt4_b_cheng16_seed42/fold0/test_pred.csv',
    U+'results (16)/runs/pmrt_mt4_b_cheng16_seed42/fold1/test_pred.csv',
    U+'results (16)/runs/pmrt_mt4_b_cheng16_seed42/fold2/test_pred.csv',
    U+'results (17)/runs/pmrt_mt4_b_cheng16_seed42/fold3/test_pred.csv',
    U+'results (17)/runs/pmrt_mt4_b_cheng16_seed42/fold4/test_pred.csv']
pp=[U+'results (15)/runs/pmrt_mt3_cv5/fold%d/test_pred.csv'%k for k in range(5)]
ch=pd.concat([pd.read_csv(p) for p in cp],ignore_index=True)
pm=pd.concat([pd.read_csv(p) for p in pp],ignore_index=True)
print(len(ch),ch.record.nunique(),ch.isna().sum().sum(), len(pm),pm.record.nunique())
sc,fc,pc=summarise(ch,'cheng_pmrt'); sp,fp,pp_=summarise(pm,'pmrt42')
for n,p in [('Cheng',pc),('PMRT42',pp_)]:
    print(n,{k:(round(v,4) if isinstance(v,float) else v) for k,v in p.items()})
print(fc[['fold','n_subjects','hr_mae','stress_auc','stage_acc','stage_kappa']].round(3))
a=sp.set_index('record'); b=sc.set_index('record').loc[a.index]
for m,better in [('hr_mae','lower'),('stress_auc','higher'),('stage_acc','higher'),('stage_kappa','higher')]:
    x,y=a[m].values,b[m].values; ok=~(np.isnan(x)|np.isnan(y))
    w=(x[ok]<y[ok]).sum() if better=='lower' else (x[ok]>y[ok]).sum()
    print(m,'PMRT better in',w,'/',ok.sum(),'median diff',round(float(np.median(x[ok]-y[ok])),3),'p=%.2e'%wilcoxon(x[ok],y[ok]).pvalue)
# bootstrap disorder / HvD
rng=np.random.default_rng(0)
def dis_hvd(s):
    lab=s[s.dis_true>=0]
    rec=[(lab.dis_pred[lab.dis_true==c]==c).mean() for c in range(6) if (lab.dis_true==c).any()]
    return np.mean(rec), auc((s.group!='Healthy').values,1-s.p_healthy_mean.values)
S1=sp.set_index('record'); S2=sc.set_index('record').loc[S1.index]
idx=np.arange(len(S1)); d1=[];d2=[]
for _ in range(3000):
    i=rng.choice(idx,len(idx)); 
    a1=dis_hvd(S1.iloc[i]); a2=dis_hvd(S2.iloc[i])
    d1.append(a1[0]-a2[0]); d2.append(a1[1]-a2[1])
for n,d in [('disorder',d1),('HvD',d2)]:
    d=np.array(d); print(n,'diff mean',np.nanmean(d).round(3),'CI',np.nanpercentile(d,[2.5,97.5]).round(3))
