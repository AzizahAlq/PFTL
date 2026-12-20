#!/usr/bin/env python3
"""Client 3 UNSW-NB15: Standalone / FedProto / PFTL reviewer analysis.
Run on HPC: python analyze_client3_reviewer2.py --base /Users/azizahalq/Desktop/PFTL/phase_two/Experiment1
Dependencies: pandas numpy matplotlib (no seaborn required).
"""
import argparse, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = argparse.ArgumentParser()
P.add_argument('--base', default=str(Path(__file__).resolve().parents[1] / 'results_fixed_split42' / 'matched30'))
P.add_argument('--seed', type=int, default=123)
P.add_argument('--out', default=None)
args = P.parse_args()
base = Path(args.base)
paths = {
 'Standalone': base/f'Standalone/seed_{args.seed}/client3',
 'FedProto': base/f'FedProto/seed_{args.seed}/client3',
 'PFTL': base/f'PFTL/seed_{args.seed}/client3'
}
out = Path(args.out) if args.out else base/f'Reviewer2_Client3_Analysis/seed_{args.seed}'
out.mkdir(parents=True, exist_ok=True)
notes=[]
def note(msg):
    print('[INFO]',msg,flush=True); notes.append(msg)
def read(method, candidates):
    for name in candidates:
        p=paths[method]/name
        if p.is_file():
            try:
                df=pd.read_csv(p)
                if not df.empty: return df
            except Exception as e: note(f'Cannot read {p}: {e}')
    note(f'{method}: none found: {candidates}')
    return None
def norm(s): return re.sub(r'[^a-z0-9]','',str(s).lower())
def getcol(df,*names):
    if df is None: return None
    m={norm(c):c for c in df.columns}
    for n in names:
        if norm(n) in m: return m[norm(n)]
    return None
def num(v):
    try: return float(v)
    except (ValueError,TypeError): return np.nan
def final_metrics(method,df):
    if df is None: return None
    r=df.iloc[-1]
    result={'method':method,'seed':args.seed}
    keys={'accuracy':['accuracy','test_accuracy','test_acc','acc'],
          'macro_f1':['macro_f1','test_macro_f1','f1_macro','macro avg_f1-score'],
          'macro_recall':['macro_recall','test_macro_recall','recall_macro'],
          'macro_precision':['macro_precision','test_macro_precision','precision_macro'],
          'weighted_f1':['weighted_f1','test_weighted_f1']}
    for k,alternatives in keys.items():
        c=getcol(df,*alternatives)
        result[k]=num(r[c]) if c else np.nan
    return result

def perclass(method,df):
    if df is None: return None
    c=getcol(df,'class_name','class','label','class_label','attack_cat','Unnamed: 0')
    p=getcol(df,'precision'); r=getcol(df,'recall'); f=getcol(df,'f1','f1-score','f1_score'); s=getcol(df,'support')
    if c is None or f is None:
        note(f'{method}: unrecognized classification report columns {list(df.columns)}')
        return None
    x=df.copy()
    x['class_name']=x[c].astype(str).str.strip()
    x=x[~x.class_name.str.lower().isin(['accuracy','macro avg','weighted avg','micro avg','samples avg','total'])].copy()
    x['class_key']=x.class_name.map(norm)
    for key,source in [('precision',p),('recall',r),('f1',f),('support',s)]:
        x[key]=pd.to_numeric(x[source],errors='coerce') if source else np.nan
    x=x[x['f1'].notna() & x['class_key'].ne('')]
    if x.class_key.duplicated().any():
        note(f'{method}: duplicate class names; per-class comparison disabled')
        return None
    return x[['class_name','class_key','precision','recall','f1','support']]

def matrix(method,filename):
    df=read(method,[filename])
    if df is None: return None
    try:
        if norm(df.columns[0]) in ('trueclassid','class','label','unnamed0','actual'):
            df=df.iloc[:,1:]
        mat=df.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
        if mat.ndim!=2 or mat.shape[0]!=mat.shape[1] or np.isnan(mat).any():
            note(f'{method}: confusion matrix format unclear ({mat.shape}); skipping')
            return None
        return mat
    except Exception as e:
        note(f'{method}: confusion matrix parse error: {e}')
        return None

def savefig(name):
    plt.tight_layout(); plt.savefig(out/name,dpi=220,bbox_inches='tight'); plt.close()

for m,p in paths.items():
    if not p.is_dir(): note(f'MISSING DIRECTORY: {p}')

finals={
 'Standalone':read('Standalone',[f'client3_standalone_final_metrics_seed{args.seed}.csv']),
 'FedProto':read('FedProto',['client3_final_metrics.csv']),
 'PFTL':read('PFTL',['final_metrics.csv'])}
summary=[final_metrics(m,d) for m,d in finals.items()]
summary=pd.DataFrame([r for r in summary if r is not None])
if not summary.empty:
    summary.to_csv(out/'comparison_final_metrics.csv',index=False)
    print('\nFINAL TEST METRICS\n',summary.to_string(index=False))
    metrics=[c for c in ['accuracy','macro_f1','macro_recall','weighted_f1'] if c in summary and summary[c].notna().any()]
    if metrics:
        ax=summary.set_index('method')[metrics].plot(kind='bar',figsize=(10,5),rot=0)
        ax.set_ylabel('Score');ax.set_ylim(0,1);ax.set_title(f'Client 3 — final test metrics (seed {args.seed})');ax.legend(loc='best');savefig('01_final_metric_comparison.png')
else: note('No final metrics available')

reports={
 'Standalone':perclass('Standalone',read('Standalone',[f'client3_standalone_classification_report_seed{args.seed}.csv'])),
 'FedProto':perclass('FedProto',read('FedProto',['client3_classification_report.csv'])),
 'PFTL':perclass('PFTL',read('PFTL',['per_class_metrics.csv']))}
if all(x is not None for x in reports.values()):
    sets=[set(x.class_key) for x in reports.values()]
    if all(s==sets[0] for s in sets):
        names=reports['PFTL'][['class_key','class_name','support']].rename(columns={'support':'pftl_support'})
        wide=names.copy()
        for m,df in reports.items():
            wide=wide.merge(df[['class_key','precision','recall','f1','support']].rename(columns={k:f'{m}_{k}' for k in ['precision','recall','f1','support']}),on='class_key',validate='one_to_one')
        wide['PFTL_minus_Standalone_F1']=wide.PFTL_f1-wide.Standalone_f1
        wide['FedProto_minus_Standalone_F1']=wide.FedProto_f1-wide.Standalone_f1
        wide['PFTL_minus_FedProto_F1']=wide.PFTL_f1-wide.FedProto_f1
        wide=wide.sort_values('pftl_support',ascending=False)
        wide.to_csv(out/'per_class_comparison.csv',index=False)
        note(f'Per-class comparison complete: {len(wide)} matched class names')
        # Support consistency is essential for fair class comparisons.
        for m in ['Standalone','FedProto']:
            a=wide[f'{m}_support']; b=wide.PFTL_support
            mism=(a.notna()&b.notna()&(a!=b))
            if mism.any(): note(f'WARNING: {m} support differs from PFTL in {int(mism.sum())} classes. Verify identical test splits.')
        x=np.arange(len(wide));w=.25
        fig,ax=plt.subplots(figsize=(max(10,len(wide)*1.3),5))
        for j,m in enumerate(['Standalone','FedProto','PFTL']): ax.bar(x+(j-1)*w,wide[f'{m}_f1'],width=w,label=m)
        ax.set_xticks(x,wide.class_name,rotation=50,ha='right');ax.set_ylim(0,1);ax.set_ylabel('F1');ax.set_title('Client 3 — per-class test F1');ax.legend();savefig('02_per_class_f1.png')
        fig,ax=plt.subplots(figsize=(max(10,len(wide)*1.3),5))
        ax.bar(x-.2,wide.PFTL_minus_Standalone_F1,width=.4,label='PFTL − Standalone')
        ax.bar(x+.2,wide.FedProto_minus_Standalone_F1,width=.4,label='FedProto − Standalone')
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,wide.class_name,rotation=50,ha='right');ax.set_ylabel('F1 difference');ax.set_title('Per-class gain/loss vs Standalone');ax.legend();savefig('03_per_class_f1_deltas.png')
        note('Negative F1 deltas identify class-specific performance deterioration, not proof of causal negative transfer.')
    else:
        note('WARNING: Class-name sets differ across methods; per-class comparison intentionally skipped.')
        for m,x in reports.items(): note(f'{m} classes: {sorted(x.class_name.tolist())}')
else: note('Per-class reports incomplete; skipping per-class comparison')

cms={
 'Standalone':matrix('Standalone',f'client3_standalone_confusion_matrix_seed{args.seed}.csv'),
 'FedProto':matrix('FedProto','client3_confusion_matrix.csv'),
 'PFTL':matrix('PFTL','confusion_matrix.csv')}
for m,cm in cms.items():
    if cm is None: continue
    denom=cm.sum(axis=1,keepdims=True)
    cmn=np.divide(cm,denom,out=np.zeros_like(cm),where=denom!=0)
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(cmn,vmin=0,vmax=1,cmap='Blues')
    fig.colorbar(im,ax=ax,label='Row-normalized fraction');ax.set_xlabel('Predicted class ID');ax.set_ylabel('True class ID');ax.set_title(f'{m} — normalized confusion matrix (verify class-ID mapping)')
    ax.set_xticks(range(len(cm)));ax.set_yticks(range(len(cm)));savefig(f'04_confusion_{m.lower()}.png')
    pd.DataFrame(cmn).to_csv(out/f'confusion_normalized_{m.lower()}.csv',index=False)
# Curves: Standalone uses epochs, FedProto/PFTL use rounds: do not claim equivalent compute budgets.
curve_defs={
 'Standalone':('standalone_metrics_log.csv',['val_macro_f1','validation_macro_f1'],['epoch']),
 'FedProto':('client3_fedproto_metrics_log.csv',['validation_macro_f1','val_macro_f1'],['round']),
 'PFTL':('client3_local_vs_global_curve.csv',['local_macro_f1','global_macro_f1'],['round'])}
fig,ax=plt.subplots(figsize=(10,5)); plotted=0
for m,(fn,ys,xs) in curve_defs.items():
    df=read(m,[fn]);
    if df is None: continue
    xc=getcol(df,*xs)
    if xc is None: continue
    for y in ys:
        yc=getcol(df,y)
        if yc:
            x=pd.to_numeric(df[xc],errors='coerce');v=pd.to_numeric(df[yc],errors='coerce')
            ax.plot(x,v,marker='.',label=f'{m} {y}' if m=='PFTL' else m);plotted+=1
if plotted:
    ax.set_xlabel('Local epoch (Standalone) / federated round (FedProto, PFTL)')
    ax.set_ylabel('Validation Macro-F1');ax.set_ylim(0,1);ax.set_title('Validation trajectories — axes represent different training units');ax.legend();savefig('05_validation_trajectories.png')
else: plt.close(fig)

gate=read('PFTL',['gate_decisions.csv'])
if gate is not None:
    rnd=getcol(gate,'round'); accept=getcol(gate,'accepted','switch_on'); delta=getcol(gate,'delta_macro_f1','delta_macro_f1_mixed_minus_local');gamma=getcol(gate,'gamma_global')
    if rnd and gamma:
        fig,ax=plt.subplots(figsize=(10,4));ax.plot(pd.to_numeric(gate[rnd]),pd.to_numeric(gate[gamma]),marker='o',label='Gamma global')
        if accept:
            yes=gate[pd.to_numeric(gate[accept],errors='coerce').eq(1)]
            ax.scatter(pd.to_numeric(yes[rnd]),pd.to_numeric(yes[gamma]),marker='*',s=120,label='Gate accepted')
        ax.set_xlabel('Round');ax.set_ylabel('Gamma global');ax.set_title('PFTL adaptive gamma and accepted mixing');ax.legend();savefig('06_gamma_gate.png')
    if accept:
        eligible=gate[pd.to_numeric(gate[rnd],errors='coerce').gt(1)] if rnd else gate
        n=len(eligible); a=int(pd.to_numeric(eligible[accept],errors='coerce').eq(1).sum())
        pd.DataFrame([{'seed':args.seed,'gate_decisions':n,'accepted':a,'acceptance_rate':a/n if n else np.nan,'mean_delta_macro_f1':pd.to_numeric(gate[delta],errors='coerce').mean() if delta else np.nan}]).to_csv(out/'pftl_gate_summary.csv',index=False)
        note(f'PFTL gate accepted {a}/{n} eligible rounds (initial round excluded).')

# No direct inference from embedding PNGs: separate methods may use independently fitted projections.
notes.append('Do not directly compare t-SNE/UMAP coordinate distances across methods: separate embeddings/projections are not in a common coordinate system.')
notes.append('Single-seed results are descriptive only; use multiple matched seeds for statistical significance.')
notes.append('Check data splits, preprocessing, class ID ordering, label mapping, test support, architecture, and training budgets before attributing differences to FL methods.')
notes.append('The comparison plot of validation trajectories uses epochs for Standalone and rounds for FL; it does not establish equal training effort.')
(out/'analysis_notes.txt').write_text('\n'.join(notes)+'\n')
print('\nOUTPUT:',out)
print('FILES:',*[p.name for p in sorted(out.iterdir())],sep='\n - ')
