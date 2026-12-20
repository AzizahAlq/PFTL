from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
rows=[]
for f in sorted((root/'logs').glob('*/client*_30seeds_final.csv')):
    rows.extend(pd.read_csv(f).to_dict('records'))
for f in sorted((root/'logs').rglob('client*_30seeds_final.csv')):
    rows.extend(pd.read_csv(f).to_dict('records'))
if not rows:
    print('No final CSVs found; check logs and completion status')
    raise SystemExit(1)
df=pd.DataFrame(rows)
if 'method' in df: df['method']=__import__('sys').argv[1] if len(__import__('sys').argv)>1 else root.name
if 'client' in df: df['client']=df['client'].astype(str).str.replace('client','C',regex=False)
df=df.drop_duplicates(['method','client','seed'],keep='last').sort_values(['method','client','seed'])
rename={'accuracy':'Accuracy','macro_precision':'Macro_Precision','macro_recall':'Macro_Recall','macro_f1':'Macro_F1','weighted_f1':'Weighted_F1','weighted_precision':'Weighted_Precision','weighted_recall':'Weighted_Recall'}
df=df.rename(columns=rename)
out=root/f'{root.name}_all_30_seeds.csv';df.to_csv(out,index=False)
print('Saved',out,'rows=',len(df));print(df.groupby(['method','client'])['seed'].nunique())
