"""Recompute aggregate paper metrics from a private results archive, without publishing patients."""
import argparse,io,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score

def verify(archive,reported):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if '/candidates/' not in name or not name.endswith('/test_predictions.csv'):continue
            parts=name.split('/');code=parts[parts.index('candidates')+1];fold=int(parts[-2].split('_')[-1]);d=pd.read_csv(io.BytesIO(z.read(name)))
            if len(d)!=71 or d.sample_id.duplicated().any():raise ValueError(f'Invalid patient rows: {code} fold {fold}')
            rows.append(dict(model=code,fold=fold,auc=roc_auc_score(d.label,d.probability),accuracy=accuracy_score(d.label,d.prediction),precision=precision_score(d.label,d.prediction,zero_division=0),recall=recall_score(d.label,d.prediction),f1=f1_score(d.label,d.prediction)))
    frame=pd.DataFrame(rows);expected=pd.read_csv(reported).set_index('model')
    if len(frame)!=50 or set(frame.model)!=set(expected.index):raise ValueError('Expected 10 models × 5 folds.')
    for code,g in frame.groupby('model'):
        if set(g.fold)!={1,2,3,4,5}:raise ValueError('Missing or duplicate folds.')
        for metric in ['auc','accuracy','precision','recall','f1']:
            for suffix,v in [('mean',g[metric].mean()),('std',g[metric].std(ddof=1))]:
                if not np.isclose(v,expected.loc[code,f'{metric}_{suffix}'],atol=1e-9,rtol=0):raise ValueError(f'Mismatch: {code}, {metric}_{suffix}')
    return len(frame)

def main():
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--reported',default=str(Path(__file__).resolve().parents[1]/'results/reported_metrics.csv'));a=p.parse_args();print(f'PASS: {verify(a.archive,a.reported)} prediction files match all reported metrics.')

if __name__=='__main__':main()
