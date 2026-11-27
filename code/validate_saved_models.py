"""Reload test for saved models and validation of predict_url.py's feature extractor.

Does not modify any existing file. Writes results/extended/model_reload_check.csv.
"""
import os, sys, joblib
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import predict_url as pu

df = pd.read_csv(os.path.join(ROOT, 'data', 'clean_phishing_benign.csv'))
cols = [c for c in df.columns if c != 'label']
X, y = df[cols], df['label'].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = MinMaxScaler().fit(Xtr)
sel = SelectKBest(chi2, k=20).fit(sc.transform(Xtr), ytr)
Xte_s = sc.transform(Xte)
Xte_r = sel.transform(Xte_s)
top20 = list(pd.read_csv(os.path.join(ROOT, 'results', 'top20_chi2_features.csv'))['Feature'])
sel_names = [cols[i] for i in sel.get_support(indices=True)]

rows = []
md = os.path.join(ROOT, 'results', 'saved_models')
for name, Xt in [('random_forest_redu', Xte_r), ('decision_tree_redu', Xte_r),
                 ('random_forest_full', Xte_s), ('decision_tree_full', Xte_s)]:
    m = joblib.load(os.path.join(md, name + '.joblib'))
    p = m.predict(Xt)
    rows.append(dict(model=name, accuracy_pct=accuracy_score(yte, p) * 100,
                     recall_pct=recall_score(yte, p) * 100))
out = pd.DataFrame(rows)

orig = pd.read_csv(os.path.join(ROOT, 'results', 'final_metrics_summary.csv'))
print(out.to_string(index=False))
print('\nOriginal summary (accuracy/recall):')
print(orig[['Classifier', 'Feature_Space', 'Accuracy', 'Recall']].head(4).to_string(index=False))

extr = list(pu.extract_lexical_features('http://a.com/x').keys())
print('\nSelected set equals top20 csv:', set(sel_names) == set(top20))
print('Extractor keys == model feature order:', extr == top20)
print('Extractor keys in top20: %d/20' % len(set(extr) & set(top20)))
print('Missing from extractor:', sorted(set(top20) - set(extr)))
print('Not in model space:', sorted(set(extr) - set(top20)))
print('Extractor applies MinMax scaling: False (source has no scaler)')

os.makedirs(os.path.join(ROOT, 'results', 'extended'), exist_ok=True)
out['top20_matches_csv'] = set(sel_names) == set(top20)
out['extractor_overlap_with_top20'] = len(set(extr) & set(top20))
out.to_csv(os.path.join(ROOT, 'results', 'extended', 'model_reload_check.csv'), index=False)
