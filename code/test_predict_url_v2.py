"""Tests for predict_url_v2.py. Writes results/extended/predict_v2_validation.csv and saves the scaler.

1. Feature order equals the dataset column order of the 20 selected features.
2. Fit MinMaxScaler on the seed-42 training partition (20 columns), save it, and reproduce RF-20/DT-20 test metrics.
3. Dataset-derivable consistency: len(domain)+len(path)+len(scheme) == len(url) implied by the stored ratios.
4. Hand-checkable extractor cases.
5. Extraction cost and cold start.
"""
import os, sys, time, subprocess, json
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import predict_url_v2 as pv

res = {}
df = pd.read_csv(os.path.join(ROOT, 'data', 'clean_phishing_benign.csv'))
cols = [c for c in df.columns if c != 'label']
top20 = set(pd.read_csv(os.path.join(ROOT, 'results', 'top20_chi2_features.csv')).Feature)
ds_order = [c for c in cols if c in top20]
res['feature_order_matches_dataset_order'] = ds_order == pv.FEATURES
assert res['feature_order_matches_dataset_order'], (ds_order, pv.FEATURES)

X, y = df[cols], df['label'].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = MinMaxScaler().fit(Xtr[pv.FEATURES].values)
joblib.dump(sc, os.path.join(pv.MODELS, 'scaler_redu20.joblib'), compress=3)
for name in ['random_forest_redu', 'decision_tree_redu']:
    m = joblib.load(os.path.join(pv.MODELS, name + '.joblib'))
    p = m.predict(sc.transform(Xte[pv.FEATURES].values))
    res[name + '_accuracy'] = round(accuracy_score(yte, p) * 100, 4)
    res[name + '_recall'] = round(recall_score(yte, p) * 100, 4)

# Derivable consistency
n = (df.domainlength / df.domainUrlRatio).round()
path_len = (df.pathurlRatio * n).round()
rest = n - df.domainlength - path_len
res['ratio_len_integer_consistent_pct'] = round(float((np.abs(df.domainlength / n - df.domainUrlRatio) < 1e-3).mean() * 100), 2)
res['scheme_len_implied_7_or_8_pct'] = round(float(rest.isin([7, 8]).mean() * 100), 2)
res['tokens_eq_symbols_plus1_pct'] = round(float((df.domain_token_count == df.SymbolCount_Domain + 1).mean() * 100), 2)
res['tld_eq_tokens_pct'] = round(float((df.tld == df.domain_token_count).mean() * 100), 2)

# Hand-checkable cases
f = pv.extract_features('http://www.example.com/a/b-c.html?x=1')
exp = dict(domainlength=15, domain_token_count=3, SymbolCount_Domain=2, pathurlRatio=15 / 37, NumberofDotsinURL=3,
           path_token_count=6, longdomaintokenlen=7, delimeter_Domain=0)
bad = {k: (f[k], v) for k, v in exp.items() if abs(f[k] - v) > 1e-9}
res['hand_cases_failed'] = json.dumps(bad)
assert not bad, bad

# Round trip: ratios computed by the extractor for sample URLs are self-consistent with the dataset identity
f2 = pv.extract_features('http://paypal-login.secure-update.net/cgi-bin/login.php?ssl=true')
u, s, d, p = pv.split_url('http://paypal-login.secure-update.net/cgi-bin/login.php?ssl=true')
assert abs(f2['domainUrlRatio'] * len(u) - len(d)) < 1e-9 and len(s) + len(d) + len(p) == len(u)

# Extraction cost
urls = ['http://paypal-account-verification-login-portal.secure-update-cmd.net/cgi-bin/login.php?ssl=true'] * 2000
t = []
for u in urls:
    t0 = time.perf_counter(); pv.vectorise(u); t.append((time.perf_counter() - t0) * 1e6)
res['extract_median_us'] = round(float(np.median(t)), 1)
res['extract_iqr_us'] = round(float(np.percentile(t, 75) - np.percentile(t, 25)), 1)
rf = joblib.load(os.path.join(pv.MODELS, 'random_forest_redu.joblib')); rf.set_params(n_jobs=1)
x = sc.transform(pv.vectorise(urls[0])); tt = []
for _ in range(500):
    t0 = time.perf_counter(); rf.predict_proba(x); tt.append((time.perf_counter() - t0) * 1e6)
res['rf20_predict_median_us_1thread'] = round(float(np.median(tt)), 1)

# Cold start: new interpreter -> first verdict
cs = []
for _ in range(3):
    t0 = time.perf_counter()
    subprocess.run([sys.executable, os.path.join(ROOT, 'src', 'predict_url_v2.py'), 'http://a.com/x'],
                   capture_output=True, check=True)
    cs.append(time.perf_counter() - t0)
res['cold_start_s_median_of_3'] = round(float(np.median(cs)), 2)

out = pd.DataFrame(list(res.items()), columns=['check', 'value'])
os.makedirs(os.path.join(ROOT, 'results', 'extended'), exist_ok=True)
out.to_csv(os.path.join(ROOT, 'results', 'extended', 'predict_v2_validation.csv'), index=False)
print(out.to_string(index=False))
