"""
Extended experiments for the dissertation (additive; does not modify existing scripts).

Adds: leakage-safe hyperparameter tuning (5-fold stratified CV, training partition only),
k-sweep, 10-seed repeated evaluation (mean/SD/95% CI), McNemar and Wilcoxon tests,
leakage ablation, duplicate-overlap audit, latency profiling, LREI, Pareto analysis,
calibration, and advanced figures. Runs fully offline.

Outputs : results/extended/*.csv, results/testbed_environment.json, figures/ext_*.png,
          results/FROZEN_results_v1.csv (+ .sha256) = single source of truth.
Usage   : python src/run_extended_experiments.py          (full run)
          set QUICK=1 for a smoke test (writes to results/extended_quick, no freeze)
"""
import os, sys, time, json, copy, platform, hashlib, warnings, tracemalloc, itertools
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
                                     GridSearchCV, cross_validate)
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
                             roc_curve, auc, precision_recall_curve, average_precision_score,
                             matthews_corrcoef, brier_score_loss)

warnings.filterwarnings('ignore')
QUICK = os.environ.get('QUICK') == '1'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
EXT = os.path.join(RES, 'extended_quick' if QUICK else 'extended')
FIG = os.path.join(ROOT, 'figures')
os.makedirs(EXT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
PFX = 'extq_' if QUICK else 'ext_'
SEEDS = list(range(42, 44)) if QUICK else list(range(42, 52))
K_SWEEP = [5, 10, 15, 20, 30, 40]
MODELS = ['Random Forest', 'Decision Tree', 'Logistic Regression', 'Gaussian Naive Bayes', 'Linear SVM']
SPACES = {'Full (79)': None, 'Reduced (20)': 20}
PAL = {'Random Forest': '#1f77b4', 'Decision Tree': '#ff7f0e', 'Logistic Regression': '#2ca02c',
       'Gaussian Naive Bayes': '#d62728', 'Linear SVM': '#9467bd'}
sns.set_theme(style='whitegrid', context='paper', font_scale=1.15)


def log(*a):
    print(*a, flush=True)


def base_clf(name):
    return {'Random Forest': lambda: RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
            'Decision Tree': lambda: DecisionTreeClassifier(max_depth=12, random_state=42),
            'Logistic Regression': lambda: LogisticRegression(max_iter=1000, random_state=42),
            'Gaussian Naive Bayes': lambda: GaussianNB(),
            'Linear SVM': lambda: CalibratedClassifierCV(LinearSVC(random_state=42, max_iter=2000, dual=False))}[name]()


def make_pipe(name, k):
    sel = SelectKBest(chi2, k=k) if k else 'passthrough'
    return Pipeline([('scale', MinMaxScaler()), ('select', sel), ('clf', base_clf(name))])


def metrics(y, yp, ys):
    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    fpr_, tpr_, _ = roc_curve(y, ys)
    return dict(Accuracy=accuracy_score(y, yp) * 100, Precision=precision_score(y, yp) * 100,
                Recall=recall_score(y, yp) * 100, F1=f1_score(y, yp) * 100, FPR=fp / (fp + tn) * 100,
                FNR=fn / (fn + tp) * 100, Specificity=tn / (tn + fp) * 100, MCC=matthews_corrcoef(y, yp),
                ROC_AUC=auc(fpr_, tpr_) * 100, FP=int(fp), FN=int(fn), TP=int(tp), TN=int(tn))


def score_of(pipe, X):
    return pipe.predict_proba(X)[:, 1] if hasattr(pipe, 'predict_proba') else pipe.decision_function(X)


def ci95(v):
    v = np.asarray(v, float); n = len(v)
    m, sd = v.mean(), v.std(ddof=1) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, m - h, m + h


def mcnemar_exact(y, p1, p2):
    c1, c2 = (p1 == y), (p2 == y)
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    pv = 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, pv


# ---------------------------------------------------------------- environment
def record_environment():
    import sklearn, scipy, matplotlib as mpl, psutil
    try:
        import subprocess
        cpu = subprocess.check_output(['powershell', '-NoProfile', '-Command',
                                       '(Get-CimInstance Win32_Processor).Name'], text=True).strip()
        disk = subprocess.check_output(['powershell', '-NoProfile', '-Command',
                                        '(Get-CimInstance Win32_DiskDrive | Select -First 1).Model'], text=True).strip()
    except Exception:
        cpu, disk = platform.processor(), 'unknown'
    env = dict(cpu=cpu, physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(logical=True),
               ram_gb=round(psutil.virtual_memory().total / 2**30, 2), disk=disk, os=platform.platform(),
               python=sys.version.split()[0], scikit_learn=sklearn.__version__, pandas=pd.__version__,
               numpy=np.__version__, scipy=scipy.__version__, matplotlib=mpl.__version__, seaborn=sns.__version__,
               joblib=joblib.__version__, run_timestamp=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(env, open(os.path.join(RES if not QUICK else EXT, 'testbed_environment.json'), 'w'), indent=2)
    log('ENV', env)
    return env


# ---------------------------------------------------------------- main
def main():
    t_all = time.time()
    env = record_environment()
    df = pd.read_csv(os.path.join(ROOT, 'data', 'clean_phishing_benign.csv'))
    feats = [c for c in df.columns if c != 'label']
    X, y = df[feats].values.astype(float), df['label'].values
    log('data', X.shape, np.bincount(y))
    out = {}  # table name -> DataFrame

    # ---- data audit
    dup_rows = int(df.duplicated().sum())
    dup_feat = int(df[feats].duplicated().sum())
    conflicting = int(df[feats].assign(l=y).groupby(feats)['l'].nunique().gt(1).sum()) if dup_feat else 0
    audit = [dict(item='rows', value=len(df)), dict(item='features', value=len(feats)),
             dict(item='benign', value=int((y == 0).sum())), dict(item='phishing', value=int((y == 1).sum())),
             dict(item='exact_duplicate_rows_incl_label', value=dup_rows),
             dict(item='duplicate_feature_vectors', value=dup_feat),
             dict(item='feature_vectors_with_conflicting_labels', value=conflicting),
             dict(item='constant_features', value=int((df[feats].nunique() <= 1).sum()))]
    # train/test duplicate overlap for each seed
    ov = []
    for s in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        trset = set(map(tuple, Xtr))
        ov.append(np.mean([tuple(r) in trset for r in Xte]) * 100)
    audit.append(dict(item='pct_test_rows_with_identical_vector_in_train_mean_over_seeds', value=float(np.mean(ov))))
    audit.append(dict(item='pct_test_rows_with_identical_vector_in_train_seed42', value=float(ov[0])))
    out['data_audit'] = pd.DataFrame(audit)
    log(out['data_audit'])

    # ---- baseline split (seed 42): default models
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    log('split', Xtr.shape, Xte.shape)
    base_rows, fitted, probs = [], {}, {}
    for m in MODELS:
        for sp, k in SPACES.items():
            p = make_pipe(m, k)
            t0 = time.perf_counter(); p.fit(Xtr, ytr); tt = time.perf_counter() - t0
            yp = p.predict(Xte); ys = score_of(p, Xte)
            r = dict(Classifier=m, Feature_Space=sp, Config='default', Train_Time_s=tt, **metrics(yte, yp, ys))
            base_rows.append(r); fitted[(m, sp)] = p; probs[(m, sp)] = (yp, ys)
            log(f'base {m} {sp} acc={r["Accuracy"]:.2f} rec={r["Recall"]:.2f} fn={r["FN"]}')
    out['baseline_seed42'] = pd.DataFrame(base_rows)
    sel42 = fitted[('Random Forest', 'Reduced (20)')].named_steps['select']
    top20 = [feats[i] for i in sel42.get_support(indices=True)]
    chi_df = pd.DataFrame({'Feature': feats, 'Chi2': sel42.scores_, 'p_value': sel42.pvalues_}).sort_values('Chi2', ascending=False)
    chi_df['Selected_k20'] = chi_df.Feature.isin(top20)
    out['chi2_all_features_seed42'] = chi_df.reset_index(drop=True)

    # ---- hyperparameter tuning (train only; scaler+selector inside CV)
    grids = {'Random Forest': {'clf__n_estimators': [100, 200], 'clf__max_depth': [10, 15, None], 'clf__min_samples_leaf': [1, 2]},
             'Decision Tree': {'clf__max_depth': [6, 9, 12, 15, None], 'clf__min_samples_leaf': [1, 2, 5], 'clf__criterion': ['gini', 'entropy']},
             'Logistic Regression': {'clf__C': [0.1, 1, 10, 100]},
             'Gaussian Naive Bayes': {'clf__var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]},
             'Linear SVM': {'clf__estimator__C': [0.1, 1, 10]}}
    if QUICK:
        grids = {m: {k: v[:2] for k, v in g.items()} for m, g in grids.items()}
    tune_rows, tuned, grid_store = [], {}, {}
    cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
    for m in MODELS:
        for sp, k in SPACES.items():
            gs = GridSearchCV(make_pipe(m, k), grids[m], scoring='recall', cv=cv5, n_jobs=1, refit=True)
            gs.fit(Xtr, ytr)
            bp = gs.best_estimator_; yp = bp.predict(Xte); ys = score_of(bp, Xte)
            dflt = out['baseline_seed42'].query('Classifier==@m and Feature_Space==@sp').iloc[0]
            dcv = cross_validate(make_pipe(m, k), Xtr, ytr, scoring='recall', cv=cv5)['test_score'].mean() * 100
            mt = metrics(yte, yp, ys)
            tune_rows.append(dict(Classifier=m, Feature_Space=sp, Best_Params=json.dumps({a.replace('clf__', ''): (None if v is None else v) for a, v in gs.best_params_.items()}, default=str),
                                  Grid_Size=len(gs.cv_results_['params']), CV_Recall_Default=dcv, CV_Recall_Tuned=gs.best_score_ * 100,
                                  Test_Recall_Default=dflt.Recall, Test_Recall_Tuned=mt['Recall'],
                                  Test_Acc_Default=dflt.Accuracy, Test_Acc_Tuned=mt['Accuracy'],
                                  FN_Default=int(dflt.FN), FN_Tuned=mt['FN'], FP_Default=int(dflt.FP), FP_Tuned=mt['FP']))
            tuned[(m, sp)] = bp; grid_store[(m, sp)] = pd.DataFrame(gs.cv_results_)
            log(f'tune {m} {sp} {gs.best_params_} cv={gs.best_score_*100:.2f} test_rec={mt["Recall"]:.2f}')
    out['tuning_summary'] = pd.DataFrame(tune_rows)
    gr = []
    for (m, sp), g in grid_store.items():
        for _, r in g.iterrows():
            gr.append(dict(Classifier=m, Feature_Space=sp, Params=json.dumps(r['params'], default=str),
                           Mean_CV_Recall=r['mean_test_score'] * 100, SD_CV_Recall=r['std_test_score'] * 100))
    out['tuning_grid_all'] = pd.DataFrame(gr)

    # ---- repeated CV score distribution on training partition (5x2)
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    cvrows = []
    for m in MODELS:
        for sp, k in SPACES.items():
            r = cross_validate(make_pipe(m, k), Xtr, ytr, cv=rcv, scoring=['recall', 'f1', 'accuracy'], n_jobs=1)
            for i in range(len(r['test_recall'])):
                cvrows.append(dict(Classifier=m, Feature_Space=sp, Fold=i, Recall=r['test_recall'][i] * 100,
                                   F1=r['test_f1'][i] * 100, Accuracy=r['test_accuracy'][i] * 100))
    cvdf = pd.DataFrame(cvrows); out['cv_scores_5x2'] = cvdf
    cvs = cvdf.groupby(['Classifier', 'Feature_Space']).agg(['mean', 'std']).reset_index()
    cvs.columns = ['_'.join(c).strip('_') for c in cvs.columns]
    out['cv_summary_5x2'] = cvs.drop(columns=[c for c in cvs.columns if c.startswith('Fold')])
    log('cv done')

    # ---- 10-seed repeated evaluation + leakage ablation
    seed_rows, mc_rows, sel_sets, ablation_rows = [], [], {}, []
    for s in SEEDS:
        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        preds = {}
        # leaky: scale + select on all data prior to split
        Xall_sc = MinMaxScaler().fit_transform(X)
        Xall_20 = SelectKBest(chi2, k=20).fit(Xall_sc, y)
        leaky_idx = Xall_20.get_support(indices=True)
        L_tr, L_te, _, _ = train_test_split(Xall_sc, y, test_size=0.2, random_state=s, stratify=y)
        for m in MODELS:
            for sp, k in SPACES.items():
                p = make_pipe(m, k)
                t0 = time.perf_counter(); p.fit(Xs_tr, ys_tr); tt = time.perf_counter() - t0
                yp = p.predict(Xs_te); ysc = score_of(p, Xs_te)
                seed_rows.append(dict(Seed=s, Classifier=m, Feature_Space=sp, Train_Time_s=tt, **metrics(ys_te, yp, ysc)))
                preds[(m, sp)] = yp
                if k:
                    sel_sets.setdefault(s, set(np.where(p.named_steps['select'].get_support())[0]))
                # leaky counterpart (data already scaled/selected globally)
                lc = base_clf(m)
                cols = leaky_idx if k else slice(None)
                lc.fit(L_tr[:, cols], ys_tr); lyp = lc.predict(L_te[:, cols]); lys = score_of(lc, L_te[:, cols])
                lm = metrics(ys_te, lyp, lys)
                ablation_rows.append(dict(Seed=s, Classifier=m, Feature_Space=sp, Protocol='leaky', **lm))
                ablation_rows.append(dict(Seed=s, Classifier=m, Feature_Space=sp, Protocol='zero-leakage',
                                          **metrics(ys_te, yp, ysc)))
        b, c, pv = mcnemar_exact(ys_te, preds[('Random Forest', 'Full (79)')], preds[('Random Forest', 'Reduced (20)')])
        mc_rows.append(dict(Seed=s, RF79_right_RF20_wrong=b, RF79_wrong_RF20_right=c, McNemar_exact_p=pv))
        log('seed', s, 'done')
    sd = pd.DataFrame(seed_rows); out['seed_runs'] = sd
    mets = ['Accuracy', 'Precision', 'Recall', 'F1', 'FPR', 'FNR', 'MCC', 'ROC_AUC', 'Train_Time_s']
    agg = []
    for (m, sp), g in sd.groupby(['Classifier', 'Feature_Space']):
        for mt in mets:
            mean, sdv, lo, hi = ci95(g[mt])
            agg.append(dict(Classifier=m, Feature_Space=sp, Metric=mt, Mean=mean, SD=sdv, CI95_low=lo, CI95_high=hi, N_seeds=len(g)))
    out['seed_summary'] = pd.DataFrame(agg)
    out['mcnemar_per_seed'] = pd.DataFrame(mc_rows)
    # stability of selected features
    allsel = [sorted(v) for v in sel_sets.values()]
    jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in itertools.combinations(allsel, 2)]
    freq = pd.Series(list(itertools.chain(*allsel))).value_counts()
    out['feature_selection_stability'] = pd.DataFrame({'Feature': [feats[i] for i in freq.index],
                                                       'Selected_in_n_seeds': freq.values, 'N_seeds': len(SEEDS),
                                                       'Mean_pairwise_Jaccard': np.mean(jac) if jac else np.nan})
    ab = pd.DataFrame(ablation_rows); out['leakage_ablation_runs'] = ab
    abs_ = []
    for (m, sp), g in ab.groupby(['Classifier', 'Feature_Space']):
        pl = g[g.Protocol == 'leaky'].sort_values('Seed'); pz = g[g.Protocol == 'zero-leakage'].sort_values('Seed')
        for mt in ['Accuracy', 'Recall', 'F1', 'FN']:
            d = pl[mt].values - pz[mt].values
            mean, sdv, lo, hi = ci95(d)
            try:
                wp = stats.wilcoxon(pl[mt].values, pz[mt].values).pvalue
            except Exception:
                wp = np.nan
            abs_.append(dict(Classifier=m, Feature_Space=sp, Metric=mt, Leaky_Mean=pl[mt].mean(), ZeroLeak_Mean=pz[mt].mean(),
                             Inflation_Mean=mean, Inflation_CI95_low=lo, Inflation_CI95_high=hi, Wilcoxon_p=wp))
    out['leakage_ablation_summary'] = pd.DataFrame(abs_)

    # ---- statistical tests RF-79 vs RF-20
    tests = []
    yp79, ys79 = probs[('Random Forest', 'Full (79)')]; yp20, ys20 = probs[('Random Forest', 'Reduced (20)')]
    b, c, pv = mcnemar_exact(yte, yp79, yp20)
    tests.append(dict(Test='McNemar exact (seed 42 test set)', Comparison='RF-79 vs RF-20', Statistic=f'b={b}, c={c}', p_value=pv, N=len(yte)))
    mcs = out['mcnemar_per_seed']
    tests.append(dict(Test='McNemar exact, seeds with p<0.05', Comparison='RF-79 vs RF-20', Statistic=f'{(mcs.McNemar_exact_p<0.05).sum()}/{len(mcs)}', p_value=np.nan, N=len(mcs)))
    a = cvdf.query("Classifier=='Random Forest' and Feature_Space=='Full (79)'").sort_values('Fold')
    r_ = cvdf.query("Classifier=='Random Forest' and Feature_Space=='Reduced (20)'").sort_values('Fold')
    for mt in ['Recall', 'F1', 'Accuracy']:
        try:
            w = stats.wilcoxon(a[mt].values, r_[mt].values)
            tests.append(dict(Test=f'Wilcoxon signed-rank on 5x2 CV {mt}', Comparison='RF-79 vs RF-20', Statistic=w.statistic, p_value=w.pvalue, N=len(a)))
        except Exception as e:
            tests.append(dict(Test=f'Wilcoxon 5x2 CV {mt}', Comparison='RF-79 vs RF-20', Statistic=str(e), p_value=np.nan, N=len(a)))
    sa = sd.query("Classifier=='Random Forest' and Feature_Space=='Full (79)'").sort_values('Seed')
    sr = sd.query("Classifier=='Random Forest' and Feature_Space=='Reduced (20)'").sort_values('Seed')
    for mt in ['Recall', 'Accuracy', 'Train_Time_s']:
        try:
            w = stats.wilcoxon(sa[mt].values, sr[mt].values)
            tests.append(dict(Test=f'Wilcoxon signed-rank across seeds: {mt}', Comparison='RF-79 vs RF-20', Statistic=w.statistic, p_value=w.pvalue, N=len(sa)))
        except Exception as e:
            tests.append(dict(Test=f'Wilcoxon seeds {mt}', Comparison='RF-79 vs RF-20', Statistic=str(e), p_value=np.nan, N=len(sa)))
    dr = sa.Recall.values - sr.Recall.values
    m_, s_, lo, hi = ci95(dr)
    tests.append(dict(Test='Recall loss RF-79 minus RF-20 (pp), mean over seeds', Comparison='H1 (loss <= 1.0 pp)', Statistic=f'mean={m_:.3f}, CI95=[{lo:.3f},{hi:.3f}]',
                      p_value=stats.ttest_1samp(dr, 1.0, alternative='less').pvalue if len(dr) > 1 else np.nan, N=len(dr)))
    out['statistical_tests'] = pd.DataFrame(tests)
    log(out['statistical_tests'])

    # ---- k-sweep (RF, DT) over seeds
    ks = []
    for s in SEEDS:
        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        for m in ['Random Forest', 'Decision Tree']:
            for k in K_SWEEP + [79]:
                p = make_pipe(m, None if k == 79 else k); p.fit(Xs_tr, ys_tr)
                mt = metrics(ys_te, p.predict(Xs_te), score_of(p, Xs_te))
                ks.append(dict(Seed=s, Classifier=m, k=k, Accuracy=mt['Accuracy'], Recall=mt['Recall'], F1=mt['F1'], FN=mt['FN']))
    ksd = pd.DataFrame(ks); out['k_sweep_runs'] = ksd
    kagg = []
    for (m, k), g in ksd.groupby(['Classifier', 'k']):
        for mt in ['Accuracy', 'Recall', 'F1', 'FN']:
            mean, sdv, lo, hi = ci95(g[mt]); kagg.append(dict(Classifier=m, k=k, Metric=mt, Mean=mean, SD=sdv, CI95_low=lo, CI95_high=hi))
    out['k_sweep_summary'] = pd.DataFrame(kagg)
    log('ksweep done')

    # ---- latency profiling (seed 42 default pipelines)
    lat_rows = []
    n_single = 200 if QUICK else 1000
    X1 = [Xte[i:i + 1] for i in range(min(n_single, len(Xte)))]
    big = np.tile(Xte, (int(np.ceil(100000 / len(Xte))), 1))[:100000]
    mdir = os.path.join(EXT, 'models'); os.makedirs(mdir, exist_ok=True)

    def prof(label, m, sp, pipe):
        clf_only = pipe.named_steps['clf']
        Xt = pipe.named_steps['select'].transform(pipe.named_steps['scale'].transform(Xte)) if SPACES[sp] else pipe.named_steps['scale'].transform(Xte)
        for _ in range(50):
            pipe.predict(X1[0])
        ts = []
        for i in range(len(X1)):
            t0 = time.perf_counter_ns(); pipe.predict(X1[i]); ts.append((time.perf_counter_ns() - t0) / 1e3)
        ts = np.array(ts)
        bt = []
        for _ in range(30):
            t0 = time.perf_counter_ns(); clf_only.predict(Xt); bt.append((time.perf_counter_ns() - t0) / 1e3 / len(Xt))
        et = []
        for _ in range(30):
            t0 = time.perf_counter_ns(); pipe.predict(Xte); et.append((time.perf_counter_ns() - t0) / 1e3 / len(Xte))
        b100 = []
        for _ in range(3 if QUICK else 5):
            t0 = time.perf_counter_ns(); pipe.predict(big); b100.append((time.perf_counter_ns() - t0) / 1e9)
        tracemalloc.start(); pipe.predict(Xte); peak = tracemalloc.get_traced_memory()[1] / 1024; tracemalloc.stop()
        path = os.path.join(mdir, f'{label.replace(" ", "_").replace("(", "").replace(")", "")}_{sp[:4]}.joblib')
        joblib.dump(pipe, path, compress=3); size = os.path.getsize(path) / 1024
        joblib.dump(clf_only, path + '.clf', compress=3); csize = os.path.getsize(path + '.clf') / 1024
        os.remove(path + '.clf')
        q1, q3 = np.percentile(ts, [25, 75])
        lat_rows.append(dict(Classifier=label, Feature_Space=sp, Single_URL_Median_us=float(np.median(ts)), Single_URL_IQR_us=float(q3 - q1),
                             Single_URL_P95_us=float(np.percentile(ts, 95)), Batch3074_ModelOnly_Median_us_per_URL=float(np.median(bt)),
                             Batch3074_ModelOnly_IQR_us=float(np.subtract(*np.percentile(bt, [75, 25]))),
                             Batch3074_EndToEnd_Median_us_per_URL=float(np.median(et)),
                             Batch100k_EndToEnd_Median_s=float(np.median(b100)), Batch100k_Throughput_URLs_per_s=float(100000 / np.median(b100)),
                             Peak_Python_Mem_KB_batch3074=float(peak), Model_Size_KB=csize, Pipeline_Size_KB=size,
                             Train_Time_s=float(out['baseline_seed42'].query('Classifier==@m and Feature_Space==@sp').Train_Time_s.iloc[0])))
        log('lat', label, sp, f'{np.median(ts):.1f}us single')
        return ts

    single_samples = {}
    for m in MODELS:
        for sp in SPACES:
            pipe = copy.deepcopy(fitted[(m, sp)])
            if m == 'Random Forest':
                p1 = copy.deepcopy(pipe); p1.set_params(clf__n_jobs=1)
                single_samples[(m + ' (n_jobs=1)', sp)] = prof(m + ' (n_jobs=1)', m, sp, p1)
                single_samples[(m + ' (n_jobs=-1)', sp)] = prof(m + ' (n_jobs=-1)', m, sp, pipe)
            else:
                single_samples[(m, sp)] = prof(m, m, sp, pipe)
    lat = pd.DataFrame(lat_rows)
    # S2 emulation: single-core affinity
    try:
        import psutil
        proc = psutil.Process(); orig = proc.cpu_affinity(); proc.cpu_affinity([orig[0]])
        s2 = []
        for m in ['Random Forest', 'Decision Tree']:
            for sp in SPACES:
                p1 = copy.deepcopy(fitted[(m, sp)])
                if m == 'Random Forest': p1.set_params(clf__n_jobs=1)
                for _ in range(50): p1.predict(X1[0])
                ts = []
                for i in range(len(X1)):
                    t0 = time.perf_counter_ns(); p1.predict(X1[i]); ts.append((time.perf_counter_ns() - t0) / 1e3)
                t0 = time.perf_counter_ns(); p1.predict(big); tb = (time.perf_counter_ns() - t0) / 1e9
                s2.append(dict(Classifier=m + (' (n_jobs=1)' if m == 'Random Forest' else ''), Feature_Space=sp, Scenario='S2-emulated single-core affinity',
                               Single_URL_Median_us=float(np.median(ts)), Single_URL_IQR_us=float(np.subtract(*np.percentile(ts, [75, 25]))),
                               Batch100k_EndToEnd_s=tb, Throughput_URLs_per_s=100000 / tb))
        proc.cpu_affinity(orig)
        out['latency_scenario_S2_emulated'] = pd.DataFrame(s2)
    except Exception as e:
        log('S2 emulation skipped', e)
    # Mann-Whitney on single URL timing RF-79 vs RF-20
    for lab in ['Random Forest (n_jobs=1)', 'Random Forest (n_jobs=-1)', 'Decision Tree']:
        mw = stats.mannwhitneyu(single_samples[(lab, 'Full (79)')], single_samples[(lab, 'Reduced (20)')])
        lat.loc[(lat.Classifier == lab) & (lat.Feature_Space == 'Reduced (20)'), 'MannWhitney_p_vs_Full_single_URL'] = mw.pvalue
    out['latency_profile'] = lat

    # ---- LREI + Pareto (primary classifiers; RF = n_jobs=1 variant for single-URL)
    rec = out['baseline_seed42'].set_index(['Classifier', 'Feature_Space'])
    L = []
    for _, r in lat.iterrows():
        if r.Classifier == 'Random Forest (n_jobs=-1)':
            continue
        base = 'Random Forest' if r.Classifier.startswith('Random Forest') else r.Classifier
        recall = rec.loc[(base, r.Feature_Space), 'Recall'] / 100.0
        fn = rec.loc[(base, r.Feature_Space), 'FN']
        L.append(dict(Classifier=base, Feature_Space=r.Feature_Space, Recall=recall, FN=fn,
                      Single_URL_Latency_us=r.Single_URL_Median_us, Batch_ModelOnly_Latency_us=r.Batch3074_ModelOnly_Median_us_per_URL,
                      Size_KB=r.Model_Size_KB,
                      LREI_single=recall / (r.Single_URL_Median_us * np.sqrt(r.Model_Size_KB)),
                      LREI_batch=recall / (r.Batch3074_ModelOnly_Median_us_per_URL * np.sqrt(r.Model_Size_KB))))
    ld = pd.DataFrame(L)
    ld['LREI_single_rel_to_best'] = ld.LREI_single / ld.LREI_single.max()
    ld['LREI_batch_rel_to_best'] = ld.LREI_batch / ld.LREI_batch.max()
    ld['LREI_single_rank'] = ld.LREI_single.rank(ascending=False).astype(int)
    ld['LREI_batch_rank'] = ld.LREI_batch.rank(ascending=False).astype(int)

    def nondom(df_, lcol):
        flags = []
        for i, a_ in df_.iterrows():
            dom = ((df_[lcol] <= a_[lcol]) & (df_.FN <= a_.FN) & ((df_[lcol] < a_[lcol]) | (df_.FN < a_.FN))).any()
            flags.append(not dom)
        return flags
    ld['Pareto_nondominated_single(latency,FN)'] = nondom(ld, 'Single_URL_Latency_us')
    ld['Pareto_nondominated_batch(latency,FN)'] = nondom(ld, 'Batch_ModelOnly_Latency_us')
    out['lrei_pareto'] = ld

    # ---- calibration + PR/ROC data, FN forensics
    calrows = []
    for key in [('Random Forest', 'Full (79)'), ('Random Forest', 'Reduced (20)'), ('Logistic Regression', 'Reduced (20)'),
                ('Linear SVM', 'Reduced (20)'), ('Decision Tree', 'Reduced (20)'), ('Gaussian Naive Bayes', 'Reduced (20)')]:
        pr = probs[key][1]
        pr = pr if pr.min() >= 0 and pr.max() <= 1 else 1 / (1 + np.exp(-pr))
        fp_, mp_ = calibration_curve(yte, pr, n_bins=10, strategy='quantile')
        bins = np.quantile(pr, np.linspace(0, 1, 11)); idx = np.clip(np.digitize(pr, bins[1:-1]), 0, 9)
        ece = sum((idx == b).sum() / len(pr) * abs(yte[idx == b].mean() - pr[idx == b].mean()) for b in range(10) if (idx == b).any())
        calrows.append(dict(Classifier=key[0], Feature_Space=key[1], Brier=brier_score_loss(yte, pr), ECE=ece,
                            AvgPrecision=average_precision_score(yte, pr) * 100))
    out['calibration_summary'] = pd.DataFrame(calrows)
    rf20 = fitted[('Random Forest', 'Reduced (20)')]
    fnmask = (probs[('Random Forest', 'Reduced (20)')][0] == 0) & (yte == 1)
    tpmask = (probs[('Random Forest', 'Reduced (20)')][0] == 1) & (yte == 1)
    tnmask = (probs[('Random Forest', 'Reduced (20)')][0] == 0) & (yte == 0)
    fpmask = (probs[('Random Forest', 'Reduced (20)')][0] == 1) & (yte == 0)
    fr = []
    for f in ['urlLen', 'domainlength', 'pathLength', 'Entropy_URL', 'URL_DigitCount', 'NumberofDotsinURL', 'domainUrlRatio', 'delimeter_path', 'ldl_url', 'dld_url']:
        j = feats.index(f)
        fr.append(dict(Feature=f, FN_median=np.median(Xte[fnmask, j]), TP_median=np.median(Xte[tpmask, j]),
                       TN_median=np.median(Xte[tnmask, j]), FP_median=np.median(Xte[fpmask, j]) if fpmask.any() else np.nan,
                       MannWhitney_p_FN_vs_TP=stats.mannwhitneyu(Xte[fnmask, j], Xte[tpmask, j]).pvalue))
    out['fn_forensics_rf20_seed42'] = pd.DataFrame(fr)
    both_wrong = int(((probs[('Random Forest', 'Full (79)')][0] != yte) & (probs[('Random Forest', 'Reduced (20)')][0] != yte) & (yte == 1)).sum())
    out['fn_overlap'] = pd.DataFrame([dict(item='FN_RF79', value=int(((probs[('Random Forest', 'Full (79)')][0] == 0) & (yte == 1)).sum())),
                                      dict(item='FN_RF20', value=int(fnmask.sum())), dict(item='FN_both', value=both_wrong)])

    # ---- correlation of selected features (train, scaled not needed)
    sel_idx = [feats.index(f) for f in top20]
    corr = pd.DataFrame(Xtr[:, sel_idx], columns=top20).corr(method='spearman')
    out['corr_top20_spearman'] = corr.reset_index().rename(columns={'index': 'Feature'})
    iu = np.triu_indices(20, 1)
    hi_pairs = [(top20[i], top20[j], corr.iloc[i, j]) for i, j in zip(*iu) if abs(corr.iloc[i, j]) >= 0.9]
    out['high_corr_pairs_abs_ge_0.9'] = pd.DataFrame(hi_pairs, columns=['Feature_A', 'Feature_B', 'Spearman'])

    # ---- save tables
    for k_, v in out.items():
        v.to_csv(os.path.join(EXT, f'{k_}.csv'), index=False)
    log('tables saved')

    # ================================================================ FIGURES
    def save(name):
        plt.tight_layout(); plt.savefig(os.path.join(FIG, PFX + name + '.png'), dpi=300, bbox_inches='tight'); plt.close()

    # F1 violin/box of CV recall
    cvdf['Model'] = cvdf.Classifier.str.replace('Gaussian Naive Bayes', 'GNB').str.replace('Logistic Regression', 'LR').str.replace('Random Forest', 'RF').str.replace('Decision Tree', 'DT').str.replace('Linear SVM', 'SVM')
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, mt in zip(axs, ['Recall', 'F1']):
        sns.violinplot(data=cvdf, x='Model', y=mt, hue='Feature_Space', split=True, inner=None, ax=ax, palette=['#4c78a8', '#59a14f'], cut=0, linewidth=0.8)
        sns.stripplot(data=cvdf, x='Model', y=mt, hue='Feature_Space', dodge=True, ax=ax, color='k', size=3, alpha=.6, legend=False)
        ax.set_title(f'5x2 stratified CV {mt} (%) on training partition'); ax.set_xlabel('')
    axs[0].legend(title='Feature space', loc='lower left'); axs[1].get_legend().remove()
    save('01_cv_violin')

    # F2 clustered correlation heatmap
    link = hierarchy.linkage(1 - corr.abs().values[np.triu_indices(20, 1)], 'average')
    order = hierarchy.leaves_list(link); cc = corr.iloc[order, order]
    plt.figure(figsize=(9.5, 8)); sns.heatmap(cc, cmap='vlag', vmin=-1, vmax=1, annot=True, fmt='.1f', annot_kws={'size': 6}, cbar_kws={'label': 'Spearman rho'})
    plt.title('Spearman correlation of the 20 chi-square-selected features\n(hierarchically clustered, training partition, seed 42)')
    save('02_corr_heatmap_clustered')

    # F3 radar
    cats = ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'ROC_AUC']
    ang = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist(); ang += ang[:1]
    plt.figure(figsize=(8, 8)); ax = plt.subplot(111, polar=True)
    for m in MODELS:
        r = rec.loc[(m, 'Reduced (20)')]; v = [r[c] for c in cats] + [r[cats[0]]]
        ax.plot(ang, v, color=PAL[m], lw=2, label=f'{m} (20)'); ax.fill(ang, v, color=PAL[m], alpha=.05)
    r = rec.loc[('Random Forest', 'Full (79)')]; v = [r[c] for c in cats] + [r[cats[0]]]
    ax.plot(ang, v, 'k--', lw=1.5, label='Random Forest (79)')
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(cats); ax.set_ylim(60, 100); ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)
    ax.set_title('Reduced-space performance profile (seed 42 test set)', pad=20)
    save('03_radar')

    # F4 calibration
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for key in [('Random Forest', 'Full (79)'), ('Random Forest', 'Reduced (20)'), ('Logistic Regression', 'Reduced (20)'), ('Linear SVM', 'Reduced (20)'), ('Decision Tree', 'Reduced (20)')]:
        pr = probs[key][1]; pr = pr if pr.min() >= 0 and pr.max() <= 1 else 1 / (1 + np.exp(-pr))
        fp_, mp_ = calibration_curve(yte, pr, n_bins=10, strategy='quantile')
        axs[0].plot(mp_, fp_, 'o-', label=f'{key[0]} ({key[1][-3:-1]})')
        p_, r_, _ = precision_recall_curve(yte, pr); axs[1].plot(r_, p_, label=f'{key[0]} ({key[1][-3:-1]})')
    axs[0].plot([0, 1], [0, 1], 'k:'); axs[0].set_xlabel('Mean predicted probability'); axs[0].set_ylabel('Observed phishing fraction'); axs[0].set_title('Reliability diagram (10 quantile bins)'); axs[0].legend(fontsize=8)
    axs[1].set_xlabel('Recall'); axs[1].set_ylabel('Precision'); axs[1].set_ylim(0.85, 1.005); axs[1].set_title('Precision-recall curves'); axs[1].legend(fontsize=8, loc='lower left')
    save('04_calibration_pr')

    # F5 Pareto
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, lcol, flag, ttl in [(axs[0], 'Single_URL_Latency_us', 'Pareto_nondominated_single(latency,FN)', 'Single-URL end-to-end latency'),
                                (axs[1], 'Batch_ModelOnly_Latency_us', 'Pareto_nondominated_batch(latency,FN)', 'Batch per-URL model-only latency')]:
        for _, r in ld.iterrows():
            ax.scatter(r[lcol], r.FN, s=120 if r[flag] else 60, c=PAL[r.Classifier], marker='o' if r.Feature_Space.startswith('Full') else 's',
                       edgecolors='k', linewidths=2 if r[flag] else .5, zorder=3)
            ax.annotate(f"{r.Classifier.split()[0][:3]}-{r.Feature_Space[-3:-1]}", (r[lcol], r.FN), xytext=(4, 4), textcoords='offset points', fontsize=7)
        nd = ld[ld[flag]].sort_values(lcol); ax.step(nd[lcol], nd.FN, where='post', color='grey', ls='--')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(ttl + ' (us, log)'); ax.set_ylabel('False negatives on test set (log)'); ax.set_title(ttl + '\n(bold edge = Pareto non-dominated; circle=79, square=20)')
    save('05_pareto')

    # F6 k-sweep
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, mt in zip(axs, ['Recall', 'Accuracy']):
        for m in ['Random Forest', 'Decision Tree']:
            g = out['k_sweep_summary'].query("Classifier==@m and Metric==@mt").sort_values('k')
            ax.errorbar(g.k, g.Mean, yerr=[g.Mean - g.CI95_low, g.CI95_high - g.Mean], marker='o', capsize=3, label=m, color=PAL[m])
        ax.axvline(20, color='grey', ls=':'); ax.set_xlabel('k (features kept; 79 = all)'); ax.set_ylabel(mt + ' (%)'); ax.set_title(f'{mt} vs k, mean and 95% CI over {len(SEEDS)} seeds'); ax.legend()
    save('06_k_sweep')

    # F7 leakage ablation paired bars
    sub = ab[(ab.Feature_Space == 'Reduced (20)')].groupby(['Classifier', 'Protocol']).Accuracy.agg(['mean', 'std']).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.8)); w = .38
    for i, pcl in enumerate(['zero-leakage', 'leaky']):
        g = sub[sub.Protocol == pcl].set_index('Classifier').reindex(MODELS)
        ax.bar(np.arange(5) + (i - .5) * w, g['mean'], w, yerr=g['std'], capsize=3, label=pcl, color=['#59a14f', '#e15759'][i])
    ax.set_xticks(range(5)); ax.set_xticklabels(MODELS, rotation=15); ax.set_ylim(75, 100); ax.set_ylabel('Accuracy (%), reduced space'); ax.legend(); ax.set_title(f'Leakage ablation: global scaling+selection vs zero-leakage ({len(SEEDS)} seeds, mean +/- SD)')
    save('07_leakage_ablation')

    # F8 tuning heatmap RF
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, sp in zip(axs, SPACES):
        g = grid_store[('Random Forest', sp)].copy()
        g['depth'] = g.param_clf__max_depth.astype(str); g['n_est'] = g.param_clf__n_estimators.astype(int)
        pv = g.groupby(['depth', 'n_est']).mean_test_score.max().unstack() * 100
        sns.heatmap(pv, annot=True, fmt='.2f', cmap='viridis', ax=ax, cbar_kws={'label': 'CV recall (%)'}); ax.set_title(f'RF tuning, {sp} (best over min_samples_leaf)')
    save('08_tuning_heatmap')

    # F9 FN forensics
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    grp = np.where(fnmask, 'FN', np.where(tpmask, 'TP', np.where(tnmask, 'TN', 'FP')))
    for ax, f in zip(axs, ['urlLen', 'Entropy_URL', 'URL_DigitCount', 'domainUrlRatio']):
        sns.boxplot(x=grp, y=Xte[:, feats.index(f)], order=['TN', 'FP', 'FN', 'TP'], ax=ax, palette='Set2', showfliers=False); ax.set_title(f); ax.set_xlabel('')
    plt.suptitle('RF-20 error forensics: feature distributions by outcome (seed 42 test set)', y=1.03)
    save('09_fn_forensics')

    # F10 ROC (zoom) + selection stability
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for m in MODELS:
        for sp, ls in [('Full (79)', '-'), ('Reduced (20)', '--')]:
            f_, t_, _ = roc_curve(yte, probs[(m, sp)][1]); axs[0].plot(f_, t_, ls, color=PAL[m], label=f'{m} ({sp[-3:-1]})')
    axs[0].set_xlim(0, .15); axs[0].set_ylim(.8, 1.003); axs[0].set_xlabel('FPR'); axs[0].set_ylabel('TPR'); axs[0].set_title('ROC (zoomed to FPR <= 0.15)'); axs[0].legend(fontsize=7, loc='lower right')
    st = out['feature_selection_stability'].sort_values('Selected_in_n_seeds')
    axs[1].hlines(st.Feature, 0, st.Selected_in_n_seeds, color='#4c78a8'); axs[1].plot(st.Selected_in_n_seeds, st.Feature, 'o', color='#4c78a8')
    axs[1].set_xlabel(f'Seeds (of {len(SEEDS)}) in which the feature is in the top 20'); axs[1].set_title('Chi-square selection stability'); axs[1].tick_params(axis='y', labelsize=6)
    save('10_roc_zoom_stability')

    # F11 latency profile
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    lp = lat.copy(); lp['label'] = lp.Classifier.str.replace('Random Forest', 'RF').str.replace('Decision Tree', 'DT').str.replace('Logistic Regression', 'LR').str.replace('Gaussian Naive Bayes', 'GNB').str.replace('Linear SVM', 'SVM')
    piv = lp.pivot(index='label', columns='Feature_Space', values='Single_URL_Median_us'); iqr = lp.pivot(index='label', columns='Feature_Space', values='Single_URL_IQR_us')
    piv.plot.bar(ax=axs[0], yerr=iqr.values.T / 2 if False else None, logy=True, color=['#4c78a8', '#59a14f']); axs[0].set_ylabel('Median single-URL latency (us, log)'); axs[0].set_title('Single-URL end-to-end latency'); axs[0].tick_params(axis='x', rotation=30)
    piv2 = lp.pivot(index='label', columns='Feature_Space', values='Batch100k_Throughput_URLs_per_s')
    piv2.plot.bar(ax=axs[1], logy=True, color=['#4c78a8', '#59a14f']); axs[1].set_ylabel('URLs per second (100k batch, log)'); axs[1].set_title('Batch throughput (end-to-end)'); axs[1].tick_params(axis='x', rotation=30)
    save('11_latency_profile')

    # ---- freeze single source of truth
    if not QUICK:
        rows = []
        for tname, tdf in out.items():
            if tname in ('corr_top20_spearman', 'tuning_grid_all', 'k_sweep_runs', 'seed_runs', 'leakage_ablation_runs', 'cv_scores_5x2'):
                continue
            for i, r in tdf.reset_index(drop=True).iterrows():
                key = '|'.join(str(r[c]) for c in tdf.columns if tdf[c].dtype == object or c in ('k', 'Seed', 'Feature_Space', 'Metric'))
                for c in tdf.columns:
                    if np.issubdtype(tdf[c].dtype, np.number) and c not in ('k', 'Seed'):
                        rows.append(dict(table=tname, row=i, row_key=key, metric=c, value=r[c]))
        fr_ = pd.DataFrame(rows)
        path = os.path.join(RES, 'FROZEN_results_v1.csv'); fr_.to_csv(path, index=False)
        h = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        open(path.replace('.csv', '.sha256'), 'w').write(f'{h}  FROZEN_results_v1.csv\n')
        log('FROZEN', path, h)
    log(f'TOTAL {time.time()-t_all:.0f}s')


if __name__ == '__main__':
    main()
