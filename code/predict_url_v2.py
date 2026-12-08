"""predict_url_v2.py - edge inference demonstrator (replaces the approximate extractor of predict_url.py).

Differences from predict_url.py (which is left untouched):
  * computes exactly the 20 chi-square-selected columns, in the dataset's column order
    (the order SelectKBest emits, NOT the chi-square rank order);
  * applies the training-partition MinMax scaling (saved as scaler_redu20.joblib, fitted on the
    seed-42 training split);
  * loads the saved RF-20 / DT-20 models and prints verdict, probability, extraction and inference latency.

Feature definitions follow the ISCX-URL2016 column names, but the raw URLs are not in the cleaned CSV,
so confidence per feature is recorded in FEATURE_CONFIDENCE and documented in Chapter 4.
"""
import os, re, sys, time, math
import numpy as np
import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = (
    os.path.join(ROOT, 'models')
    if os.path.exists(os.path.join(ROOT, 'models', 'random_forest_redu.joblib'))
    else os.path.join(ROOT, 'results', 'saved_models')
)

# Dataset column order of the 20 selected features (as emitted by SelectKBest.get_support).
FEATURES = ['domain_token_count', 'path_token_count', 'longdomaintokenlen', 'tld', 'charcompvowels',
            'ldl_url', 'ldl_path', 'dld_url', 'dld_path', 'domainlength', 'pathurlRatio', 'domainUrlRatio',
            'pathDomainRatio', 'NumberofDotsinURL', 'Extension_LetterCount', 'LongestPathTokenLength',
            'delimeter_Domain', 'delimeter_path', 'SymbolCount_Domain', 'Entropy_Afterpath']
FEATURE_CONFIDENCE = {
    'domainlength': 'high (checked: ratios in the dataset imply len(domain)+len(path)+len(scheme)=len(url))',
    'domainUrlRatio': 'high (same check)', 'pathurlRatio': 'high (same check)',
    'pathDomainRatio': 'high (same check)',
    'domain_token_count': 'high (dataset: always = dots in domain + 1)',
    'SymbolCount_Domain': 'high (dataset: always = tokens - 1, i.e. dots in domain)',
    'tld': 'dataset quirk: column equals domain_token_count in all 15,367 rows; reproduced as such',
    'NumberofDotsinURL': 'medium', 'delimeter_Domain': 'medium (hyphen/underscore in domain)',
    'delimeter_path': 'low (delimiter set not documented)',
    'path_token_count': 'low (tokeniser not documented)', 'LongestPathTokenLength': 'low (tokeniser)',
    'longdomaintokenlen': 'medium', 'ldl_url': 'low (letter-digit-letter counting rule)',
    'ldl_path': 'low', 'dld_url': 'low (digit-letter-digit counting rule)', 'dld_path': 'low',
    'charcompvowels': 'low (scope: whole URL assumed)',
    'Extension_LetterCount': 'low (-1 when no extension; letters of file name assumed)',
    'Entropy_Afterpath': 'low (-1 when no query; normalisation unknown)',
}
DELIMS_PATH = set('/-_?=&;#.')
TOKEN_SPLIT = re.compile(r'[/\-_.?=&;#]+')
VOWELS = set('aeiouAEIOU')


def split_url(url):
    u = url.strip()
    m = re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', u)
    scheme = m.group(0) if m else ''
    rest = u[len(scheme):]
    i = rest.find('/')
    domain, path = (rest, '') if i < 0 else (rest[:i], rest[i:])
    return u, scheme, domain, path


def _entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum((s.count(c) / n) * math.log2(s.count(c) / n) for c in set(s))


def _count_pattern(s, kind):
    pat = r'(?=[A-Za-z][0-9][A-Za-z])' if kind == 'ldl' else r'(?=[0-9][A-Za-z][0-9])'
    return len(re.findall(pat, s))


def extract_features(url):
    u, scheme, domain, path = split_url(url)
    n, dl, pl = max(len(u), 1), len(domain), len(path)
    toks = domain.split('.')
    query = path.split('?', 1)[1] if '?' in path else ''
    last = path.rsplit('/', 1)[-1].split('?', 1)[0]
    ext = last.rsplit('.', 1)[1] if '.' in last else ''
    ptoks = [t for t in TOKEN_SPLIT.split(path) if t]
    ent = _entropy(query)
    f = {
        'domain_token_count': len(toks), 'tld': len(toks), 'SymbolCount_Domain': domain.count('.'),
        'delimeter_Domain': domain.count('-') + domain.count('_'),
        'delimeter_path': sum(c in DELIMS_PATH for c in path),
        'NumberofDotsinURL': u.count('.'),
        'pathurlRatio': pl / n, 'domainUrlRatio': dl / n, 'pathDomainRatio': pl / max(dl, 1),
        'ldl_url': _count_pattern(u, 'ldl'), 'ldl_path': _count_pattern(path, 'ldl'),
        'dld_url': _count_pattern(u, 'dld'), 'dld_path': _count_pattern(path, 'dld'),
        'LongestPathTokenLength': max((len(t) for t in ptoks), default=0),
        'longdomaintokenlen': max((len(t) for t in toks), default=0),
        'Extension_LetterCount': sum(c.isalpha() for c in last) if ext else -1,
        'charcompvowels': sum(c in VOWELS for c in u),
        'path_token_count': len(ptoks), 'domainlength': dl,
        'Entropy_Afterpath': (ent / math.log2(len(set(query))) if len(set(query)) > 1 else 0.0) if query else -1.0,
    }
    return f


def vectorise(url):
    f = extract_features(url)
    return np.array([[f[k] for k in FEATURES]], dtype=float)


def load(model_name='random_forest_redu'):
    scaler = joblib.load(os.path.join(MODELS, 'scaler_redu20.joblib'))
    model = joblib.load(os.path.join(MODELS, model_name + '.joblib'))
    if hasattr(model, 'set_params') and 'n_jobs' in model.get_params():
        model.set_params(n_jobs=1)
    return scaler, model


def classify(urls, model_name='random_forest_redu'):
    scaler, model = load(model_name)
    print('=' * 78)
    print('Lightweight phishing-URL inference v2  |  model: %s  |  20 features, scaled' % model_name)
    print('NOTE: feature definitions are partly unverified (see Chapter 4, Table 4.6); '
          'verdicts are illustrative, not measured accuracy.')
    print('=' * 78)
    for url in urls:
        t0 = time.perf_counter()
        x = vectorise(url)
        t1 = time.perf_counter()
        xs = scaler.transform(x)
        p = model.predict_proba(xs)[0]
        t2 = time.perf_counter()
        label = int(p[1] >= 0.5)
        print('URL      :', url)
        print('Verdict  : %s  (P(phishing) = %.3f)' % ('PHISHING' if label else 'BENIGN', p[1]))
        print('Latency  : extraction %.1f us, scale+predict %.1f us' % ((t1 - t0) * 1e6, (t2 - t1) * 1e6))
        print('-' * 78)


if __name__ == '__main__':
    classify(sys.argv[1:] or [
        'https://www.google.com/search?q=machine+learning+security',
        'http://paypal-account-verification-login-portal.secure-update-cmd.net/cgi-bin/login.php?ssl=true',
        'https://www.uws.ac.uk/current-students/student-portal/',
        'http://192.168.1.105/bankofamerica/secure-login/update-credentials.html'])
