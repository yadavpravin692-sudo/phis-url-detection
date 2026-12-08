"""Local FastAPI inference service wrapping predict_url_v2 (Objective 7).

Run:  python -m uvicorn api_fastapi:app --host 127.0.0.1 --port 8000   (from the src folder)
Bound to localhost only; not exposed online.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI
from pydantic import BaseModel
import predict_url_v2 as p2

app = FastAPI(title='Lightweight phishing URL detector (demonstrator)', version='1.0')
MODELS = {}


def get(name):
    if name not in MODELS:
        MODELS[name] = p2.load(name)
    return MODELS[name]


class Req(BaseModel):
    url: str
    model: str = 'random_forest_redu'


@app.on_event('startup')
def warm():
    get('random_forest_redu')


@app.get('/health')
def health():
    return {'status': 'ok', 'models_loaded': list(MODELS)}


@app.post('/predict')
def predict(r: Req):
    scaler, model = get(r.model)
    t0 = time.perf_counter()
    x = p2.vectorise(r.url)
    t1 = time.perf_counter()
    prob = float(model.predict_proba(scaler.transform(x))[0][1])
    t2 = time.perf_counter()
    return {'url': r.url, 'model': r.model, 'verdict': 'phishing' if prob >= 0.5 else 'benign',
            'p_phishing': round(prob, 4), 'extraction_us': round((t1 - t0) * 1e6, 1),
            'predict_us': round((t2 - t1) * 1e6, 1),
            'caveat': 'Illustrative: some features are unverified against the dataset extractor (Chapter 4).'}
