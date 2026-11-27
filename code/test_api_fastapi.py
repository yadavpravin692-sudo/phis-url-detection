"""Start the FastAPI service on localhost, send real HTTP requests, record round-trip latency."""
import os, sys, time, json, subprocess, urllib.request, urllib.error, statistics
OP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
port = 8765
proc = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'api_fastapi:app', '--host', '127.0.0.1', '--port', str(port), '--ws', 'none', '--log-level', 'warning'], cwd=SRC, stderr=subprocess.PIPE)
base = 'http://127.0.0.1:%d' % port
t_start = time.perf_counter()
for _ in range(300):
    try:
        OP.open(base + '/health', timeout=1); break
    except Exception:
        if proc.poll() is not None:
            print(proc.stderr.read().decode()[-1500:]); sys.exit(1)
        time.sleep(0.2)
startup = time.perf_counter() - t_start


def post(url):
    req = urllib.request.Request(base + '/predict', json.dumps({'url': url}).encode(), {'Content-Type': 'application/json'})
    t = time.perf_counter(); r = json.load(OP.open(req)); return r, (time.perf_counter() - t) * 1e3


try:
    urls = ['https://www.uws.ac.uk/current-students/student-portal/', 'http://192.168.1.105/bankofamerica/secure-login/update-credentials.html',
            'http://paypal-account-verification-login-portal.secure-update-cmd.net/cgi-bin/login.php?ssl=true']
    for u in urls:
        r, ms = post(u); print(r['verdict'], r['p_phishing'], u[:60], '%.1f ms' % ms)
    lat = [post(urls[i % 3])[1] for i in range(300)]
    s = sorted(lat)
    row = {'startup_s_to_health_ok': round(startup, 2), 'n_requests': len(lat), 'median_ms': round(statistics.median(lat), 2),
           'p95_ms': round(s[int(0.95 * len(s)) - 1], 2), 'max_ms': round(max(lat), 2)}
    pd.DataFrame([row]).to_csv(os.path.join(ROOT, 'results', 'extended', 'fastapi_latency.csv'), index=False)
    print(row)
    bad = urllib.request.Request(base + '/predict', b'{"x":1}', {'Content-Type': 'application/json'})
    try:
        OP.open(bad)
    except urllib.error.HTTPError as e:
        print('malformed request ->', e.code)
finally:
    proc.terminate()


