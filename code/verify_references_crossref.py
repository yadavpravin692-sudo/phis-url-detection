"""Verify every DOI in the Mendeley bib against Crossref metadata (read-only lookups).

Writes references/crossref_check.json with the metadata Crossref returns, so that
verified bib/RIS entries can be built from the registry record rather than typed by hand.
"""
import json, re, sys, time, urllib.request, urllib.parse, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
bib = (ROOT / "references" / "mendeley_citations.bib").read_text(encoding="utf-8", errors="replace")
entries = re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, flags=re.S)
extra = {  # DOIs of items that are not in the user's bib
    "kalabarige_2023": "10.1109/ACCESS.2023.3293649",
    "pedregosa_2011": None, "rfc3986": None,
}
out = {}
UA = "dissertation-reference-check (mailto:none)"

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

todo = {}
for key, body in entries:
    m = re.search(r"doi\s*=\s*\{([^}]+)\}", body)
    todo[key] = (m.group(1) if m else None, re.search(r"title\s*=\s*\{([^}]+)\}", body).group(1))
for k, d in extra.items():
    if d:
        todo[k] = (d, "")

for key, (doi, title) in todo.items():
    rec = {"bib_title": title, "doi": doi}
    try:
        if doi:
            msg = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))["message"]
            rec["status"] = "doi_found"
            rec["cr_title"] = (msg.get("title") or [""])[0]
            rec["cr_authors"] = [f"{a.get('family','')}, {a.get('given','')}" for a in msg.get("author", [])]
            rec["cr_container"] = (msg.get("container-title") or [""])[0]
            rec["cr_year"] = (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]
            rec["cr_volume"] = msg.get("volume"); rec["cr_issue"] = msg.get("issue")
            rec["cr_pages"] = msg.get("page") or msg.get("article-number")
            rec["cr_publisher"] = msg.get("publisher")
        else:
            rec["status"] = "no_doi"
    except Exception as e:  # DOI not registered or network error
        rec["status"] = "doi_error: %s" % e
        try:
            q = get("https://api.crossref.org/works?rows=2&query.bibliographic=" + urllib.parse.quote(title))
            rec["search_hits"] = [{"doi": i.get("DOI"), "title": (i.get("title") or [""])[0],
                                   "authors": [a.get("family", "") for a in i.get("author", [])][:4]}
                                  for i in q["message"]["items"]]
        except Exception as e2:
            rec["search_error"] = str(e2)
    out[key] = rec
    print(key, rec["status"], flush=True)
    time.sleep(0.3)

(ROOT / "references" / "crossref_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
