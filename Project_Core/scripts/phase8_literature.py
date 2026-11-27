"""Phase 8 dated literature searches (Crossref works API and the arXiv API; metadata only, no paywalled text).

    python Project_Core/scripts/phase8_literature.py

Writes Runs/phase8_literature/<stamp>_phase8_literature_<id>/ with every query, its URL, hit count and the
returned records (title, authors, venue, year, type, DOI). Journal candidates for the Assignment 3 base paper
are journal articles published 2025-2026; quartiles must be checked by the group on SCImago. The Crossref
request carries a generic client name and no personal contact details.
"""

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from face_unlearning.artifacts import Run

UA = {"User-Agent": "research-literature-check/1.0"}
JOURNAL_QUERIES = [
    "face identity unlearning",
    "machine unlearning face recognition",
    "face recognition unlearning identity forgetting",
    "unlearning deep metric learning retrieval",
    "machine unlearning retain set size",
    "machine unlearning embedding representation forgetting",
    "class unlearning repair retained data",
]
CLAIM_QUERIES = {  # Phase 8 prompt, work item 3
    "margin saturation in few-sample dispersion or unlearning": "unlearning dispersion margin few samples",
    "retain-set size saturation for embedding models": "machine unlearning small retain set embedding",
    "proxy-retain repair": "machine unlearning proxy retain data surrogate",
    "post-hoc attacks on retrieval unlearning": "unlearning relearning attack representation probe",
}
ARXIV = {
    "OrthoGrad": "2503.02312", "Ha et al. Spotter / prototypical relearning": "2506.01318",
    "Lee et al. contrastive bound": "2506.09781", "Dolgova and Stich": "2605.31317",
    "GRACE": "2608.28361", "DECAF": "2607.23934", "Neural-collapse class means": "2604.08271",
    "Zakharov (arXiv version of base method)": "2512.13317",
}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def crossref(query, journal_only, rows=25):
    params = {"query.bibliographic": query, "rows": rows,
              "select": "DOI,title,author,container-title,issued,type,publisher"}
    filt = ["from-pub-date:2025-01-01", "until-pub-date:2026-12-31"]
    if journal_only:
        filt.append("type:journal-article")
    params["filter"] = ",".join(filt)
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    body = json.loads(get(url))["message"]
    recs = []
    for it in body["items"]:
        recs.append({"doi": it.get("DOI"), "title": (it.get("title") or [""])[0],
                     "authors": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in it.get("author", [])],
                     "venue": (it.get("container-title") or [""])[0], "type": it.get("type"),
                     "year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
                     "publisher": it.get("publisher")})
    return url, body.get("total-results"), recs


def arxiv(ids):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": 50})
    root = ET.fromstring(get(url))
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    out = []
    for e in root.findall("a:entry", ns):
        out.append({"id": e.findtext("a:id", namespaces=ns), "title": " ".join(e.findtext("a:title", "", ns).split()),
                    "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)],
                    "published": e.findtext("a:published", "", ns),
                    "journal_ref": e.findtext("x:journal_ref", "", ns), "doi": e.findtext("x:doi", "", ns)})
    return url, out


def main():
    with Run("phase8_literature", {"classification": "phase8_literature"}, "phase8_literature") as run:
        log = {"searched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "journal_candidates": [],
               "claim_searches": [], "arxiv_metadata": None}
        for q in JOURNAL_QUERIES:
            url, total, recs = crossref(q, True)
            log["journal_candidates"].append({"query": q, "url": url, "total_hits": total, "records": recs})
            print("journal", q, total, flush=True)
            time.sleep(1)
        for claim, q in CLAIM_QUERIES.items():
            url, total, recs = crossref(q, False)
            log["claim_searches"].append({"claim": claim, "query": q, "url": url, "total_hits": total,
                                          "records": recs})
            print("claim", q, total, flush=True)
            time.sleep(1)
        url, recs = arxiv(list(ARXIV.values()))
        log["arxiv_metadata"] = {"url": url, "requested": ARXIV, "records": recs}
        (run.path / "search_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
        print("LITERATURE", run.path)


if __name__ == "__main__":
    main()
