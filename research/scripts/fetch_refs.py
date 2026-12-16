"""
Fetch bibliographic records (authors, venue, volume, pages, abstract) for the paper's references from
OpenAlex by DOI, so every citation is checked against an opened record. Sends DOIs only.
    python -I research/scripts/fetch_refs.py research/litsearch/refs_2026-12-16.json
"""
import json
import sys
import time
import urllib.parse
import urllib.request

DOIS = {
    "marti2002iam": "10.1007/s100320200071",
    "graves2006ctc": "10.1145/1143844.1143891",
    "shi2017crnn": "10.1109/tpami.2016.2646371",
    "puigcerver2017": "10.1109/icdar.2017.20",
    "loshchilov2019adamw": "10.48550/arxiv.1711.05101",
    "guo2017calibration": "10.48550/arxiv.1706.04599",
    "geifman2017selective": "10.48550/arxiv.1705.08500",
    "naeini2015ece": "10.1609/aaai.v29i1.9602",
    "niculescu2005probabilities": "10.1145/1102351.1102430",
    "bertolami2006rejection": "10.1016/j.patrec.2006.06.002",
    "zimmermann2004sentence": "10.1109/icpr.2004.1334301",
    "koerich2004rejection": "10.1109/iwfhr.2004.88",
    "pitrelli2003confidence": "10.1109/iwfhr.2002.1030880",
    "ayllon2024calibration": "10.1007/978-3-031-70536-6_9",
    "zhu2019calibration": "10.1007/978-3-030-36718-3_36",
    "str2023calibration": "10.1007/978-3-031-25069-9_18",
    "casls2021": "10.1145/3474085.3475618",
    "wang2011ct": "10.1109/icdar.2011.110",
    "kessentini2011ds": "10.1109/icdar.2011.112",
    "ctcconf2023": "10.21437/interspeech.2023-2355",
    "quiniou2007confusion": "10.1109/icdar.2007.4378736",
    "grc2026vlm": "10.48550/arxiv.2603.19790",
    "probes2025vlm": "10.48550/arxiv.2511.19806",
    "lexicon2026southsudan": "10.68258/pajps_clinpharm.63834",
    "ocrlasa2026": "10.5281/zenodo.22912561",
    "review2026postocr": "10.1109/isiea70139.2026.11772650",
    "rxscribe2026": "10.48550/arxiv.2609.13280",
    "rosheta2026": "10.48550/arxiv.2612.11437",
    "ondevice2026": "10.48550/arxiv.2611.18699",
    "rxhandbd2026": "10.17632/dsb5r6vskg",
    "doctorbd2026": "10.17632/zjjtptvn6f",
    "medwords2022": "10.1038/s41598-022-07571-z",
    "yolotrocr2026": "10.1109/peccii70991.2026.11662060",
    "bcd2026": "10.1109/sibgrapi72550.2026.11799081",
    "retsinas2024best": "10.48550/arxiv.2404.11339",
    "li2024htrvt": "10.48550/arxiv.2409.08573",
    "li2021trocr": "10.48550/arxiv.2109.10282",
    "fujitake2023dtrocr": "10.48550/arxiv.2308.15996",
    "coquenet2020van": "10.48550/arxiv.2012.03868",
    "paul2023weakly": "10.1007/978-3-031-41685-9_28",
}


def get(url):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0"}), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(3 * (k + 1))
    return None


def abstract(inv):
    if not inv:
        return ""
    pos = {i: w for w, idx in inv.items() for i in idx}
    return " ".join(pos[i] for i in sorted(pos))


out = {}
items = list(DOIS.items())
for i in range(0, len(items), 40):
    chunk = items[i:i + 40]
    flt = "doi:" + "|".join(d for _, d in chunk)
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
        {"filter": flt, "per-page": 50,
         "select": "doi,display_name,publication_year,authorships,primary_location,biblio,type,abstract_inverted_index"})
    data = get(url) or {"results": []}
    found = {w["doi"].replace("https://doi.org/", "").lower(): w for w in data["results"] if w.get("doi")}
    for key, doi in chunk:
        w = found.get(doi.lower())
        if not w:
            out[key] = {"doi": doi, "found": False}
            continue
        loc = (w.get("primary_location") or {}).get("source") or {}
        out[key] = {"doi": doi, "found": True, "title": w["display_name"], "year": w["publication_year"],
                    "authors": [a["author"]["display_name"] for a in w.get("authorships", [])],
                    "venue": loc.get("display_name"), "type": w.get("type"), "biblio": w.get("biblio"),
                    "abstract": abstract(w.get("abstract_inverted_index"))[:1200]}
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"{k:28s} {'OK ' if v['found'] else 'MISSING'} {v.get('year', '')} {', '.join((v.get('authors') or [])[:3])[:70]} | abstract {len(v.get('abstract', ''))}")
