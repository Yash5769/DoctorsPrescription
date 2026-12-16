"""
Systematic search (protocol: research/08_systematic_search_protocol.md). Runs the six concept queries on
OpenAlex, PubMed, arXiv and Semantic Scholar, saves every raw response with its exact query and time,
merges and de-duplicates (DOI, then normalised title) into candidates.tsv. Standard library only.
Sends no personal data and no API key. Refuses to overwrite an existing output directory.

    python -I research/scripts/lit_search.py --out research/litsearch/2026-12-16
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = {"User-Agent": "research-literature-search/1.0 (no contact)"}

OPENALEX = {
    "Q1": '(prescription OR prescriptions OR "medicine name" OR "medication name" OR "drug name") AND (handwritten OR handwriting) AND (recognition OR OCR OR "deep learning" OR neural)',
    "Q2": '(handwritten OR handwriting OR "text recognition" OR OCR) AND (rejection OR "reject option" OR abstention OR "selective prediction" OR "confidence estimation" OR "uncertainty estimation")',
    "Q3": '("drug name" OR "medication name" OR medicine) AND (OCR OR "text recognition" OR handwritten OR handwriting) AND (lexicon OR dictionary OR "spelling correction" OR "post-correction" OR "look-alike" OR "sound-alike" OR "wrong drug")',
    "Q4": '("connectionist temporal classification" OR CTC OR "text recognition" OR "handwriting recognition") AND (calibration OR "temperature scaling")',
    "Q5": '(synthetic OR generated OR generation OR augmentation) AND (handwritten OR handwriting) AND (prescription OR prescriptions OR medical OR clinical OR drug)',
    "Q6": '(dataset OR benchmark OR corpus) AND (handwritten OR handwriting) AND (prescription OR prescriptions OR "medical record" OR clinical)',
}
PUBMED = {
    "Q1": '(prescription*[tiab] OR "medicine name"[tiab] OR "medication name"[tiab] OR "drug name"[tiab]) AND handwrit*[tiab] AND (recogni*[tiab] OR OCR[tiab] OR "deep learning"[tiab] OR neural[tiab])',
    "Q2": '(handwrit*[tiab] OR "text recognition"[tiab] OR OCR[tiab]) AND (rejection[tiab] OR "reject option"[tiab] OR abstention[tiab] OR "selective prediction"[tiab] OR "confidence estimation"[tiab] OR "uncertainty estimation"[tiab])',
    "Q3": '("drug name"[tiab] OR "medication name"[tiab] OR medicine[tiab]) AND (OCR[tiab] OR "text recognition"[tiab] OR handwrit*[tiab]) AND (lexicon[tiab] OR dictionary[tiab] OR "spelling correction"[tiab] OR "post-correction"[tiab] OR "look-alike"[tiab] OR "sound-alike"[tiab] OR "wrong drug"[tiab])',
    "Q4": '("connectionist temporal classification"[tiab] OR CTC[tiab] OR "text recognition"[tiab] OR "handwriting recognition"[tiab]) AND (calibration[tiab] OR "temperature scaling"[tiab])',
    "Q5": '(synthetic[tiab] OR generat*[tiab] OR augmentation[tiab]) AND handwrit*[tiab] AND (prescription*[tiab] OR medical[tiab] OR clinical[tiab] OR drug[tiab])',
    "Q6": '(dataset[tiab] OR benchmark[tiab] OR corpus[tiab]) AND handwrit*[tiab] AND (prescription*[tiab] OR "medical record"[tiab] OR clinical[tiab])',
}
ARXIV = {
    "Q1": '(all:prescription OR all:"medicine name" OR all:"medication name" OR all:"drug name") AND (all:handwritten OR all:handwriting)',
    "Q2": '(all:handwritten OR all:handwriting OR all:"text recognition" OR all:OCR) AND (all:rejection OR all:"reject option" OR all:abstention OR all:"selective prediction" OR all:"confidence estimation" OR all:"uncertainty estimation")',
    "Q3": '(all:"drug name" OR all:"medication name" OR all:medicine) AND (all:OCR OR all:"text recognition" OR all:handwritten) AND (all:lexicon OR all:dictionary OR all:"spelling correction" OR all:"post-correction" OR all:"look-alike")',
    "Q4": '(all:"connectionist temporal classification" OR all:CTC OR all:"text recognition" OR all:"handwriting recognition") AND (all:calibration OR all:"temperature scaling")',
    "Q5": '(all:synthetic OR all:generated OR all:augmentation) AND (all:handwritten OR all:handwriting) AND (all:prescription OR all:medical OR all:clinical OR all:drug)',
    "Q6": '(all:dataset OR all:benchmark) AND (all:handwritten OR all:handwriting) AND (all:prescription OR all:"medical record" OR all:clinical)',
}
S2 = {  # relevance search, no boolean syntax
    "Q1": "handwritten prescription medicine name recognition",
    "Q2": "handwriting text recognition rejection confidence estimation abstention",
    "Q3": "drug name OCR handwriting lexicon correction look-alike",
    "Q4": "calibration temperature scaling CTC text recognition",
    "Q5": "synthetic handwriting generation medical prescription drug",
    "Q6": "handwritten prescription dataset benchmark",
}


def get(url, tries=6, wait=4.0):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and k < tries - 1:
                time.sleep(wait * (2 ** k))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k < tries - 1:
                time.sleep(wait * (2 ** k))
                continue
            raise


def oa_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for w, idx in inv.items():
        for i in idx:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


def run_openalex(q, raw):
    # page= paging (cursor paging needs an API key, which would need the user's email: not requested)
    recs, page = [], 1
    flt = f"title_and_abstract.search:{q},publication_year:2000-2026"
    while len(recs) < 400:
        url = ("https://api.openalex.org/works?" + urllib.parse.urlencode(
            {"filter": flt, "per-page": 200, "page": page,
             "select": "id,doi,display_name,publication_year,type,primary_location,abstract_inverted_index"}))
        data = json.loads(get(url))
        raw.append({"url": url, "response": data})
        page += 1
        for w in data["results"]:
            loc = (w.get("primary_location") or {}).get("source") or {}
            recs.append({"title": w.get("display_name") or "", "year": w.get("publication_year"),
                         "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower(),
                         "venue": loc.get("display_name") or "", "type": w.get("type") or "",
                         "abstract": oa_abstract(w.get("abstract_inverted_index")), "url": w.get("id")})
        if len(data["results"]) < 200:
            break
    return recs[:400], data["meta"]["count"]


def run_pubmed(q, raw):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    url = base + "esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "term": q, "retmax": 400, "retmode": "json", "mindate": 2000, "maxdate": 2026, "datetype": "pdat"})
    s = json.loads(get(url))
    raw.append({"url": url, "response": s})
    ids = s["esearchresult"]["idlist"]
    recs = []
    if ids:
        time.sleep(0.5)
        url2 = base + "efetch.fcgi?" + urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})
        x = get(url2)
        raw.append({"url": url2, "response_xml_chars": len(x)})
        for art in ET.fromstring(x).iter("PubmedArticle"):
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            abst = " ".join("".join(a.itertext()) for a in art.findall(".//AbstractText"))
            year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
            doi = ""
            for aid in art.findall(".//ArticleId"):
                if aid.get("IdType") == "doi":
                    doi = (aid.text or "").lower()
            pmid = art.findtext(".//PMID")
            recs.append({"title": title, "year": int(year) if year.isdigit() else None, "doi": doi,
                         "venue": art.findtext(".//Journal/Title") or "", "type": "article", "abstract": abst,
                         "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return recs, int(s["esearchresult"]["count"])


def run_arxiv(q, raw):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": q, "start": 0, "max_results": 200, "sortBy": "relevance"})
    x = get(url, wait=10)
    raw.append({"url": url, "response_xml_chars": len(x)})
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/",
          "x": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(x)
    total = int(root.findtext("o:totalResults", "0", ns))
    recs = []
    for e in root.findall("a:entry", ns):
        doi = (e.findtext("x:doi", "", ns) or "").lower()
        recs.append({"title": " ".join((e.findtext("a:title", "", ns) or "").split()),
                     "year": int((e.findtext("a:published", "", ns) or "0")[:4] or 0) or None, "doi": doi,
                     "venue": "arXiv", "type": "preprint", "abstract": " ".join((e.findtext("a:summary", "", ns) or "").split()),
                     "url": e.findtext("a:id", "", ns)})
    return recs, total


def run_s2(q, raw):
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
        {"query": q, "limit": 100, "year": "2000-2026",
         "fields": "title,year,venue,externalIds,abstract,publicationTypes,url"})
    data = json.loads(get(url, tries=8, wait=5))
    raw.append({"url": url, "response": data})
    recs = []
    for p in data.get("data", []):
        ext = p.get("externalIds") or {}
        recs.append({"title": p.get("title") or "", "year": p.get("year"), "doi": (ext.get("DOI") or "").lower(),
                     "venue": p.get("venue") or "", "type": ",".join(p.get("publicationTypes") or []),
                     "abstract": p.get("abstract") or "", "url": p.get("url")})
    return recs, data.get("total", 0)


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting")
    (out / "raw").mkdir(parents=True)
    log, merged = [], {}
    runners = (("openalex", OPENALEX, run_openalex, 1.0), ("pubmed", PUBMED, run_pubmed, 0.5),
               ("arxiv", ARXIV, run_arxiv, 4.0), ("s2", S2, run_s2, 4.0))
    for src, queries, fn, pause in runners:
        for qid, q in queries.items():
            raw = []
            t0 = time.strftime("%Y-%m-%d %H:%M:%S")
            try:
                recs, total = fn(q, raw)
                status = "ok"
            except Exception as e:  # record the failure, keep going
                recs, total, status = [], None, f"failed: {type(e).__name__}: {e}"
            (out / "raw" / f"{src}_{qid}.json").write_text(json.dumps({"time": t0, "query": q, "status": status,
                                                                        "total": total, "calls": raw}, indent=1))
            log.append({"source": src, "query_id": qid, "query": q, "time": t0, "status": status,
                        "total_hits": total, "retrieved": len(recs)})
            print(f"{src:9s} {qid} {status:10.10s} total={total} retrieved={len(recs)}", flush=True)
            for r in recs:
                if not r["title"]:
                    continue
                key = ("doi:" + r["doi"]) if r["doi"] else ("t:" + norm_title(r["title"]))
                tkey = "t:" + norm_title(r["title"])
                hit = merged.get(key) or merged.get(tkey)
                if hit is None:
                    hit = dict(r, hits=set())
                    merged[key] = hit
                    merged[tkey] = hit
                elif r["doi"] and not hit["doi"]:
                    hit["doi"] = r["doi"]
                    merged["doi:" + r["doi"]] = hit
                if len(r.get("abstract") or "") > len(hit.get("abstract") or ""):
                    hit["abstract"] = r["abstract"]
                hit["hits"].add(f"{src}:{qid}")
            time.sleep(pause)
    uniq = list({id(v): v for v in merged.values()}.values())
    uniq.sort(key=lambda r: (-len(r["hits"]), -(r["year"] or 0)))
    with open(out / "candidates.tsv", "w", encoding="utf-8") as f:
        f.write("rid\tyear\ttitle\tvenue\tdoi\thits\turl\tabstract\n")
        for k, r in enumerate(uniq, 1):
            clean = lambda s: " ".join(str(s or "").split())  # noqa: E731
            f.write(f"R{k:04d}\t{r['year'] or ''}\t{clean(r['title'])}\t{clean(r['venue'])}\t{r['doi']}\t"
                    f"{';'.join(sorted(r['hits']))}\t{r['url'] or ''}\t{clean(r['abstract'])}\n")
    (out / "search_log.json").write_text(json.dumps(log, indent=2))
    print(f"unique records: {len(uniq)}", flush=True)


if __name__ == "__main__":
    main()
