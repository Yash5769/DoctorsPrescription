"""
Abstract-screening decisions (single screener, AI-assisted; protocol research/08) for the 206 title-passed
records, plus PRISMA-style counts. Records not listed under an exclusion are included.
Exclusion codes (protocol): E1 no automatic recognition; E2 not text/handwriting recognition or a different
problem (e.g. open-set characters, pseudo-labelling, speech); E3 printed/scene text only with no directly
transferable method; E4 not English; E5 no abstract or full text available to judge (key E5 records are
listed in research/09 as "must read").
Supplementary sources used for some E5 candidates (Semantic Scholar TLDR, a web search for R0866, a delegated
reader of publisher pages, 2026-12-16) are noted in research/09.
Run: python -I abstract_screen_decisions.py   (writes screening.tsv next to this file)
"""
import csv
from pathlib import Path

EXCLUDE = {
    # RQ1
    "R0413": "E4", "R0974": "E1",
    "R0024": "E5", "R0063": "E5", "R0069": "E5", "R0116": "E5", "R0161": "E5", "R0167": "E5", "R0168": "E5",
    "R0213": "E5", "R0214": "E5", "R0243": "E5", "R0311": "E5", "R0412": "E5", "R0418": "E5", "R0715": "E5",
    "R0835": "E5", "R0840": "E5", "R0910": "E5", "R1193": "E5",
    # RQ2
    "R0263": "E2", "R0853": "E2", "R1017": "E2", "R1121": "E2", "R0452": "E2", "R0748": "E2", "R0456": "E2",
    "R0691": "E3", "R0451": "E5", "R0575": "E5", "R0851": "E5", "R1024": "E5", "R1254": "E5", "R1290": "E5",
    "R1330": "E5", "R1420": "E5", "R1492": "E5", "R1522": "E5", "R1619": "E5",
    # RQ4
    "R0934": "E2", "R0753": "E5",
}
# included despite a missing abstract, because a supplementary source describes them (see research/09)
INCLUDED_WITH_SUPPLEMENT = {"R0866": "web search: abstract text", "R1131": "Semantic Scholar TLDR",
                            "R1518": "Semantic Scholar TLDR", "R0086": "GitHub README via delegated reader"}

here = Path(__file__).parent
csv.field_size_limit(10 ** 8)
title = list(csv.DictReader(open(here / "title_screening.tsv", encoding="utf-8"), delimiter="\t",
                            quoting=csv.QUOTE_NONE))
passed = {r["rid"]: r for r in title if r["decision"] == "pass"}
assert set(EXCLUDE) <= set(passed), set(EXCLUDE) - set(passed)
with open(here / "screening.tsv", "w", encoding="utf-8") as f:
    f.write("rid\ttitle_stage\tabstract_stage\treason\trq\tnote\ttitle\n")
    for r in title:
        rid = r["rid"]
        if r["decision"] != "pass":
            f.write(f"{rid}\texclude\t\t{r['reason_or_rq']}\t\t\t{r['title']}\n")
        elif rid in EXCLUDE:
            f.write(f"{rid}\tpass\texclude\t{EXCLUDE[rid]}\t{r['reason_or_rq']}\t\t{r['title']}\n")
        else:
            f.write(f"{rid}\tpass\tinclude\t\t{r['reason_or_rq']}\t{INCLUDED_WITH_SUPPLEMENT.get(rid, '')}\t{r['title']}\n")
inc = [rid for rid in passed if rid not in EXCLUDE]
by = {}
for rid in inc:
    for q in passed[rid]["reason_or_rq"].split(","):
        by[q] = by.get(q, 0) + 1
codes = {}
for c in EXCLUDE.values():
    codes[c] = codes.get(c, 0) + 1
t_codes = {}
for r in title:
    if r["decision"] != "pass":
        t_codes[r["reason_or_rq"]] = t_codes.get(r["reason_or_rq"], 0) + 1
print("records screened:", len(title))
print("excluded at title:", len(title) - len(passed), t_codes)
print("abstracts screened:", len(passed), "| excluded:", len(EXCLUDE), dict(sorted(codes.items())))
print("included:", len(inc), "| by RQ:", dict(sorted(by.items())))
