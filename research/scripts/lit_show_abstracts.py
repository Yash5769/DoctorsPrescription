"""Print abstracts of title-passed records for one research question (screening aid).
    python -I research/scripts/lit_show_abstracts.py research/litsearch/2026-12-16 RQ4 [max_chars]"""
import csv
import sys
from pathlib import Path

csv.field_size_limit(10 ** 8)
sys.stdout.reconfigure(encoding="utf-8")
d, rq = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 900
scr = {r["rid"]: r for r in csv.DictReader(open(d / "title_screening.tsv", encoding="utf-8"), delimiter="\t",
                                          quoting=csv.QUOTE_NONE)}
for r in csv.DictReader(open(d / "candidates.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
    s = scr[r["rid"]]
    if s["decision"] == "pass" and rq in s["reason_or_rq"].split(","):
        a = r["abstract"] or "(no abstract)"
        print(f"## {r['rid']} ({r['year']}) {r['title']} | {r['venue'][:60]} | doi:{r['doi']}\n{a[:n]}\n")
