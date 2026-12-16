"""
Prepare screening of the systematic search (protocol: research/08_systematic_search_protocol.md):
prints counts per source and query, and writes titles.txt (one line per record: id, year, queries, title)
for title screening. Reads candidates.tsv and search_log.json; writes only titles.txt in the same folder.

    python -I research/scripts/lit_screen_prep.py research/litsearch/2026-12-16
"""
import collections
import csv
import json
import sys
from pathlib import Path

csv.field_size_limit(10 ** 8)
d = Path(sys.argv[1])
for r in json.loads((d / "search_log.json").read_text()):
    print(f"{r['source']:9s} {r['query_id']} {r['status'][:50]:50s} total={r['total_hits']} retrieved={r['retrieved']}")
rows = list(csv.DictReader(open(d / "candidates.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
per_q = collections.Counter(q for r in rows for q in {h.split(":")[1] for h in r["hits"].split(";")})
print("unique records:", len(rows), "| per query:", dict(sorted(per_q.items())))
print("with an abstract:", sum(len(r["abstract"]) > 50 for r in rows))
with open(d / "titles.txt", "w", encoding="utf-8") as f:
    for r in rows:
        qs = ",".join(sorted({h.split(":")[1] for h in r["hits"].split(";")}))
        f.write(f"{r['rid']}|{r['year']}|{qs}|{r['title'][:150]}\n")
