"""
Title-screening decisions for the 2026-12-16 search (single screener, AI-assisted; protocol research/08).
Every record not listed here is excluded at title stage with code T (title shows no automatic text
recognition, rejection/confidence, calibration, drug-name correction or synthetic medical handwriting:
e.g. handwriting-based disease detection, circulating tumour cells, analytical chemistry, e-prescribing audits).
Code T2: system or application paper whose title shows recognition is not its subject (dispensing,
vending, recommendation, reminders). Lists are by research question; a record may serve several.
Run: python -I title_screen_decisions.py  (writes title_screening.tsv next to this file)
"""
import csv
from pathlib import Path

RQ1 = """R0001 R0002 R0005 R0006 R0013 R0014 R0016 R0021 R0022 R0023 R0024 R0025 R0026 R0027 R0028 R0029
R0030 R0031 R0032 R0035 R0036 R0041 R0047 R0049 R0050 R0055 R0062 R0063 R0064 R0066 R0067 R0068 R0069 R0070
R0071 R0072 R0073 R0074 R0075 R0079 R0080 R0081 R0083 R0085 R0086 R0113 R0116 R0160 R0161 R0162 R0163
R0164 R0166 R0167 R0168 R0172 R0173 R0174 R0176 R0210 R0211 R0213 R0214 R0215 R0216 R0219 R0243 R0244
R0260 R0261 R0272 R0273 R0274 R0302 R0311 R0312 R0409 R0410 R0411 R0412 R0413 R0414 R0418 R0542 R0585
R0590 R0593 R0709 R0710 R0711 R0712 R0713 R0715 R0717 R0719 R0720 R0722 R0723 R0724 R0835 R0836 R0837
R0838 R0840 R0841 R0842 R0843 R0910 R0911 R0912 R0914 R0916 R0917 R0919 R0920 R0921 R0968 R0970 R0974
R1019 R1069 R1071 R1072 R1116 R1158 R1159 R1192 R1193 R1227 R1228""".split()
RQ2 = """R0005 R0025 R0094 R0186 R0263 R0386 R0448 R0450 R0451 R0452 R0456 R0467 R0471 R0575 R0691 R0697 R0735
R0739 R0748 R0851 R0853 R1017 R1024 R1081 R1121 R1196 R1229 R1253 R1254 R1289 R1290 R1294 R1330 R1331
R1332 R1341 R1393 R1394 R1420 R1421 R1422 R1455 R1457 R1458 R1492 R1500 R1502 R1518 R1519 R1520 R1522
R1542 R1569 R1570 R1571 R1572 R1580 R1594 R1595 R1596 R1619 R1636 R1645""".split()
RQ3 = """R0023 R0050 R0074 R0083 R0086 R0100 R0261 R0311 R1042 R1464 R1572 R1600 R1608 R1656 R1678 R1679""".split()
RQ4 = """R0051 R0283 R0753 R0866 R0934 R1131""".split()
RQ5 = """R0049 R0055 R0112 R0914""".split()
T2 = """R0177 R0180 R0183 R0415 R0416 R0417 R0419 R0420 R0421 R0422 R0423 R0424 R0426 R0427 R0428 R0429 R0430
R0431 R0433 R0434 R0435 R0436 R0437 R0438 R0439 R0440 R0441 R0442 R0443 R0716 R0718 R0721 R0726 R0728 R0729
R0846 R0915 R1020 R1021 R0969""".split()

here = Path(__file__).parent
csv.field_size_limit(10 ** 8)
rows = list(csv.DictReader(open(here / "candidates.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
ids = {r["rid"] for r in rows}
tags = {}
for name, lst in (("RQ1", RQ1), ("RQ2", RQ2), ("RQ3", RQ3), ("RQ4", RQ4), ("RQ5", RQ5)):
    for rid in lst:
        assert rid in ids, rid
        tags.setdefault(rid, []).append(name)
overlap = set(T2) & set(tags)
assert not overlap, overlap
with open(here / "title_screening.tsv", "w", encoding="utf-8") as f:
    f.write("rid\tdecision\treason_or_rq\ttitle\n")
    for r in rows:
        rid = r["rid"]
        if rid in tags:
            dec, why = "pass", ",".join(tags[rid])
        else:
            dec, why = "exclude", "T2" if rid in T2 else "T"
        f.write(f"{rid}\t{dec}\t{why}\t{r['title']}\n")
n = len(tags)
print("passed title screening:", n, "| excluded:", len(rows) - n, "(T2:", len(T2), ")")
for name, lst in (("RQ1", RQ1), ("RQ2", RQ2), ("RQ3", RQ3), ("RQ4", RQ4), ("RQ5", RQ5)):
    print(name, len(set(lst)))
