"""L1 报 missing 之后，现在怎么处理；以及 missing 到底是什么。"""

import json
import re
from pathlib import Path

TOK = re.compile(r"[a-z][a-z0-9\-]+")


def toks(s):
    return set(TOK.findall((s or "").lower()))


qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
rs = [json.loads(l) for l in open("out_loopB_rule.jsonl", encoding="utf-8")]
trig = [r for r in rs if r["rounds"] > 1]

print("=== 现在报 missing 之后做了什么（B 实验的 trace）===")
for r in trig[:3]:
    t = r["trace"]
    print(f"题 {r['id']}: 轮1 页 {t[0]['pages']} → missing {t[0]['missing'][:2]}")
    print(f"        轮2 query = {t[1].get('query','')[:90]!r}")
    print(f"        轮2 页 {t[1]['pages']}")
print()

# missing 到底是什么：在整份报告的其它页找得到吗
cache = {}
stat = {"in_other_page": 0, "in_same_page_prose": 0, "nowhere": 0, "no_test": 0}
samples = {"in_other_page": [], "in_same_page_prose": [], "nowhere": []}

for r in trig:
    q = qa[r["id"]]
    miss = r["trace"][0].get("missing") or []
    if not miss:
        continue
    acc = miss[0]
    want = toks(acc)
    if not want:
        stat["no_test"] += 1
        continue
    key = (q["company"], str(q["year"]))
    if key not in cache:
        p = Path(r"D:/RAG/finlongdoc_corpus") / q["company"] / f"{q['year']}.json"
        cache[key] = json.load(open(p, encoding="utf-8")) if p.exists() else None
    d = cache[key]
    if not d:
        stat["no_test"] += 1
        continue
    five = set(r["trace"][0]["pages"])
    hit_other = None
    hit_same_prose = False
    for pg in d["pages"]:
        pt = toks(pg.get("text") or "")
        if len(pt & want) / len(want) >= 0.5:
            if pg["page"] in five:
                hit_same_prose = True
            else:
                hit_other = hit_other or pg["page"]
    if hit_other is not None and hit_other not in five:
        stat["in_other_page"] += 1
        samples["in_other_page"].append((r["id"], acc[:50], hit_other, sorted(five)))
    elif hit_same_prose:
        stat["in_same_page_prose"] += 1
        samples["in_same_page_prose"].append((r["id"], acc[:50], sorted(five)))
    else:
        stat["nowhere"] += 1
        samples["nowhere"].append((r["id"], acc[:50]))

n = sum(stat.values())
print(f"=== 98 道触发题里，第一个缺失科目的真身（{n} 题）===")
for k, lab in (("in_other_page", "在**别的页**（没被召回）"),
               ("in_same_page_prose", "就在这 5 页，但在**正文**里、不是表格行"),
               ("nowhere", "整份报告哪里都搜不到（措辞完全不同）")):
    print(f"  {lab:32s} {stat[k]:3d} ({100*stat[k]/n:4.1f}%)")
print("\n样例:")
for k, v in samples.items():
    if v:
        print(f"  [{k}] {v[0]}")
