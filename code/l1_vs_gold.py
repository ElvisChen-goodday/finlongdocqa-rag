"""验证：金标页不在 top-5 的题，L1 能不能查出来？换页后能不能找到金标页？"""
import json

qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
rs = [json.loads(l) for l in open("out_loopB_merge.jsonl", encoding="utf-8")]

grp = {"gold_all_in": [], "gold_partial": [], "gold_none": []}
for r in rs:
    q = qa.get(r["id"])
    if not q:
        continue
    gold = set(q.get("page_numbers") or [])
    p1 = set(r["trace"][0]["pages"])
    hit = len(gold & p1)
    k = "gold_all_in" if gold <= p1 else ("gold_none" if hit == 0 else "gold_partial")
    grp[k].append(r)

print("按第 1 轮金标覆盖分组：")
for k, lab in (("gold_all_in", "金标全在 top-5"), ("gold_partial", "部分金标缺"),
               ("gold_none", "一页金标都没有")):
    g = grp[k]
    if not g:
        continue
    trig = sum(1 for r in g if r["rounds"] > 1)
    print(f"  {lab:16s} {len(g):3d} 题｜L1 触发 {trig:3d}（{100*trig/len(g):4.1f}%）")

print("\n触发题：换页后金标页有没有被找回来？")
fixed_recall = worse = better = same = 0
for r in rs:
    if r["rounds"] <= 1:
        continue
    q = qa[r["id"]]
    gold = set(q.get("page_numbers") or [])
    p1 = set(r["trace"][0]["pages"])
    p2 = set(r["trace"][-1]["pages"])
    r1 = len(gold & p1) / len(gold) if gold else 0
    r2 = len(gold & p2) / len(gold) if gold else 0
    if r2 > r1:
        better += 1
    elif r2 < r1:
        worse += 1
    else:
        same += 1
print(f"  金标召回变好 {better}｜变差 {worse}｜不变 {same}")
