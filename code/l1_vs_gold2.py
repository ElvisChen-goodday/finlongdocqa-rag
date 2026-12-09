import json

qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
rs = [json.loads(l) for l in open("out_loopB_merge.jsonl", encoding="utf-8")]
solver = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}

rows = []
for r in rs:
    if r["rounds"] <= 1:
        continue
    q = qa[r["id"]]
    gold = set(q.get("page_numbers") or [])
    p1 = set(r["trace"][0]["pages"])
    p2 = set(r["trace"][-1]["pages"])
    r1 = len(gold & p1) / len(gold) if gold else 0
    r2 = len(gold & p2) / len(gold) if gold else 0
    rows.append((r["id"], r1, r2, solver[r["id"]]["em_paper"], r["em_paper"],
                 solver[r["id"]]["pred"], r["pred"], gold, sorted(p1), sorted(p2)))

up = [x for x in rows if x[2] > x[1]]
print(f"触发 {len(rows)} 题｜召回变好 {len(up)}")
print("\n召回变好的题，答案变了吗：")
fix = sum(1 for x in up if (not x[3]) and x[4])
brk = sum(1 for x in up if x[3] and not x[4])
same_r = sum(1 for x in up if x[3] and x[4])
same_w = sum(1 for x in up if not x[3] and not x[4])
print(f"  修好 {fix}｜改坏 {brk}｜仍对 {same_r}｜仍错 {same_w}")
for x in up[:8]:
    print(f"  题{x[0]} 召回 {x[1]:.2f}→{x[2]:.2f} 答案 {x[5]}→{x[6]} (gold={x[7] and 'see'}) "
          f"{'✅' if x[4] else '❌'}")
print("\n召回没变好但触发的题，答案变了吗：")
flat = [x for x in rows if x[2] <= x[1]]
print(f"  {len(flat)} 题：修好 {sum(1 for x in flat if (not x[3]) and x[4])}"
      f"｜改坏 {sum(1 for x in flat if x[3] and not x[4])}")
