import json

qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
solver = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}

for tag in ("rule", "expand"):
    rs = [json.loads(l) for l in open(f"out_loopB_{tag}.jsonl", encoding="utf-8")]
    trig = [r for r in rs if r["rounds"] > 1]
    ov = []
    hit1 = hit2 = 0
    broken_gold_r1 = broken_gold_r2 = 0
    for r in trig:
        p1 = set(r["trace"][0]["pages"])
        p2 = set(r["trace"][-1]["pages"])
        ov.append(len(p1 & p2))
        g = set(qa[r["id"]].get("page_numbers") or [])
        a, b = g <= p1, g <= p2
        hit1 += a
        hit2 += b
        if solver[r["id"]]["em_paper"] and not r["em_paper"]:   # 改坏
            broken_gold_r1 += a
            broken_gold_r2 += b
    n = len(trig)
    print(f"=== {tag}｜触发 {n} ===")
    print(f"  轮1 与轮2 页重叠：平均 {sum(ov)/n:.1f} 页（轮1 是 5 页）"
          f"｜完全相同 {sum(1 for x in ov if x == 5)} 题")
    print(f"  金标页全在轮1 {hit1}/{n}（{100*hit1/n:.0f}%）｜全在轮2 {hit2}/{n}（{100*hit2/n:.0f}%）")
    nb = sum(1 for r in trig if solver[r["id"]]["em_paper"] and not r["em_paper"])
    print(f"  改坏 {nb} 题：其中金标页在轮1、不在轮2 的 {broken_gold_r1 - broken_gold_r2} 题"
          f"（轮1 有 {broken_gold_r1}｜轮2 有 {broken_gold_r2}）")
    print()
