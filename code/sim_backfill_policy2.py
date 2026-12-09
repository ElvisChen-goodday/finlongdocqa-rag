"""修正版：用完整科目表判断「部分命中 / 全缺」，再模拟逐轮消耗策略。"""
import json
import sys

sys.path.insert(0, ".")
import agent_multiround as am
import agent_local as al
from q4_agent_a15 import Q4LLM

qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
cands = {}
for line in open("lora/cands_A15.jsonl", encoding="utf-8"):
    r = json.loads(line)
    cands[r["id"]] = r["cand"]
corpus = al.PackCorpus(r"D:/RAG/table_qa/lora/pack_reports.jsonl")
ce = al.CERetriever(r"D:/RAG/table_qa/models/qwen3_reranker_unified")
llm = Q4LLM()
exp = am.ExpansionAgent(llm)

rs = [json.loads(l) for l in open("out_loopB_merge.jsonl", encoding="utf-8")]
trig = [r for r in rs if r["rounds"] > 1]
print(f"触发题 {len(trig)}")


def hit_acc(acc, pages, pm):
    want = am.tokens(acc)
    for p in pages:
        if p not in pm:
            continue
        for lab in pm[p].row_vals:
            lt = am.tokens(lab)
            if lt and want and len(lt & want) / len(want) >= 0.5:
                return True
    return False


rows = []
for r in trig:
    qid = r["id"]
    q = qa[qid]
    _, accounts = exp.expand(q["question"])
    if not accounts:
        continue
    rank = [p for p, _ in ce.search(q["company"], q["year"], q["question"], 23, cands[qid], corpus)]
    pm = corpus.pages(q["company"], q["year"])
    pages, ptr, rnd = list(rank[:5]), 5, 1
    hist = [(1, len(pages), sum(1 for a in accounts if hit_acc(a, pages, pm)), len(accounts))]
    ok = all(hit_acc(a, pages, pm) for a in accounts)
    while not ok and rnd < 5 and ptr < len(rank):
        rnd += 1
        nhit = sum(1 for a in accounts if hit_acc(a, pages, pm))
        if nhit == 0:                                   # 全缺 → 换后面 5 页
            pages = list(rank[ptr:ptr + 5]); ptr += 5
        else:                                           # 部分命中 → 补 3 页
            pages += list(rank[ptr:ptr + 3]); ptr += 3
        ok = all(hit_acc(a, pages, pm) for a in accounts)
        hist.append((rnd, len(pages), sum(1 for a in accounts if hit_acc(a, pages, pm)), len(accounts)))
    gold = set(q.get("page_numbers") or [])
    rows.append({"id": qid, "ok": ok, "rounds": rnd, "n_pages": len(pages),
                 "gold_all": bool(gold) and gold <= set(pages),
                 "gold_rec": len(gold & set(pages)) / len(gold) if gold else 0.0,
                 "hit1": hist[0][2], "tot": hist[0][3], "hist": hist})

n = len(rows)
succ = [x for x in rows if x["ok"]]
print(f"\n=== 模拟结果（{n} 题，完整科目表）===")
print(f"初始：全缺 {sum(1 for x in rows if x['hit1'] == 0)}｜部分缺 {sum(1 for x in rows if 0 < x['hit1'])}")
print(f"5 轮内全部命中：{len(succ)}/{n} = {100*len(succ)/n:.0f}%")
d = {}
for x in succ:
    d[x["rounds"]] = d.get(x["rounds"], 0) + 1
print("  成功轮次:", dict(sorted(d.items())))
print(f"  最终上下文页数：平均 {sum(x['n_pages'] for x in rows)/n:.1f}｜最大 {max(x['n_pages'] for x in rows)}")
print(f"  金标页全在最终集合 {sum(1 for x in rows if x['gold_all'])}/{n}"
      f"｜金标逐页召回 {100*sum(x['gold_rec'] for x in rows)/n:.1f}%")
print("\n样例（轮次, 页数, 命中/总科目）:")
for x in rows[:8]:
    print(f"  {x['id']}: {x['hist']} ok={x['ok']} 金标全在={x['gold_all']}")
