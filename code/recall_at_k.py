import json

qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}


def stats(path, k):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rec, cov_all, cov_any, n = 0.0, 0, 0, 0
    for r in rows:
        q = qa.get(r["id"])
        if not q or not r.get("pages"):
            continue
        gold = set(q.get("page_numbers") or [])
        if not gold:
            continue
        got = set(r["pages"]) & gold
        rec += len(got) / len(gold)
        cov_all += (gold <= set(r["pages"]))
        cov_any += bool(got)
        n += 1
    print(f"{k:>10s}｜n={n}｜Recall@{k.strip('k页 ')} = {100*rec/n:5.2f}%"
          f"｜金标全在 {100*cov_all/n:5.1f}%｜任一命中 {100*cov_any/n:5.1f}%")
    return rec / n


print("=== 单轮检索的金标召回（300 题，金标页见 QA 标注）===")
stats("out_A15.jsonl", "5页")
stats("out_q4_30p300.jsonl", "30页")

# 候选池（双路并集）的召回，作为上限参考
line = open("lora/cands_A15.jsonl", encoding="utf-8").readline()
import statistics
recs = []
for line in open("lora/cands_A15.jsonl", encoding="utf-8"):
    r = json.loads(line)
    q = qa.get(r["id"])
    if not q:
        continue
    gold = set(q.get("page_numbers") or [])
    if not gold:
        continue
    recs.append(len(set(r["cand"]) & gold) / len(gold))
print(f"候选池(双路并集, 平均 {len(json.loads(open('lora/cands_A15.jsonl', encoding='utf-8').readline())['cand'])} 页)"
      f"｜Recall = {100*statistics.mean(recs):5.2f}%")
