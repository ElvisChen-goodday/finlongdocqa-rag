import json
from collections import Counter

rs = [json.loads(l) for l in open("out_judge_full.jsonl", encoding="utf-8")]
qa = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip())}
n = len(rs)

br = Counter()
zero_fix = 0
for r in rs:
    v1 = r["trace"][0]["verdict"] if r["trace"] else "NONE"
    b, c = r["base_em"], r["em_paper"]
    key = (v1, "fix" if (not b and c) else ("brk" if (b and not c) else ("ok" if b else "bad")))
    br[key] += 1
    if (not b) and c and r["base_pred"] is not None and abs(r["base_pred"]) < 1e-12:
        zero_fix += 1

print("全量 1,462：判官分支 × 结果")
for v in ("NONE", "MISSING", "WORDING"):
    f, k, o, x = br[(v, "fix")], br[(v, "brk")], br[(v, "ok")], br[(v, "bad")]
    print(f"  {v:8s} {f+k+o+x:4d} 题｜修好 {f:2d}｜改坏 {k}｜原本对 {o:4d}｜原本错 {x:4d}")
print(f"\n修好的 {br[('MISSING','fix')] + br[('WORDING','fix')]} 题里，基线答 0（模型说找不到）的：{zero_fix}")
print("轮数分布:", dict(sorted(Counter(r["rounds"] for r in rs).items())))

# 按题型
print("\n按题型：")
for t in ("table", "mixed", "text"):
    sub = [r for r in rs if qa.get(r["id"], {}).get("type") == t]
    if not sub:
        continue
    b = sum(1 for r in sub if r["base_em"])
    c = sum(1 for r in sub if r["em_paper"])
    print(f"  {t:6s} {len(sub):4d} 题｜基线 EM {100*b/len(sub):5.1f}% → 判官 {100*c/len(sub):5.1f}%"
          f"（{100*(c-b)/len(sub):+.1f}pp）")

# 改坏的那题
for r in rs:
    if r["base_em"] and not r["em_paper"]:
        print(f"\n唯一改坏：题{r['id']} gold={r['gold']} {r['base_pred']} → {r['pred']}"
              f"  判官={[t['verdict'] for t in r['trace']]}")
