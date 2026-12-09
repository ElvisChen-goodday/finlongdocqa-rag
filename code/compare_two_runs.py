"""对比两次全量跑：旧（含 WORDING）vs 新（删 WORDING、严格口径）。"""
import json

old = {json.loads(l)["id"]: json.loads(l) for l in open("out_judge_full.jsonl", encoding="utf-8")}
new = {json.loads(l)["id"]: json.loads(l) for l in open("out_judge_full_strict.jsonl", encoding="utf-8")}
ids = [i for i in new if i in old]

diff = []
for i in ids:
    a, b = old[i], new[i]
    if a["pred"] is None and b["pred"] is None:
        continue
    if a["pred"] is None or b["pred"] is None or abs(a["pred"] - b["pred"]) > 1e-9:
        diff.append(i)

print(f"共同题 {len(ids)}｜答案不同的 {len(diff)} 题（{100*len(diff)/len(ids):.1f}%）")
oldw = sum(1 for i in diff if old[i]["trace"] and old[i]["trace"][0]["verdict"] == "WORDING")
print(f"  其中旧版判官判 WORDING 的：{oldw} 题")
print(f"  其余（同输入同参数却变了）：{len(diff)-oldw} 题 ← 服务端重跑抖动")

# 指标口径对照
def m(rs, key):
    n = len(rs)
    return 100 * sum(1 for r in rs if r.get(key)) / n

for tag, d in (("旧跑（含 WORDING）", old), ("新跑（删 WORDING）", new)):
    rs = [d[i] for i in ids]
    print(f"\n{tag}")
    print(f"  EM2      {m(rs,'em2'):6.2f}%")
    print(f"  EM(论)   {m(rs,'em_paper'):6.2f}%")
    print(f"  Tol      {m(rs,'tol') if 'tol' in rs[0] else m(rs,'tol_paper'):6.2f}%")
