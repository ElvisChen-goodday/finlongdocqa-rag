import json

solver = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}
rs = [json.loads(l) for l in open("out_judge3.jsonl", encoding="utf-8")]

stat = {}
for r in rs:
    v1 = r["trace"][0]["verdict"] if r["trace"] else "NONE"
    b = solver[r["id"]]["em_paper"]
    c = r["em_paper"]
    k = (v1, "fix" if (not b and c) else ("brk" if (b and not c) else ("same_ok" if b else "same_bad")))
    stat[k] = stat.get(k, 0) + 1

print("按第 1 轮判官分支 × 结果：")
for v in ("NONE", "MISSING", "WORDING"):
    row = {k[1]: stat.get((v, k[1]), 0) for k in
           [("", x) for x in ("fix", "brk", "same_ok", "same_bad")]}
    tot = sum(row.values())
    print(f"  {v:8s} {tot:3d} 题｜修好 {row['fix']:2d}｜改坏 {row['brk']:2d}"
          f"｜原本就对 {row['same_ok']:3d}｜原本就错 {row['same_bad']:3d}")

print("\n轮数分布:", {k: sum(1 for r in rs if r['rounds'] == k) for k in sorted({r['rounds'] for r in rs})})

print("\n=== 修好的题（逐题看它走了哪条路）===")
n = 0
for r in rs:
    b = solver[r["id"]]["em_paper"]
    if (not b) and r["em_paper"]:
        vs = [t["verdict"] for t in r["trace"]]
        print(f"  题{r['id']} gold={r['gold']} {solver[r['id']]['pred']} → {r['pred']}"
              f"  判官 {vs}  组件={r['trace'][0].get('components')[:2]}")
        n += 1
print(f"共 {n} 题")

print("\n=== WORDING 分支的 9 题 ===")
for r in rs:
    if r["trace"] and r["trace"][0]["verdict"] == "WORDING":
        b = solver[r["id"]]["em_paper"]
        print(f"  题{r['id']} gold={r['gold']} 基线={solver[r['id']]['pred']}({'对' if b else '错'})"
              f" → {r['pred']}({'对' if r['em_paper'] else '错'})"
              f"  同义词={list(r['trace'][0].get('synonyms',{}).items())[:2]}")
