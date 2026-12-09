import json, collections

rs = [json.loads(l) for l in open("out_loopB_rule.jsonl", encoding="utf-8")]
base = {json.loads(l)["id"]: json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")}
n = len(rs)
trig = [r for r in rs if r["rounds"] > 1]
print(f"题 {n}｜触发 {len(trig)}｜平均轮数 {sum(r['rounds'] for r in rs)/n:.2f}")

# 按轮数拆成绩
for k in (1, 2, 3):
    sub = [r for r in rs if r["rounds"] == k]
    if not sub:
        continue
    b = sum(1 for r in sub if base[r["id"]]["em_paper"])
    c = sum(1 for r in sub if r["em_paper"])
    bt = sum(1 for r in sub if base[r["id"]]["tol"])
    ct = sum(1 for r in sub if r["tol"])
    print(f"  轮数={k}  {len(sub):3d} 题｜基线 EM {100*b/len(sub):5.1f} Tol {100*bt/len(sub):5.1f}"
          f" → 循环 EM {100*c/len(sub):5.1f} Tol {100*ct/len(sub):5.1f}")

# 触发题：第2轮相对第1轮
fix = brk = same_r = same_w = 0
for r in trig:
    p1, p2 = r["trace"][0]["pred"], r["trace"][-1]["pred"]
    g = r["gold"]
    d = min(2, 6)
    o1 = p1 is not None and round(p1, d) == round(g, d)
    o2 = p2 is not None and round(p2, d) == round(g, d)
    if o1 and not o2:
        brk += 1
    elif o2 and not o1:
        fix += 1
    elif o1:
        same_r += 1
    else:
        same_w += 1
print(f"\n触发题内部：修好 {fix}｜改坏 {brk}｜仍对 {same_r}｜仍错 {same_w}")

# 缺失科目数分布
cnt = collections.Counter(len(r["trace"][0]["missing"]) for r in trig)
print("第1轮缺失科目数分布:", dict(sorted(cnt.items())))
print("\n触发样例:")
for r in trig[:5]:
    print(f"  {r['id']} gold={r['gold']} 轮1={r['trace'][0]['pred']} → 轮2={r['trace'][-1]['pred']}"
          f"｜缺: {r['trace'][0]['missing'][:3]}")
