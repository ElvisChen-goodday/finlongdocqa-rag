"""标定：用 300 题（有原始答案文本）比较「严格字符串 EM」与「float 近似」的差距。"""
import json

from em_paper import answer_string, strict_em, tol

rows = [json.loads(l) for l in open("out_judge3.jsonl", encoding="utf-8")]
n = len(rows)
base_rows = [json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")]
base = {r["id"]: r for r in base_rows}

strict_raw = strict_float = our_em = 0
missing_raw = 0
for r in rows:
    g = r["gold"]
    our_em += r["em_paper"]
    a = answer_string(r.get("reply", ""))
    if a is None:
        missing_raw += 1
        a = r["pred"]
    strict_raw += strict_em(a, g)
    strict_float += strict_em(r["pred"], g)

print(f"判官版（300 题）｜无原始文本 {missing_raw} 题")
print(f"  我们的 EM（四舍五入）            : {100*our_em/n:5.2f}%")
print(f"  严格字符串（用原始答案文本）      : {100*strict_raw/n:5.2f}%   ← 论文口径")
print(f"  严格字符串（用解析后的 float）    : {100*strict_float/n:5.2f}%")
print(f"  float 近似相对原始文本的偏差      : {100*(strict_float-strict_raw)/n:+.2f}pp")

b_raw = b_float = b_our = 0
for r in base_rows:
    g = r["gold"]
    b_our += r["em_paper"]
    a = answer_string(r.get("reply", "")) or r["pred"]
    b_raw += strict_em(a, g)
    b_float += strict_em(r["pred"], g)
print(f"\n单轮基线（同 300 题）")
print(f"  我们的 EM                        : {100*b_our/n:5.2f}%")
print(f"  严格字符串（原始文本）           : {100*b_raw/n:5.2f}%")
print(f"  严格字符串（float 近似）         : {100*b_float/n:5.2f}%")

# Tol 一致性检查（公式相同，做 sanity check）
tol_ok = sum(1 for r in rows if tol(r["pred"], r["gold"]))
print(f"\nTol（判官版）：{100*tol_ok/n:.2f}%")
