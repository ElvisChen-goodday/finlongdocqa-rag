"""量化严格 EM 的差距来源（离线，不用重跑）。

三个口径：
  A 我们原来的 EM：四舍五入到金标小数位（宽松）
  B 数值精确（float 全精度）
  C 严格字符串（论文口径，用模型原始 ANSWER 文本）
  D 如果模型固定输出「金标小数位」— 格式带来的损失能补回多少
"""
import json
import re

from em_paper import answer_string, norm, strict_em

rows = [json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")]
n = len(rows)


def dec(x):
    s = repr(float(x))
    return 6 if "e" in s.lower() else (len(s.split(".")[1].rstrip("0")) if "." in s else 0)


A = B = C = D = 0
fmt_bad = []
for r in rows:
    g = r["gold"]
    p = r["pred"]
    A += r["em_paper"]
    if p is not None:
        B += float(p) == float(g)
        D += strict_em(f"{p:.{min(dec(g),6)}f}", g)
    raw = answer_string(r.get("reply", ""))
    C += strict_em(raw, g)
    if not strict_em(raw, g) and p is not None and float(p) == float(g) and len(fmt_bad) < 8:
        fmt_bad.append((raw, g))

print(f"300 题（单轮基线）")
print(f"  A 我们的 EM（四舍五入）      : {100*A/n:5.2f}%")
print(f"  B 数值精确（float 全精度）   : {100*B/n:5.2f}%   ← 四舍五入贡献 {100*(A-B)/n:+.2f}pp")
print(f"  C 严格字符串（模型原始输出） : {100*C/n:5.2f}%   ← 格式贡献 {100*(B-C)/n:+.2f}pp")
print(f"  D 若按金标小数位格式化后      : {100*D/n:5.2f}%   ← 格式可补回 {100*(D-C)/n:+.2f}pp")
print()
print("数值对但字符串不等的例子（模型写法 → 金标）:")
for raw, g in fmt_bad:
    print(f"   {raw!r:24s} vs gold={g}")
