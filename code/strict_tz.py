"""尾零归一后的严格 EM（只在有原始答案文本的 300 题上算）。"""
import json
import re

from em_paper import answer_string, norm, strict_em


def norm_tz(s):
    """在论文归一化基础上，再去掉小数尾部的 0（'20.10' → '20.1'，'0.0' → '0'）。"""
    t = norm(s)
    if "." in t:
        a, b = t.split(".", 1)
        b = b.rstrip("0")
        t = a + ("." + b if b else "")
    return t


rows = [json.loads(l) for l in open("out_q4_5p300.jsonl", encoding="utf-8")]
n = len(rows)
a = c = ctz = 0
for r in rows:
    g = r["gold"]
    a += r["em_paper"]
    raw = answer_string(r.get("reply", ""))
    c += strict_em(raw, g)
    ctz += (raw is not None) and (norm_tz(raw) == norm_tz(g))

print(f"300 题单轮基线")
print(f"  A 我们的 EM（四舍五入）        : {100*a/n:5.2f}%")
print(f"  C 严格字符串（论文原文）        : {100*c/n:5.2f}%")
print(f"  C' 尾零归一后的严格字符串       : {100*ctz/n:5.2f}%  ← 比 C 补回 {100*(ctz-c)/n:+.2f}pp")
