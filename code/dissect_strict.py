"""拆解严格 EM 的差距：模型 ANSWER 行到底写了什么。"""
import json
import re

from em_paper import norm, strict_em

rows = [json.loads(l) for l in open("out_judge_full_strict.jsonl", encoding="utf-8")]
NUM = re.compile(r"[-+]?[\d,.]+")

pure = extra = none = 0
strict_full = strict_lead = 0
examples = []
for r in rows:
    m = re.findall(r"ANSWER:\s*(.+)", r.get("reply", "") or "")
    if not m:
        none += 1
        continue
    raw = m[-1].strip()
    strict_full += strict_em(raw, r["gold"])
    nums = NUM.findall(raw)
    lead = nums[0] if nums else None
    strict_lead += strict_em(lead, r["gold"])
    if nums and norm(raw) == norm(lead):
        pure += 1
    else:
        extra += 1
        if len(examples) < 10:
            examples.append(raw[:80])

n = len(rows)
print(f"全量 {n} 题")
print(f"ANSWER 行是纯数字        : {pure:4d} ({100*pure/n:.1f}%)")
print(f"ANSWER 行带额外文字/格式 : {extra:4d} ({100*extra/n:.1f}%)")
print(f"没有 ANSWER 行           : {none:4d} ({100*none/n:.1f}%)")
print()
print(f"严格 EM（整段 ANSWER）    : {100*strict_full/n:.2f}%")
print(f"严格 EM（只取首个数字）   : {100*strict_lead/n:.2f}%   ← 差 {100*(strict_lead-strict_full)/n:+.2f}pp")
print()
print("带额外内容的样例：")
for e in examples:
    print("  ", repr(e))
