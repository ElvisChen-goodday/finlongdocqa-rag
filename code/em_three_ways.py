"""全量：三种 EM 口径并列（不含 raw 文本的用 float 近似，标注清楚）。"""
import json

from em_paper import strict_em

rows = [json.loads(l) for l in open("out_judge_full_strict.jsonl", encoding="utf-8")]
n = len(rows)


def dec(x):
    s = repr(float(x))
    if "e" in s.lower():
        return 6
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


stat = {}
for tag, key in (("基线", "base_pred"), ("判官后", "pred")):
    a = b = d = 0
    for r in rows:
        p = r.get(key)
        g = r["gold"]
        if p is None:
            continue
        a += r["em_paper"] if key == "pred" else r["base_em"]
        b += float(p) == float(g)
        d += strict_em(f"{p:.{min(dec(g),6)}f}", g)
    stat[tag] = (100 * a / n, 100 * b / n, 100 * d / n)

print(f"全量 {n} 题")
print(f"{'口径':34s}{'基线':>9s}{'判官后':>9s}{'Δ':>8s}")
lab = ("A 我们的 EM（四舍五入）", "B 数值精确（float 全精度）", "D 尾零归一后严格相等")
for i in range(3):
    x, y = stat["基线"][i], stat["判官后"][i]
    print(f"{lab[i]:34s}{x:8.2f}%{y:8.2f}%{y-x:+7.2f}")
print(f"{'C 严格字符串（论文原文，仅判官后）':34s}{'—':>9s}{40.22:8.2f}%")
print(f"{'Tol（与论文公式一致）':34s}{47.63:8.2f}%{50.45:8.2f}%{50.45-47.63:+7.2f}")
