"""EM / Tol / F1 under every defensible reading of the paper's §A.3 normalization.

Every number is computed from the result JSONL — no literals in this file. If a field a
metric needs is absent the script exits with an error instead of falling back to a
hand-typed value.

Required per-row fields (written by q4_judge_full.py / q4_judge3.py):
    gold, pred, base_pred, em_paper, base_em, tol, base_tol, strict_em, base_strict,
    reply, base_reply

Usage:
    python em_three_ways.py [out_judge_full_strict.jsonl]
"""
import json
import sys

from em_paper import answer_string, f1, norm

REQUIRED = ("gold", "pred", "base_pred", "em_paper", "base_em",
            "tol", "base_tol", "strict_em", "base_strict", "reply", "base_reply")


def ans_text(s):
    """Accept either an already-extracted answer string or a raw model reply."""
    a = answer_string(s)
    return s if a is None else a


def norm_tz(s):
    """Paper normalization, then strip trailing zeros of the fractional part.

    '20.10' -> '20.1', '0.0' -> '0'. Needed because gold answers are stored as floats:
    str(23.0) == '23.0', while a correct model may answer '23'.
    """
    t = norm(s)
    if "." in t:
        a, b = t.split(".", 1)
        b = b.rstrip("0")
        t = a + ("." + b if b else "")
    return t


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "out_judge_full_strict.jsonl"
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        sys.exit(f"{path}: empty")
    missing = [k for k in REQUIRED if k not in rows[0]]
    if missing:
        sys.exit(
            f"{path}: missing field(s) {missing}\n"
            "Strict EM / F1 cannot be reconstructed from rounded floats. Re-run with the\n"
            "current q4_judge_full.py, which persists the raw answers."
        )
    n = len(rows)

    def em2(p, g):
        return p is not None and round(float(p), 2) == round(float(g), 2)

    keys = ("em2_base", "em2", "em*_base", "em*", "exact_base", "exact",
            "tz_base", "tz", "strict_base", "strict", "tol_base", "tol")
    acc = dict.fromkeys(keys, 0)
    f1_base = f1_sum = 0.0
    for r in rows:
        g = r["gold"]
        acc["em2_base"] += em2(r["base_pred"], g)
        acc["em2"] += em2(r["pred"], g)
        acc["em*_base"] += bool(r["base_em"])
        acc["em*"] += bool(r["em_paper"])
        acc["exact_base"] += r["base_pred"] is not None and float(r["base_pred"]) == float(g)
        acc["exact"] += r["pred"] is not None and float(r["pred"]) == float(g)
        acc["tz_base"] += norm_tz(ans_text(r["base_reply"])) == norm_tz(str(g))
        acc["tz"] += norm_tz(ans_text(r["reply"])) == norm_tz(str(g))
        acc["strict_base"] += bool(r["base_strict"])
        acc["strict"] += bool(r["strict_em"])
        acc["tol_base"] += bool(r["base_tol"])
        acc["tol"] += bool(r["tol"])
        f1_base += f1(r["base_reply"], g)
        f1_sum += f1(r["reply"], g)

    def line(label, kb, kj):
        b, j = 100 * acc[kb] / n, 100 * acc[kj] / n
        print(f"{label:44s}{b:9.2f}%{j:9.2f}%{j - b:+8.2f}")

    print(f"{path}｜{n} 题｜基线 → 判官后")
    print(f"{'口径':44s}{'基线':>10s}{'判官':>10s}{'Δ':>8s}")
    line("EM2（两边 2 位小数）", "em2_base", "em2")
    line("EM*（四舍五入到金标小数位 — 旧口径）", "em*_base", "em*")
    line("数值精确（float 全精度）", "exact_base", "exact")
    line("严格字符串 + 尾零归一", "tz_base", "tz")
    line("严格字符串（论文原文）", "strict_base", "strict")
    line("Tol（论文公式，无歧义）", "tol_base", "tol")
    print(f"{'F1（token 级）':44s}{100 * f1_base / n:9.2f}%{100 * f1_sum / n:9.2f}%"
          f"{100 * (f1_sum - f1_base) / n:+8.2f}")


if __name__ == "__main__":
    main()
