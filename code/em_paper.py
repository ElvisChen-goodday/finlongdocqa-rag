#!/usr/bin/env python3
"""论文口径（FinLongDocQA §A.3）的评测实现。

Normalization: 去逗号、货币符号、空白；括号负数 → −1234。
EM  = 归一化后**字符串完全相等**（不是数值比较）。
Tol = |â−a| ≤ 1e-4 + 1e-3·max(|a|,1e-12)。
F1  = 归一化字符串的 token 级 F1。

未实现：论文的"百分比按题干 cue 统一成小数/百分数"——我们数据集没有该 flag，
所以百分数题按原样比较（这一处我们比论文略严）。
"""
import re

CUR = "$€£¥"
TOK = re.compile(r"[0-9a-zA-Z]+(?:[.,][0-9]+)*")


def norm(s):
    """论文归一化：返回可直接字符串比较的形式。"""
    if s is None:
        return ""
    t = str(s).strip()
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    t = re.sub(r"[" + CUR + r",\s]", "", t)
    t = t.replace("%", "")
    t = t.rstrip(".")
    if neg and not t.startswith("-"):
        t = "-" + t
    return t


def strict_em(pred, gold):
    """pred 可以是模型原始答案字符串；gold 是数值或字符串。"""
    if pred is None:
        return False
    return norm(pred) == norm(gold)


def tol(pred_num, gold_num):
    if pred_num is None:
        return False
    return abs(pred_num - gold_num) <= 1e-4 + 1e-3 * max(abs(gold_num), 1e-12)


def f1(pred, gold):
    a = TOK.findall(norm(pred).lower())
    b = TOK.findall(norm(gold).lower())
    if not a or not b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    common = sum((ca & cb).values())
    if not common:
        return 0.0
    p = common / len(a)
    r = common / len(b)
    return 2 * p * r / (p + r)


def answer_string(reply):
    """从模型回复里抽最后一行的 ANSWER: 值（含原始格式）。"""
    m = re.findall(r"ANSWER:\s*(.+)", reply or "")
    if m:
        return m[-1].strip()
    return None
