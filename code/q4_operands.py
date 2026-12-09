#!/usr/bin/env python3
"""Operand-first：定位器给出「操作数 + 公式」→ 规则核验单元格 → Python 计算。

与"后置核验（solve 完再查引用）"的区别：
  定位器**看不到任何答案**，只找数 → 核验发生在计算之前 → 错数拦在计算前，
  且答案由已验证的操作数推出，不存在"把正确答案改坏"。

输出三个数：
  ① 操作数可核验比例（表格型 vs 文本型）
  ② 规则计算答案 vs solver 答案的一致率、各自 EM
  ③ 核验失败时是否真的答错（前置核验的精确率）
"""
import argparse
import ast
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = os.environ.get("Q4_BASE", "http://192.168.1.48:8001/v1")
MODEL = os.environ.get("Q4_MODEL", "Qwen4-35B-A3B-NVFP4")
KEY = os.environ["Q4_KEY"]
CORPUS = Path(r"D:/RAG/finlongdoc_corpus")

SYS = ("You are a financial analyst working ONLY from the given report pages. "
       "Locate the exact table cells needed to answer the question, then give the formula.\n"
       "Rules:\n"
       "- Copy the row label and column header EXACTLY as printed on the page.\n"
       "- Put the number EXACTLY as printed (do not rescale thousands/millions).\n"
       "- If a needed figure is not on these pages, set found=false and list it in missing.\n"
       "Return ONLY compact JSON:\n"
       '{"found": true, "operands": [{"page": 47, "row": "<row label>", "col": "<column header>", '
       '"value": 21729}], "formula": "<python expression over v1, v2, ... in operand order>", '
       '"missing": []}\n'
       "No prose, no markdown fences.")

NUM = re.compile(r"-?[\d,]+(?:\.\d+)?")


def to_num(s):
    t = str(s).strip().replace("$", "").replace("%", "").replace(",", "").replace(" ", "")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    try:
        return -float(t) if neg else float(t)
    except Exception:
        return None


def decimals(x):
    s = repr(float(x))
    return 6 if "e" in s.lower() else (len(s.split(".")[1].rstrip("0")) if "." in s else 0)


def em_ok(pred, gold):
    if pred is None:
        return False, False
    d = min(decimals(gold), 6)
    return (round(pred, d) == round(gold, d),
            abs(pred - gold) <= 1e-4 + 1e-3 * max(abs(gold), 1e-12))


TOK = re.compile(r"[a-z][a-z0-9\-]+")


def toks(s):
    return set(TOK.findall((s or "").lower()))


class CellIndex:
    """(company, year) → {page: {row_label: {col: (num, scale)}}}，按需加载 + 缓存。"""

    def __init__(self):
        self.cache = {}
        self.lock = threading.Lock()

    def get(self, company, year):
        key = (company, year)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        p = CORPUS / company / f"{year}.json"
        idx = {}
        if p.exists():
            d = json.load(open(p, encoding="utf-8"))
            for pg in d["pages"]:
                rows = {}
                for t in pg.get("tables") or []:
                    scale = t.get("unit_scale") or 1
                    for r in t.get("rows") or []:
                        lab = (r.get("label") or "").strip()
                        if not lab:
                            continue
                        cells = rows.setdefault(lab, {})
                        for c in r.get("cells") or []:
                            if c.get("num") is None:
                                continue
                            cells.setdefault((c.get("col") or "").strip(), (float(c["num"]), scale))
                if rows:
                    idx[int(pg["page"])] = rows
        with self.lock:
            self.cache[key] = idx
        return idx


def match_row(rows, label):
    """标签模糊匹配：token 重叠 ≥0.5，返回 (best_label, cells) 或 (None, None)。"""
    want = toks(label)
    if not want:
        return None, None
    best, bl = 0.0, None
    for lab, cells in rows.items():
        lt = toks(lab)
        if not lt:
            continue
        j = len(lt & want) / len(want)
        if j > best:
            best, bl = j, lab
    if bl is not None and best >= 0.5:
        return bl, rows[bl]
    return None, None


def pick_col(cells, col, year):
    """列匹配：优先精确/包含，其次含年份；返回 (col_name, num) 或 (None, None)。"""
    cands = list(cells.items())
    if not cands:
        return None, None
    if col:
        c = col.strip().lower()
        for name, (num, _) in cands:
            if name.strip().lower() == c:
                return name, num
        for name, (num, _) in cands:
            if c in name.strip().lower() or name.strip().lower() in c:
                return name, num
    for name, (num, _) in cands:
        if str(year) in name:
            return name, num
    name, (num, _) = cands[0]
    return name, num


ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub,
           ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Mod)


def safe_eval(expr, values):
    """只允许数字与四则运算；公式里可用 v1, v2 ..."""
    expr = (expr or "").strip()
    if not expr:
        return None
    env = {f"v{i+1}": v for i, v in enumerate(values)}
    for k, v in env.items():
        expr = re.sub(rf"\b{k}\b", f"({v!r})", expr)
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
    try:
        val = eval(compile(tree, "<f>", "eval"), {"__builtins__": {}}, {})
        return float(val)
    except Exception:
        return None


class Limiter:
    def __init__(self, rpm):
        self.iv = 60.0 / rpm
        self.lock = threading.Lock()
        self.next = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            if now < self.next:
                time.sleep(self.next - now)
                now = time.time()
            self.next = now + self.iv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=int, default=28)
    ap.add_argument("--pages", default="a15", choices=["a15", "b30"], help="查看哪一套页")
    ap.add_argument("--out", default="operands.jsonl")
    args = ap.parse_args()

    # 页文本：从 prompt 里取（与 solver 看到的逐字相同）
    src = "lora/prompts_a15.jsonl" if args.pages == "a15" else "lora/prompts_b30.jsonl"
    docs = {}
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        m = re.search(r"--- Document ---\n(.*?)\n--- End ---", r["prompt"], re.S)
        docs[r["id"]] = m.group(1) if m else ""

    meta = {}
    for line in open("lora/cands_A15.jsonl", encoding="utf-8"):
        r = json.loads(line)
        meta[r["id"]] = {"q": r["q"], "gold": float(r["gold"]),
                         "company": r["id"] and None}   # company/year 从 out_A15 取
    qa = {q["id"]: q for q in (json.loads(l) for l in open(am_path(), encoding="utf-8") if l.strip())}
    sel = {}
    for line in open("out_A15.jsonl" if args.pages == "a15" else "out_q4_30p300.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("pages"):
            sel[r["id"]] = r["pages"]

    solver = {}
    for line in open("out_q4_5p300.jsonl" if args.pages == "a15" else "out_q4_30p300.jsonl",
                     encoding="utf-8"):
        r = json.loads(line)
        solver[r["id"]] = r

    ids = [i for i in solver if i in docs][: args.limit]
    print(f"题 {len(ids)}｜页源 {src}｜页数 中位 "
          f"{sorted(len(sel.get(i, [])) for i in ids)[len(ids)//2] if ids else 0}", flush=True)

    idx = CellIndex()
    lim = Limiter(args.rpm)
    out = [None] * len(ids)
    done = [0]
    lock = threading.Lock()
    t0 = time.time()

    def work(n):
        qid = ids[n]
        q = qa[qid]
        body = {"model": MODEL,
                "messages": [{"role": "system", "content": SYS},
                             {"role": "user", "content": f"# Question\n{q['question']}\n\n"
                                                         f"--- Report pages ---\n{docs[qid]}\n--- End ---"}],
                "temperature": 0, "max_tokens": 500,
                "chat_template_kwargs": {"enable_thinking": False}}
        txt = ""
        for k in range(4):
            lim.wait()
            try:
                r = requests.post(f"{BASE}/chat/completions", json=body, timeout=300,
                                  headers={"Authorization": "Bearer " + KEY})
                if r.status_code == 200:
                    txt = r.json()["choices"][0]["message"].get("content") or ""
                    break
                if r.status_code == 429:
                    time.sleep(10)
            except Exception:
                pass
            time.sleep(1.5 * (k + 1))

        parsed = {}
        try:
            m = re.search(r"\{.*\}", txt, re.S)
            parsed = json.loads(m.group(0)) if m else {}
        except Exception:
            parsed = {}

        ops = parsed.get("operands") or []
        cidx = idx.get(q["company"], str(q["year"]))
        checked = []
        for op in ops:
            pg = op.get("page")
            if pg is None:
                try:
                    pg = int(re.findall(r"\d+", str(op.get("page", "")))[0])
                except Exception:
                    pg = None
            rows = cidx.get(int(pg)) if pg is not None else None
            if not rows:
                checked.append({"op": op, "status": "no_page"})
                continue
            lab, cells = match_row(rows, op.get("row", ""))
            if lab is None:
                checked.append({"op": op, "status": "no_row"})
                continue
            col, num = pick_col(cells, op.get("col", ""), q["year"])
            val = to_num(op.get("value"))
            if val is None:
                checked.append({"op": op, "status": "no_value", "row": lab, "col": col})
                continue
            scale = cells.get(col, (0.0, 1))[1] or 1
            good = any(abs(val * s - num) <= max(1e-6, 1e-4 * max(abs(num), 1e-9))
                       for s in (1.0, scale, 1 / scale if scale else 1.0))
            other = [c for c, (nn, _) in cells.items()
                     if abs(val - nn) <= max(1e-6, 1e-4 * max(abs(nn), 1e-9))]
            checked.append({"op": op, "status": "ok" if good else
                            ("wrong_col" if other else "value_mismatch"),
                            "row": lab, "col": col, "cell": num, "other_cols": other[:3]})

        n_ok = sum(1 for c in checked if c["status"] == "ok")
        all_ok = bool(checked) and n_ok == len(checked)
        calc = None
        if all_ok and parsed.get("formula"):
            vals = []
            for c in checked:
                scale = 1.0
                vals.append(c["cell"] * scale)
            calc = safe_eval(parsed["formula"], vals)

        e_calc, t_calc = em_ok(calc, float(q["answer"]))
        s = solver[qid]
        out[n] = {"id": qid, "gold": float(q["answer"]), "found": parsed.get("found"),
                  "missing": parsed.get("missing"), "formula": parsed.get("formula"),
                  "n_ops": len(ops), "n_ok": n_ok, "all_ok": all_ok,
                  "checked": checked, "calc": calc, "calc_em": e_calc, "calc_tol": t_calc,
                  "solver_pred": s["pred"], "solver_em": s["em_paper"], "solver_tol": s["tol"],
                  "raw": txt[:300]}
        with lock:
            done[0] += 1
            if done[0] % 20 == 0:
                el = time.time() - t0
                print(f"  {done[0]}/{len(ids)}  {el/done[0]:.1f}s/题  "
                      f"eta {el/done[0]*(len(ids)-done[0])/60:.0f}min", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, range(len(ids))))

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out)
    has_ops = sum(1 for r in out if r["n_ops"])
    all_ok = sum(1 for r in out if r["all_ok"])
    calc_n = sum(1 for r in out if r["calc"] is not None)
    st = {}
    for r in out:
        for c in r["checked"]:
            st[c["status"]] = st.get(c["status"], 0) + 1
    tot_ops = sum(len(r["checked"]) for r in out)

    print(f"\n===== Operand-first（{n} 题）=====")
    print(f"① 给出操作数的题 {has_ops}/{n} = {100*has_ops/n:.1f}%"
          f"｜操作数全部核验通过 {all_ok}/{n} = {100*all_ok/n:.1f}%")
    print(f"   操作数共 {tot_ops} 个：" + "｜".join(f"{k} {v}" for k, v in
                                                sorted(st.items(), key=lambda x: -x[1])))
    print(f"② 规则算出答案 {calc_n}/{n}｜其 EM {100*sum(r['calc_em'] for r in out)/max(calc_n,1):.1f}%"
          f"（占全量 {100*sum(r['calc_em'] for r in out)/n:.1f}%）")
    print(f"   solver 单轮   EM {100*sum(r['solver_em'] for r in out)/n:.1f}%"
          f"｜Tol {100*sum(r['solver_tol'] for r in out)/n:.1f}%")
    both = [r for r in out if r["calc"] is not None and r["solver_pred"] is not None]
    if both:
        agree = sum(1 for r in both if abs(r["calc"] - r["solver_pred"]) <=
                    1e-6 + 1e-3 * max(abs(r["calc"]), 1e-12))
        print(f"   规则 vs solver 一致 {agree}/{len(both)} = {100*agree/len(both):.1f}%"
              f"｜一致时规则对 {100*sum(r['calc_em'] for r in both if abs(r['calc']-r['solver_pred'])<=1e-6+1e-3*max(abs(r['calc']),1e-12))/max(agree,1):.1f}%")
    # ③ 核验失败是否真的答错
    bad = [r for r in out if r["n_ops"] and not r["all_ok"]]
    if bad:
        print(f"③ 核验失败的题 {len(bad)}｜其中 solver 确实答错 "
              f"{sum(1 for r in bad if not r['solver_em'])} = "
              f"{100*sum(1 for r in bad if not r['solver_em'])/len(bad):.1f}%  ← 前置核验精确率")
    print(f"耗时 {(time.time()-t0)/60:.1f} 分钟")


def am_path():
    return r"D:/RAG/finlongdoc_qa.jsonl"


if __name__ == "__main__":
    main()
