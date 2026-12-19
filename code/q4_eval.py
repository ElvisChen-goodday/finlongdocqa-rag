#!/usr/bin/env python3
"""Qwen4(OpenAI 兼容) 跑 A15 prompt 评测

用法：
  Q4_KEY=... python q4_eval.py prompts_a15.jsonl out_q4_5p.jsonl [--workers 4] [--rpm 28]
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import fdl_paths as P

BASE = os.environ.get("Q4_BASE", "http://localhost:8001/v1")
MODEL = os.environ.get("Q4_MODEL", "Qwen4-35B-A3B-NVFP4")
KEY = os.environ["Q4_KEY"]
NUM = re.compile(r"-?[\d,]+(?:\.\d+)?")


def to_num(s):
    t = s.strip().replace("$", "").replace("%", "").replace(",", "").replace(" ", "").rstrip("*.,")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    try:
        return -float(t) if neg else float(t)
    except Exception:
        return None


def parse_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text or "")
    if m:
        ns = NUM.findall(m[-1])
        if ns:
            v = to_num(ns[-1])
            if v is not None:
                return v
    for s in reversed(NUM.findall(text or "")):
        v = to_num(s)
        if v is not None:
            return v
    return None


def decimals(x):
    s = repr(float(x))
    if "e" in s.lower():
        return 6
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


class RateLimiter:
    """30 请求/分钟（留点余量 → 默认 28）"""

    def __init__(self, rpm):
        self.interval = 60.0 / rpm
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            if now < self.next_t:
                time.sleep(self.next_t - now)
                now = time.time()
            self.next_t = now + self.interval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=int, default=28)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8")]
    lim = RateLimiter(args.rpm)
    out = [None] * len(rows)
    t0 = time.time()
    done = [0]
    lock = threading.Lock()

    def work(i):
        r = rows[i]
        body = {"model": MODEL, "messages": [{"role": "user", "content": r["prompt"]}],
                "max_tokens": args.max_tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False}}
        last = ""
        for attempt in range(5):
            lim.wait()
            try:
                resp = requests.post(f"{BASE}/chat/completions", json=body, timeout=300,
                                     headers={"Authorization": "Bearer " + KEY})
                if resp.status_code == 200:
                    j = resp.json()
                    m = j["choices"][0]["message"]
                    txt = (m.get("content") or "").strip()
                    pred = parse_answer(txt)
                    g = float(r["gold"])
                    d = min(decimals(g), 6)
                    out[i] = {"id": r["id"], "type": r.get("type"), "gold": g, "pred": pred,
                              "em2": pred is not None and round(pred, 2) == round(g, 2),
                              "em_paper": pred is not None and round(pred, d) == round(g, d),
                              "tol": pred is not None and abs(pred - g) <= 1e-4 + 1e-3 * max(abs(g), 1e-12),
                              "reply": txt[-400:], "pages": r.get("pages"),
                              "usage": j.get("usage", {})}
                    break
                last = f"HTTP {resp.status_code}: {resp.text[:120]}"
                if resp.status_code == 429:
                    time.sleep(10)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        if out[i] is None:
            out[i] = {"id": r["id"], "gold": float(r["gold"]), "pred": None, "em2": False,
                      "em_paper": False, "tol": False, "error": last[:200], "pages": r.get("pages")}
        with lock:
            done[0] += 1
            n = done[0]
            if n % 20 == 0:
                el = time.time() - t0
                em2 = sum(1 for x in out[:i + 1] if x and x["em2"])
                emp = sum(1 for x in out[:i + 1] if x and x["em_paper"])
                print(f"  {n}/{len(rows)}  EM2 {100*em2/n:.1f}%  EM论文 {100*emp/n:.1f}%  "
                      f"{el/n:.1f}s/题  eta {el/n*(len(rows)-n)/60:.0f}min", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, range(len(rows))))

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out)
    em2 = sum(r["em2"] for r in out)
    emp = sum(r["em_paper"] for r in out)
    tol = sum(r["tol"] for r in out)
    err = sum(1 for r in out if r.get("error"))
    tin = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in out)
    tout = sum(r.get("usage", {}).get("completion_tokens", 0) for r in out)
    print(f"\n== {args.out}｜{n} 题｜EM2 {100*em2/n:.2f}%｜EM(论文) {100*emp/n:.2f}%｜Tol {100*tol/n:.2f}%"
          f"｜失败 {err}｜{(time.time()-t0)/60:.1f} 分钟")
    print(f"token：输入 {tin:,}｜输出 {tout:,}")


if __name__ == "__main__":
    main()
