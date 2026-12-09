#!/usr/bin/env python3
"""DeepSeek API 评测：读 prompts jsonl → 调用 → 解析 ANSWER → 论文口径打分
用法：python deepseek_eval.py prompts_a15.jsonl out_ds_flash_5p.jsonl [--thinking off] [--model deepseek-flash]
"""
import json, os, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import requests

INP = sys.argv[1]
OUT = sys.argv[2]
MODEL = os.environ.get("DS_MODEL", "deepseek-flash")
THINK = os.environ.get("DS_THINK", "disabled")          # enabled / disabled
WORKERS = int(os.environ.get("DS_WORKERS", "8"))
KEY = os.environ["DEEPSEEK_API_KEY"]
URL = "https://api.deepseek.com/chat/completions"
NUM = re.compile(r"-?[\d,]+(?:\.\d+)?")


def to_num(s):
    t = s.strip().replace("$", "").replace("%", "").replace(",", "").replace(" ", "")
    t = t.rstrip("*.,")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    try:
        return -float(t) if neg else float(t)
    except Exception:
        return None


def parse_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text)
    if m:
        ns = NUM.findall(m[-1])
        if ns:
            v = to_num(ns[-1])
            if v is not None:
                return v
    for s in reversed(NUM.findall(text)):
        v = to_num(s)
        if v is not None:
            return v
    return None


def decimals(x):
    s = repr(float(x))
    if "e" in s.lower():
        return 6
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


def call(r, tries=5):
    body = {"model": MODEL, "messages": [{"role": "user", "content": r["prompt"]}],
            "temperature": 0, "max_tokens": 512, "stream": False,
            "thinking": {"type": THINK}}
    last = ""
    for k in range(tries):
        try:
            resp = requests.post(URL, json=body, timeout=180,
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
            if resp.status_code == 200:
                j = resp.json()
                msg = j["choices"][0]["message"]
                return msg.get("content") or "", j.get("usage", {}), msg.get("reasoning_content") or ""
            last = f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(last)


def main():
    rows = [json.loads(l) for l in open(INP, encoding="utf-8")]
    print(f"题 {len(rows)}｜模型 {MODEL}｜thinking={THINK}｜并发 {WORKERS}", flush=True)
    out = [None] * len(rows)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()
    tin = tout = 0

    def work(i):
        r = rows[i]
        try:
            text, usage, reason = call(r)
            pred = parse_answer(text)
            g = float(r["gold"])
            d = min(decimals(g), 6)
            rec = {"id": r["id"], "type": r.get("type"), "gold": g, "pred": pred,
                   "em2": pred is not None and round(pred, 2) == round(g, 2),
                   "em_paper": pred is not None and round(pred, d) == round(g, d),
                   "tol_paper": pred is not None and abs(pred - g) <= 1e-4 + 1e-3 * max(abs(g), 1e-12),
                   "reply": text[-400:], "pages": r.get("pages"), "usage": usage}
        except Exception as e:
            rec = {"id": r["id"], "type": r.get("type"), "gold": float(r["gold"]), "pred": None,
                   "em2": False, "em_paper": False, "tol_paper": False, "error": str(e)[:300],
                   "pages": r.get("pages")}
        out[i] = rec
        with lock:
            done[0] += 1
            if done[0] % 40 == 0:
                n = done[0]
                el = time.time() - t0
                em2 = sum(1 for x in out[:i+1] if x and x["em2"])
                emp = sum(1 for x in out[:i+1] if x and x["em_paper"])
                print(f"  {n}/{len(rows)}  EM2 {100*em2/n:.1f}%  EM论文 {100*emp/n:.1f}%  "
                      f"{el:.0f}s  eta {el/n*(len(rows)-n):.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(work, range(len(rows))))

    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(out)
    em2 = sum(1 for r in out if r["em2"])
    emp = sum(1 for r in out if r["em_paper"])
    tol = sum(1 for r in out if r["tol_paper"])
    err = sum(1 for r in out if r.get("error"))
    tin = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in out)
    tout = sum(r.get("usage", {}).get("completion_tokens", 0) for r in out)
    print(f"\n== {OUT}｜{n} 题｜EM2 {100*em2/n:.2f}%｜EM(论文) {100*emp/n:.2f}%｜Tol(论文) {100*tol/n:.2f}%"
          f"｜失败 {err}｜{(time.time()-t0)/60:.1f} 分钟 ==")
    print(f"token：输入 {tin:,}｜输出 {tout:,}")


if __name__ == "__main__":
    main()
