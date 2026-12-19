#!/usr/bin/env python3
"""A15 的 5 页 prompt（与 rerank_and_gen 完全同格式，不含邻页块）→ 供 API 对照"""
import json
import fdl_paths as P

CAND = str(P.LORA_DIR / "cands_A15.jsonl")
OUT5 = str(P.RESULTS_DIR / "out_A15.jsonl")
OUT = str(P.LORA_DIR / "prompts_a15.jsonl")
MAXC = 30000
SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) in "
       "markdown. Answer the question with a single numeric answer. If the question asks for a "
       "percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one short "
       "calculation, then the final line: ANSWER: <number>")
SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
        "What was the percentage increase in net sales?\n"
        "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")

rows = [json.loads(l) for l in open(CAND, encoding="utf-8")]
sel = {r["id"]: r["pages"] for r in (json.loads(l) for l in open(OUT5, encoding="utf-8"))}
L = []
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        pages = sorted(sel[r["id"]])
        body = "\n\n".join("[page %d]\n%s" % (pg, r["texts"].get(str(pg), "")) for pg in pages)[:MAXC]
        prompt = SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body \
                 + "\n--- End ---\n\nQ: " + r["q"] + "\nA:"
        L.append(len(prompt))
        f.write(json.dumps({"id": r["id"], "type": r.get("type"), "gold": r["gold"],
                            "pages": pages, "prompt": prompt}, ensure_ascii=False) + "\n")
print(f"导出 {len(L)} 条｜平均 {sum(L)/len(L):,.0f} 字符｜最大 {max(L):,}")
