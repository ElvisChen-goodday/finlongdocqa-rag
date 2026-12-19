#!/usr/bin/env python3
"""B 臂：双路并集前 30 页 prompt（与 A 臂同 SYS/SHOT 格式）"""
import json
import fdl_paths as P

CAND = str(P.LORA_DIR / "cands_two_path.jsonl")
OUT = str(P.LORA_DIR / "prompts_b30.jsonl")
KEEP = 30
MAXC = 220000
SYS = ("You are a financial analyst. You are given pages from a company's annual report (10-K) in "
       "markdown. Answer the question with a single numeric answer. If the question asks for a "
       "percentage, answer in percent (e.g. 12.77 not 0.1277). Be brief: at most one short "
       "calculation, then the final line: ANSWER: <number>")
SHOT = ("Q: A company reported net sales of $1,200 million in 2023 and $1,000 million in 2022. "
        "What was the percentage increase in net sales?\n"
        "A: (1200 - 1000) / 1000 * 100 = 20.0\nANSWER: 20.0")

rows = [json.loads(l) for l in open(CAND, encoding="utf-8")]
full = n_any = 0
L = []
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        pages = sorted(r["cand"][:KEEP])
        gold = set(r["gold_pages"])
        full += gold <= set(pages)
        n_any += bool(gold & set(pages))
        body = "\n\n".join("[page %d]\n%s" % (pg, r["texts"].get(str(pg), "")) for pg in pages)[:MAXC]
        prompt = SYS + "\n\n" + SHOT + "\n\n--- Document ---\n" + body \
                 + "\n--- End ---\n\nQ: " + r["q"] + "\nA:"
        L.append(len(prompt))
        f.write(json.dumps({"id": r["id"], "type": r.get("type"), "gold": r["gold"],
                            "pages": pages, "prompt": prompt}, ensure_ascii=False) + "\n")
n = len(rows)
print(f"导出 {n} 条｜平均 {sum(L)/n:,.0f} 字符｜最大 {max(L):,}")
print(f"金标全在 top-{KEEP}: {100*full/n:.2f}%｜任一命中 {100*n_any/n:.2f}%")
