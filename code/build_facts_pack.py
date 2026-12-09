#!/usr/bin/env python3
"""为远端 4B 验证打包"最小语料"：只含 300 题候选页的
   text（已有）+ row_vals + row_units（判官需要）
输出：lora/pack_reports.jsonl  每行一个 (company, year)
"""
import json
from pathlib import Path

CORPUS = Path(r"D:/RAG/finlongdoc_corpus")
CAND = Path(r"D:/RAG/table_qa/lora/cands_A15.jsonl")
QA = Path(r"D:/RAG/finlongdoc_qa.jsonl")
OUT = Path(r"D:/RAG/table_qa/lora/pack_reports.jsonl")

qa = {q["id"]: q for q in (json.loads(l) for l in open(QA, encoding="utf-8"))}
cands = [json.loads(l) for l in open(CAND, encoding="utf-8")]

need = {}      # (company, year) -> set(pages)
for r in cands:
    q = qa[r["id"]]
    need.setdefault((q["company"], q["year"]), set()).update(r["cand"])

out = open(OUT, "w", encoding="utf-8")
n_pages = 0
for (co, yr), pages in need.items():
    d = json.loads((CORPUS / co / f"{yr}.json").read_text(encoding="utf-8"))
    keep = {}
    for p in d["pages"]:
        if p["page"] not in pages:
            continue
        rows, vals, units = [], {}, {}
        for t in p.get("tables", []):
            scale = float(t.get("unit_scale") or 1.0)
            for r in t.get("rows", []):
                lab = (r.get("label") or "").strip().lower()
                if not lab:
                    continue
                rows.append(lab)
                units.setdefault(lab, scale)
                v = [float(c["num"]) for c in r.get("cells", []) if c.get("num") is not None]
                if v:
                    vals.setdefault(lab, []).extend(v)
        keep[str(p["page"])] = {"text": p.get("text", ""), "rows": rows,
                                "vals": vals, "units": units}
        n_pages += 1
    out.write(json.dumps({"company": co, "year": yr, "pages": keep}, ensure_ascii=False) + "\n")
out.close()

mb = OUT.stat().st_size / 1048576
print(f"打包报告 {len(need)} 份｜页 {n_pages:,}｜{mb:.1f} MB（gzip 后约 {mb*0.2:.1f} MB）")
