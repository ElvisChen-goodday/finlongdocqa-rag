#!/usr/bin/env python3
"""两条独立召回（表格路 / 正文路）各 top-30 → 并集 → 供 CE 精排
输出 lora/cands_two_path.jsonl: {id,q,gold,type,gold_pages,cand:[...],texts:{...}}
"""
import json, math, os, re, collections
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import torch

CORPUS = Path(r"D:/RAG/finlongdoc_corpus")
IDX = Path(r"D:/RAG/finlongdoc_index")
OUT = Path(r"D:/RAG/table_qa/lora")
TOPK = 30
TRE = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or in on for to by with from as at is are were was be been which what "
           "how much many does did do company year".split())
FRAME = [r"^what (percentage|percent|ratio|fraction) of ", r"^what (was|is|were|are) the ",
         r"^what (was|is|were|are) ", r"^how much (was|were|did|does) ", r"^how many ",
         r"^what ", r"^calculate the ", r"^compute the ", r"^by what percentage "]
GENERIC = set("""total totals revenue revenues net sales sale change changes percentage percent
amount amounts value values increase decrease increased decreased year years period end december
january february march april may june july august september october november 31 30 1 2 3 4 5 6
other including consolidated combined average per share reported fiscal""".split())


def norm_query(q):
    s = q.lower().strip().rstrip("?. ")
    changed = True
    while changed:
        changed = False
        for pat in FRAME:
            s2 = re.sub(pat, "", s)
            if s2 != s:
                s, changed = s2, True
    return s.strip()


def bm25(query, texts, pl):
    qt = [t for t in TRE.findall(query.lower()) if t not in STOP and len(t) > 1]
    docs = [[t for t in TRE.findall(texts[p].lower()) if t not in STOP and len(t) > 1] for p in pl]
    N = len(docs)
    avg = sum(len(x) for x in docs) / max(N, 1)
    df = collections.Counter()
    for x in docs:
        for t in set(x):
            df[t] += 1
    out = np.zeros(N, dtype=np.float32)
    for i, doc in enumerate(docs):
        tf = collections.Counter(doc)
        for t in qt:
            if t not in tf:
                continue
            w = 0.25 if (t in GENERIC or re.fullmatch(r"(19|20)\d\d", t)) else 1.0
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            f = tf[t]
            out[i] += w * idf * f * 2.5 / (f + 1.5 * (1 - 0.75 + 0.75 * len(doc) / avg))
    return out


def main():
    ids_file = os.environ.get("IDS_FILE", str(OUT / "test_ids.json"))
    if ids_file.endswith(".jsonl"):
        ids = [json.loads(l)["id"] for l in open(ids_file, encoding="utf-8") if l.strip()]
    else:
        ids = json.load(open(ids_file, encoding="utf-8"))["ids"]
    byid = {q["id"]: q for q in (json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8"))}
    qs = [byid[i] for i in ids if i in byid]

    meta = [json.loads(l) for l in open(IDX / "meta.jsonl", encoding="utf-8")]
    vecs = np.load(IDX / "vectors.npy")
    byrep = collections.defaultdict(list)
    for m in meta:
        byrep[(m["company"], m["year"])].append((m["page"], m["i"]))

    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    mdl = AutoModel.from_pretrained("BAAI/bge-m3", torch_dtype=torch.bfloat16, device_map="cuda").eval()
    with torch.no_grad():
        e = tok([norm_query(q["question"]) for q in qs], padding=True, truncation=True,
                max_length=512, return_tensors="pt").to("cuda")
        qv = torch.nn.functional.normalize(mdl(**e).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
    del mdl
    torch.cuda.empty_cache()

    cache = {}
    out = []
    for qi, q in enumerate(qs):
        key = (q["company"], q["year"])
        if key not in cache:
            d = json.loads((CORPUS / key[0] / (key[1] + ".json")).read_text(encoding="utf-8"))
            ptxt = {p["page"]: p["text"] for p in d["pages"]}
            ptbl = {p["page"] for p in d["pages"] if p["tables"]}
            rowlab = collections.defaultdict(list)
            for p in d["pages"]:
                for t in p["tables"]:
                    for r in t["rows"]:
                        rowlab[p["page"]].append(r["label"])
            cache[key] = (ptxt, ptbl, rowlab)
        ptxt, ptbl, rowlab = cache[key]
        pl, ids_ = zip(*byrep[key])
        s = vecs[list(ids_)].astype(np.float32) @ qv[qi]
        b = bm25(norm_query(q["question"]), ptxt, pl)
        mask = np.array([p in ptbl for p in pl])
        # 路 1：表格路（含表页 + BGE/BM25/行标签 RRF）
        qts = set(t for t in TRE.findall(norm_query(q["question"])) if t not in STOP and len(t) > 1)
        rowlex = {}
        for p, labels in rowlab.items():
            best = 0.0
            for lab in labels:
                lt = set(TRE.findall(lab.lower()))
                if lt and qts:
                    best = max(best, len(lt & qts) / len(qts))
            rowlex[p] = best
        tscore = collections.defaultdict(float)
        for arr in (s, b):
            order = np.argsort(-np.where(mask, arr, -1e9))
            for r, j in enumerate(order):
                tscore[pl[j]] += 1.0 / (60 + r)
        for r, p in enumerate(sorted(rowlex, key=lambda x: -rowlex[x])):
            tscore[p] += 1.0 / (60 + r)
        table_path = [p for p, _ in sorted(tscore.items(), key=lambda x: -x[1])][:TOPK]
        # 路 2：正文路（全页 BGE + BM25 RRF，无表格先验）
        xscore = collections.defaultdict(float)
        for arr in (s, b):
            order = np.argsort(-arr)
            for r, j in enumerate(order):
                xscore[pl[j]] += 1.0 / (60 + r)
        text_path = [p for p, _ in sorted(xscore.items(), key=lambda x: -x[1])][:TOPK]
        # 并集（保持分数序）
        merged = sorted(set(table_path) | set(text_path),
                        key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))
        out.append({"id": q["id"], "q": q["question"], "gold": float(q["answer"]), "type": q["type"],
                    "gold_pages": q["page_numbers"], "cand": merged,
                    "texts": {str(p): ptxt.get(p, "") for p in merged}})
        if qi % 60 == 0:
            print(f"  {qi}/{len(qs)}", flush=True)

    with open(OUT / os.environ.get("OUT_NAME", "cands_two_path.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    full = sum(1 for r in out if set(r["gold_pages"]) <= set(r["cand"]))
    avg = sum(len(r["cand"]) for r in out) / len(out)
    print(f"导出 {len(out)}｜平均候选 {avg:.1f} 页｜并集金标全中 {100*full/len(out):.2f}%")


if __name__ == "__main__":
    main()
