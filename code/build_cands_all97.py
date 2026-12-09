#!/usr/bin/env python3
"""A/B 方案覆盖扫描（无 CE 部分，秒级）
A1: 并集 15+15 → 按混合分取 top-5
B1: 表格路 top-3 + 正文路 top-2（各按本路分数）
对照: 单路 30 / 并集 30+30
同时导出 A 的候选（15+15）供 CE 精排
"""
import json, math, os, re, collections, random
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import torch

CORPUS = Path(r"D:/RAG/finlongdoc_corpus")
IDX = Path(r"D:/RAG/finlongdoc_index")
OUT = Path(r"D:/RAG/table_qa/lora")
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
    meta_ids = json.load(open(OUT / "test_ids.json", encoding="utf-8"))
    tc = set(meta_ids["test_companies"])
    qa_all = [json.loads(l) for l in open(r"D:/RAG/finlongdoc_qa.jsonl", encoding="utf-8") if l.strip()]
    qs = [q for q in qa_all if q["company"] in tc]          # 97 家全量 1,462 题
    ids = [q["id"] for q in qs]
    byid = {q["id"]: q for q in qa_all}
    print(f"测试公司 {len(tc)} 家 → 题目 {len(qs)}", flush=True)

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

    rc = {}
    def rep(key):
        if key not in rc:
            d = json.loads((CORPUS / key[0] / (key[1] + ".json")).read_text(encoding="utf-8"))
            ptxt = {p["page"]: p["text"] for p in d["pages"]}
            ptbl = {p["page"] for p in d["pages"] if p["tables"]}
            rowlab = collections.defaultdict(list)
            for p in d["pages"]:
                for t in p["tables"]:
                    for r in t["rows"]:
                        rowlab[p["page"]].append(r["label"])
            rc[key] = (ptxt, ptbl, rowlab)
        return rc[key]

    stat = collections.Counter()
    a_cands = []
    for qi, q in enumerate(qs):
        key = (q["company"], q["year"])
        ptxt, ptbl, rowlab = rep(key)
        pl, ids_ = zip(*byrep[key])
        s = vecs[list(ids_)].astype(np.float32) @ qv[qi]
        b = bm25(norm_query(q["question"]), ptxt, pl)
        mask = np.array([p in ptbl for p in pl])
        qts = set(t for t in TRE.findall(norm_query(q["question"])) if t not in STOP and len(t) > 1)
        rowlex = {}
        for p, labels in rowlab.items():
            best = 0.0
            for lab in labels:
                lt = set(TRE.findall(lab.lower()))
                if lt and qts:
                    best = max(best, len(lt & qts) / len(qts))
            rowlex[p] = best
        # 表格路
        tscore = collections.defaultdict(float)
        for arr in (s, b):
            order = np.argsort(-np.where(mask, arr, -1e9))
            for r, j in enumerate(order):
                tscore[pl[j]] += 1.0 / (60 + r)
        for r, p in enumerate(sorted(rowlex, key=lambda x: -rowlex[x])):
            tscore[p] += 1.0 / (60 + r)
        tpath = [p for p, _ in sorted(tscore.items(), key=lambda x: -x[1])]
        # 正文路
        xscore = collections.defaultdict(float)
        for arr in (s, b):
            order = np.argsort(-arr)
            for r, j in enumerate(order):
                xscore[pl[j]] += 1.0 / (60 + r)
        xpath = [p for p, _ in sorted(xscore.items(), key=lambda x: -x[1])]
        gold = set(q["page_numbers"])

        variants = {
            "单路 表格 top-30 → 取3": None,   # 占位，下面单独算
        }
        # 对照：单路 30 / 并集30+30 / A1 并集15+15 / B1 3+2
        sets = {
            "对照 表格路top5": tpath[:5],
            "对照 正文路top5": xpath[:5],
            "对照 并集30+30 top5": sorted(set(tpath[:30]) | set(xpath[:30]),
                                       key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))[:5],
            "A1 并集15+15 top5": sorted(set(tpath[:15]) | set(xpath[:15]),
                                      key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))[:5],
            "B1 表格3+正文2": tpath[:3] + [p for p in xpath if p not in tpath[:3]][:2],
        }
        for name, sel in sets.items():
            stat[name + "__n"] += 1
            if gold <= set(sel):
                stat[name] += 1
        # 导出 A 候选
        merged15 = sorted(set(tpath[:15]) | set(xpath[:15]),
                          key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))
        a_cands.append({"id": q["id"], "q": q["question"], "gold": float(q["answer"]),
                        "type": q["type"], "gold_pages": q["page_numbers"], "cand": merged15,
                        "texts": {str(p): ptxt.get(p, "") for p in merged15}})

    print(f"{'方案':22s}{'金标全中':>10s}")
    for name in ("对照 表格路top5", "对照 正文路top5", "对照 并集30+30 top5",
                 "A1 并集15+15 top5", "B1 表格3+正文2"):
        n = stat[name + "__n"]
        print(f"{name:22s}{100*stat[name]/max(n,1):9.2f}%")

    with open(OUT / "cands_all97.jsonl", "w", encoding="utf-8") as f:
        for r in a_cands:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"导出 {len(a_cands)} 条｜平均 {sum(len(r['cand']) for r in a_cands)/len(a_cands):.1f} 页")
    # 同时导出一份"全并集"（含 30+30 用），供参考
    print("done")


if __name__ == "__main__":
    main()
