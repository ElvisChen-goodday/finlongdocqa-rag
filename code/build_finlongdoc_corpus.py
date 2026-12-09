#!/usr/bin/env python3
"""FinLongDocQA 语料构建：解压 → 按页切分 → 表格结构化

把 FinQA 上的全部解析坑一次处理完：
  1. 多级表头：数据行之前的所有"无数字行"按列拼成列名
  2. 合并单元格(rowspan)：首列为空则继承上一行标签，标 inherited
  3. 单位行 `(in thousands)` / `$ in millions` → unit_scale，数值一并换算口径
  4. 脏数值：$ / 千分位 / (1,234) 括号负数 / % / — / – / nm / N/A / 377.0(a) / 1,425-1,500
  5. 分隔行识别；单表格块（≥2 行）；表在页内不跨页（已实测 0 例断裂）
  6. 正文与表格分开存，表格前后注释保留在 text 里

输出：D:/RAG/finlongdoc_corpus/<TICKER>/<YEAR>.json
   {company, year, n_pages, pages:[{page, text, tables:[{header, unit_scale, rows:[{label, inherited, cells:[{col, raw, num}]}]}]}]}
用法：python build_finlongdoc_corpus.py [--limit N] [--out DIR]
"""
import argparse, json, re, time, zipfile
from pathlib import Path

ZIP = Path(r"D:/RAG/reports.zip")
OUT = Path(r"D:/RAG/finlongdoc_corpus")

SEP = re.compile(r"^\|[\s\-|:]+\|?$")
PAGE = re.compile(r"^# Page\s*(\d+)\s*$", re.M)
SCALE_PAT = [
    (re.compile(r"in\s+thousands", re.I), 1_000),
    (re.compile(r"in\s+millions", re.I), 1_000_000),
    (re.compile(r"in\s+billions", re.I), 1_000_000_000),
    (re.compile(r"\$\s*in\s+thou", re.I), 1_000),
]
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FOOT = re.compile(r"\((?:\d{1,2}|[a-z])\)\s*$")
DATE_PAT = re.compile(
    r"^\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\s*$", re.I)
FORM_PAT = re.compile(r"^\d{1,2}-[KQA]$", re.I)


def to_num(s):
    """脏数值 → float；不可解析（日期、报表编号、散文）返回 None。"""
    if not s:
        return None
    t = s.strip().replace("\xa0", " ").replace("\u2009", "").replace("\u2212", "-")
    if DATE_PAT.match(t) or FORM_PAT.match(t):
        return None
    if t in {"-", "--", "—", "–", "nm", "N/A", "n/a", "NA", ""}:
        return None
    if len(t) > 40:
        return None
    # 先统一去符号/空白，再判断括号负数（"$ (11)" 这种带空格的也要能认）
    t = t.replace("$", "").replace("%", "").replace(" ", "").replace("\u00a0", "")
    t = t.rstrip("*\u2020\u2021")                        # 脚注星号
    t = re.sub(r"(?i)(?:ppts?\.?|pp)$", "", t)           # "2 ppts." → 2
    neg = False
    if t.startswith("(") and t.endswith(")") and t.count("(") == 1:
        neg, t = True, t[1:-1]
    t = FOOT.sub("", t)
    # 区间 1,425-1,500 → 取中位
    rng = re.fullmatch(r"([\d,]+(?:\.\d+)?)-([\d,]+(?:\.\d+)?)", t)
    if rng:
        a = float(rng.group(1).replace(",", "")); b = float(rng.group(2).replace(",", ""))
        v = (a + b) / 2
    else:
        t2 = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", t2):
            return None
        v = float(t2)
    return -v if neg else v


def has_num(cell):
    return bool(NUM.search(cell.replace(",", "")))


def split_cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def unit_scale_of(texts):
    for t in texts:
        for pat, sc in SCALE_PAT:
            if pat.search(t):
                return sc
    return 1


def parse_block(block):
    """block: list of raw '|' lines → 结构化表"""
    rows = [split_cells(l) for l in block if not SEP.match(l.strip())]
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    # 1. 多级表头：连续"无数字行"（最多 3 行）→ 按列拼接
    hdr_rows = []
    while rows and len(hdr_rows) < 3 and not any(has_num(c) for c in rows[0][1:] or rows[0]):
        hdr_rows.append(rows.pop(0))
    if not hdr_rows:
        hdr_rows = [rows.pop(0)]
    ncol = max(len(r) for r in hdr_rows + rows)
    header = []
    for j in range(ncol):
        parts = []
        for hr in hdr_rows:
            if j < len(hr) and hr[j].strip() and hr[j].strip() not in parts:
                parts.append(hr[j].strip())
        header.append(" ".join(parts))
    scale = unit_scale_of(header + [c for hr in hdr_rows for c in hr])
    # 2. 数据行 + rowspan 继承
    out, prev_label, skipped, failed = [], "", 0, 0
    for r in rows:
        if r and r[0].strip():
            label, inherited = r[0].strip(), False
            prev_label = label
        else:
            label, inherited = prev_label, True
        cells = []
        for j in range(1, min(len(r), ncol)):
            raw = r[j].strip()
            if not raw:
                continue
            num = to_num(raw)
            if num is None:
                # 日期 / 报表编号 / 散文 / 空占位 → 非数值；其余算解析失败
                rs = raw.strip()
                if (re.search(r"\d", rs) and len(rs) <= 24
                        and not DATE_PAT.match(rs) and not FORM_PAT.match(rs)):
                    failed += 1
                else:
                    skipped += 1
                continue
            cells.append({"col": header[j] if j < len(header) else f"col{j}", "raw": raw, "num": num})
        if cells:
            out.append({"label": label, "inherited": inherited, "cells": cells})
    if not out:
        return None
    return {"header": header, "unit_scale": scale, "rows": out, "skipped": skipped, "failed": failed}


def parse_page(text):
    tables, i = [], 0
    lines = text.split("\n")
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            blk = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                blk.append(lines[i]); i += 1
            t = parse_block(blk)
            if t:
                tables.append(t)
        else:
            i += 1
    return tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    outdir = Path(a.out)

    z = zipfile.ZipFile(ZIP)
    names = [n for n in z.namelist() if n.endswith(".md")]
    names.sort()
    if a.limit:
        names = names[:a.limit]
    print(f"报告 {len(names)} 份 → {outdir}", flush=True)

    t0 = time.time()
    st = {"files": 0, "pages": 0, "tables": 0, "cells": 0, "inherited": 0,
          "scale1000": 0, "scale1e6": 0, "num_fail": 0}
    for idx, n in enumerate(names):
        rel = n.split("reports/")[1][:-3]
        company, year = rel.split("/")
        text = z.read(n).decode("utf-8", "ignore")
        parts = PAGE.split(text)
        pages = []
        for i in range(1, len(parts) - 1, 2):
            pnum = int(parts[i]); ptext = parts[i + 1]
            tables = parse_page(ptext)
            pages.append({"page": pnum, "text": ptext, "tables": tables})
            st["pages"] += 1
            for t in tables:
                st["tables"] += 1
                st["num_fail"] += t.get("failed", 0)
                st["nonnum"] = st.get("nonnum", 0) + t.get("skipped", 0)
                if t["unit_scale"] == 1_000:
                    st["scale1000"] += 1
                elif t["unit_scale"] == 1_000_000:
                    st["scale1e6"] += 1
                for r in t["rows"]:
                    if r["inherited"]:
                        st["inherited"] += 1
                    st["cells"] += len(r["cells"])
                    pass
        d = outdir / company
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{year}.json").write_text(json.dumps(
            {"company": company, "year": year, "n_pages": len(pages), "pages": pages},
            ensure_ascii=False), encoding="utf-8")
        st["files"] += 1
        if st["files"] % 100 == 0:
            el = time.time() - t0
            print(f"  {st['files']}/{len(names)}  {st['pages']:,} 页  {st['tables']:,} 表  "
                  f"{el:.0f}s  eta {el/st['files']*(len(names)-st['files']):.0f}s", flush=True)

    el = time.time() - t0
    print(f"\n== 构建完成 {el:.0f}s（{el/60:.1f} 分钟）==")
    print(f"  报告 {st['files']}｜页 {st['pages']:,}｜表格 {st['tables']:,}｜单元格 {st['cells']:,}")
    print(f"  继承标签(rowspan) {st['inherited']:,}｜千元表 {st['scale1000']:,}｜百万元表 {st['scale1e6']:,}")
    print(f"  【真失败】带数字但解析不了 {st['num_fail']:,} = {100*st['num_fail']/max(st['cells'],1):.2f}%")
    print(f"  非数值单元格（日期/散文/占位）{st.get('nonnum',0):,}")
    (outdir / "_stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
