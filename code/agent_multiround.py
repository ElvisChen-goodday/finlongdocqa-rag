#!/usr/bin/env python3
"""agent_multiround.py — A15 召回 + CRAG 式多轮纠正 + 三层文档判官（空壳 + 可运行骨架）

设计对照
  论文 FinLongDocAgent : Expansion → 检索 → Solving → Evaluation(LLM 判答案) → 回到 Expansion
  本文件              : Expansion → 检索 → 【三层文档判官 L1/L2/L3】→ Solving → 【答案判官 LLM】
                        两个判官都通过才终止；否则把「缺失科目」并回下一轮 query

三层文档判官（全部 ¥0，除 L3 选配）
  L1 科目命中    : 目标科目 vs 该页表格 rows[].label（token 重叠 + 可选同义词典）
  L2 数字核验    : Solving 引用的数值是否真的出现在它引用的那页（含千元/百万元换算）
  L3 相关性      : 跨编码器打分（rr_fl，选配；路径不存在则跳过）
  LLM 兜底       : 仅当 L1/L2 给出矛盾信号时才调用（默认关闭，见 --tiebreak）

用法
  语法/流程自检（零成本，不调用 API）:
      python agent_multiround.py --offline --limit 5 --rounds 2
  真实小样本:
      set DEEPSEEK_API_KEY=... && python agent_multiround.py --limit 20 --rounds 2 --topk 15
  全量:
      python agent_multiround.py --limit 300 --rounds 2 --cum-cap 30 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import requests

# ─────────────────────────── 路径与全局常量 ───────────────────────────
HOME = Path(os.environ.get("A15_HOME", r"D:/RAG"))
CORPUS = Path(os.environ.get("A15_CORPUS", str(HOME / "finlongdoc_corpus")))
INDEX = Path(os.environ.get("A15_INDEX", str(HOME / "finlongdoc_index")))
QA_PATH = Path(os.environ.get("A15_QA", str(HOME / "finlongdoc_qa.jsonl")))
IDS_PATH = Path(os.environ.get("A15_IDS", str(HOME / "table_qa/lora/test_ids.json")))
CE_PATH = Path(os.environ.get("A15_CE", str(HOME / "table_qa/models/rr_fl")))

DS_URL = "https://api.deepseek.com/chat/completions"
DS_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DS_MODEL = os.environ.get("DS_MODEL", "deepseek-flash")
DS_THINK = os.environ.get("DS_THINK", "disabled")

NUM_RE = re.compile(r"-?[\d,]+(?:\.\d+)?")
TOK_RE = re.compile(r"[a-z0-9]+")

# ─────────────────────────── 数据结构 ───────────────────────────
@dataclass
class Page:
    page: int
    text: str
    rows: List[str] = field(default_factory=list)   # 该页所有表格行标签（小写）
    row_vals: Dict[str, List[float]] = field(default_factory=dict)  # 标签 -> 该行数值单元格
    row_units: Dict[str, float] = field(default_factory=dict)       # 标签 -> 所在表 unit_scale


@dataclass
class DocVerdict:
    """三层文档判官的统一输出。"""
    ok: bool                       # 是否认为证据已足够
    hits: Dict[str, str] = field(default_factory=dict)    # 科目 -> 命中的行标签
    missing: List[str] = field(default_factory=list)      # 未命中的科目
    bad_citations: List[str] = field(default_factory=list)  # 数字核验失败的引用
    note: str = ""                 # 给人看的诊断信息
    conflict: bool = False         # L1 与 L2 结论冲突（触发 LLM 兜底）
    hints: List[str] = field(default_factory=list)        # L1.5 产出的单位/空行提示
    text_hits: Dict[str, int] = field(default_factory=dict)  # 科目 → 出现在哪页正文（不在表格行）


@dataclass
class RoundTrace:
    round: int
    formula: str
    accounts: List[str]
    n_pages: int
    doc_note: str
    answer_verdict: str            # "NONE" 或缺失组件列表
    pred: Optional[float]


# ─────────────────────────── 工具函数 ───────────────────────────
def to_num(s: str) -> Optional[float]:
    t = s.strip().replace("$", "").replace("%", "").replace(",", "").replace(" ", "")
    t = t.rstrip("*.,")
    neg = t.startswith("(") and t.endswith(")")
    if neg:
        t = t[1:-1]
    try:
        return -float(t) if neg else float(t)
    except Exception:
        return None


def is_none_verdict(v: str) -> bool:
    """判官输出是否为 NONE —— 必须容忍 markdown 包裹（**NONE** / `NONE` / - NONE）。

    Qwen4 实测会输出 "**NONE**\\n\\nThe answer includes..."，严格 == 比较会当成"缺件"，
    触发不必要的重跑并把正确答案改错。
    """
    s = re.sub(r"^[\s\*#_`\-\u2022\.\(\[]+", "", (v or "")).upper()
    return s.startswith("NONE")


def parse_answer(text: str) -> Optional[float]:
    """兼容三种契约：ANSWER: x  /  {{x}}  /  正文最后一个数。"""
    m = re.findall(r"\{\{\s*([^}]+?)\s*\}\}", text or "")
    if m:
        ns = NUM_RE.findall(m[-1])
        if ns:
            v = to_num(ns[-1])
            if v is not None:
                return v
    m = re.findall(r"ANSWER:\s*(.+)", text or "")
    if m:
        ns = NUM_RE.findall(m[-1])
        if ns:
            v = to_num(ns[-1])
            if v is not None:
                return v
    for s in reversed(NUM_RE.findall(text or "")):
        v = to_num(s)
        if v is not None:
            return v
    return None


def decimals(x: float) -> int:
    s = repr(float(x))
    if "e" in s.lower():
        return 6
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


CITE_RE = re.compile(
    r"page\s*=\s*(\d+)\s*\|\s*row\s*=\s*\"?([^\"|\n]+?)\"?\s*\|\s*value\s*=\s*(-?[\d,]+(?:\.\d+)?)",
    re.I)


def parse_cites(text: str) -> List[Tuple[int, str, float]]:
    """解析 Solving 输出的结构化引用：CITE: page=33 | row="Total debt" | value=21,729"""
    out: List[Tuple[int, str, float]] = []
    for m in CITE_RE.finditer(text or ""):
        v = to_num(m.group(3))
        if v is not None:
            out.append((int(m.group(1)), m.group(2).strip(), v))
    return out


def score(pred: Optional[float], gold: float) -> Dict[str, bool]:
    if pred is None:
        return {"em2": False, "em_paper": False, "tol": False}
    d = min(decimals(gold), 6)
    return {
        "em2": round(pred, 2) == round(gold, 2),
        "em_paper": round(pred, d) == round(gold, d),
        "tol": abs(pred - gold) <= 1e-4 + 1e-3 * max(abs(gold), 1e-12),
    }


def tokens(s: str) -> set:
    return set(TOK_RE.findall((s or "").lower()))


# ─────────────────────────── 语料 ───────────────────────────
class Corpus:
    def __init__(self, root: Path):
        self.root = root
        self._cache: Dict[Tuple[str, str], Dict[int, Page]] = {}

    def pages(self, company: str, year: str) -> Dict[int, Page]:
        key = (company, year)
        if key not in self._cache:
            d = json.loads((self.root / company / f"{year}.json").read_text(encoding="utf-8"))
            out: Dict[int, Page] = {}
            for p in d["pages"]:
                rows = []
                row_vals: Dict[str, List[float]] = {}
                row_units: Dict[str, float] = {}
                for t in p.get("tables", []):
                    scale = float(t.get("unit_scale") or 1.0)
                    for r in t.get("rows", []):
                        lab = (r.get("label") or "").strip().lower()
                        if not lab:
                            continue
                        rows.append(lab)
                        row_units.setdefault(lab, scale)
                        vals = [float(c["num"]) for c in r.get("cells", [])
                                if c.get("num") is not None]
                        if vals:
                            row_vals.setdefault(lab, []).extend(vals)
                out[p["page"]] = Page(page=p["page"], text=p.get("text", ""),
                                      rows=rows, row_vals=row_vals, row_units=row_units)
            self._cache[key] = out
        return self._cache[key]


# ─────────────────────────── 检索（BGE 页级） ───────────────────────────
class Retriever:
    """全库页级索引 → 按 (company, year) 过滤后打分。BGE 只在首次调用时加载。"""

    def __init__(self, index_dir: Path, bge_path: str = "BAAI/bge-m3"):
        import numpy as np  # 局部导入，--offline 时可不装
        self.np = np
        self.vectors = np.load(index_dir / "vectors.npy")
        self.meta = [json.loads(l) for l in open(index_dir / "meta.jsonl", encoding="utf-8")]
        self.byrep: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
        for m in self.meta:
            self.byrep.setdefault((m["company"], m["year"]), []).append((m["page"], m["i"]))
        self.bge_path = bge_path
        self._tok = None
        self._mdl = None

    def _load(self):
        if self._mdl is None:
            import torch
            from transformers import AutoTokenizer, AutoModel
            self._tok = AutoTokenizer.from_pretrained(self.bge_path)
            self._mdl = AutoModel.from_pretrained(
                self.bge_path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        return self._tok, self._mdl

    def embed(self, text: str):
        import torch
        tok, mdl = self._load()
        with torch.no_grad():
            e = tok([text], padding=True, truncation=True, max_length=512,
                    return_tensors="pt").to("cuda")
            v = mdl(**e).last_hidden_state[:, 0].float()
            v = torch.nn.functional.normalize(v, dim=-1)
        return v[0].cpu().numpy()

    def search(self, company: str, year: str, query: str, k: int) -> List[Tuple[int, float]]:
        key = (company, year)
        if key not in self.byrep:
            return []
        pl, ids = zip(*self.byrep[key])
        qv = self.embed(query)
        s = self.vectors[list(ids)].astype("float32") @ qv
        order = self.np.argsort(-s)[:k]
        return [(int(pl[j]), float(s[j])) for j in order]


# ─────────────────────────── LLM（DeepSeek） ───────────────────────────
class LLM:
    """三个角色共用一次调用封装。离线模式下全部走桩。"""

    def __init__(self, offline: bool = False, workers: int = 8):
        self.offline = offline
        self.sem = threading.Semaphore(workers)
        if not offline and not DS_KEY:
            raise SystemExit("需要环境变量 DEEPSEEK_API_KEY（或加 --offline 自检）")

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        if self.offline:
            return "OFFLINE_STUB"
        body = {
            "model": DS_MODEL,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0, "max_tokens": max_tokens, "stream": False,
            "thinking": {"type": DS_THINK},
        }
        last = ""
        for k in range(4):
            try:
                with self.sem:
                    r = requests.post(DS_URL, json=body, timeout=180,
                                      headers={"Authorization": "Bearer " + DS_KEY,
                                               "Content-Type": "application/json"})
                if r.status_code == 200:
                    return r.json()["choices"][0]["message"].get("content") or ""
                last = f"HTTP {r.status_code}: {r.text[:160]}"
            except Exception as e:                     # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (k + 1))
        raise RuntimeError(last)


# ─────────────────────────── 判官 ①：文档侧（L1 + L2 + L3） ───────────────────────────
class DocJudge:
    """三层文档判官。默认只用 L1+L2（¥0），L3 需传入 CrossEncoder，LLM 兜底单独开。

    L1 科目命中  : 目标科目 vs 页内表格行标签（token 重叠 + 可选同义词典）
    L2 数字核验  : 引用值是否真的在引用页里（含 ×1000 / ÷1000 单位换算）
    L3 相关性    : 跨编码器分（可空）
    """

    #: 科目同义词典。留空时退化为纯 token 重叠。
    #: TODO(离线聚类): 用 133,662 张表的 rows[].label 聚出同义簇后回填，例如
    #:   "net income": ["net income", "net earnings", "net income (loss)"]
    ACCOUNT_LEXICON: Dict[str, List[str]] = {}

    MIN_OVERLAP = 0.5          # token 重叠阈值

    def __init__(self, corpus: Corpus, ce=None):
        self.corpus = corpus
        self.ce = ce           # CrossEncoder 或 None

    # ---- L1 + L1.5 ----
    def _match_accounts(self, pages: List[Page], accounts: List[str]
                        ) -> Tuple[Dict[str, str], List[str], List[str], Dict[str, int]]:
        """L1 三态：表格行命中 / 只在这几页正文里 / 都没有。

        只有第三态（missing）才触发重检索。正文命中不给触发器，只提示 solver
        "这个数在正文段落里，不在表格"，避免把正文型证据误判成漏召回。

        返回 (hits, miss, hints, text_hits)。
        """
        hits: Dict[str, str] = {}
        miss: List[str] = []
        hints: List[str] = []
        text_hits: Dict[str, int] = {}
        # 每页按"行"缓存 (分词, 是否含数字)：正文命中的判据是
        # 同一行里既出现≥50%的科目词、又出现一个数字（否则页里任何地方出现都算命中，过松）
        page_lines = []
        for pg in pages:
            ls = []
            for ln in (pg.text or "").splitlines():
                if len(ln) < 8:
                    continue
                ls.append((tokens(ln), bool(NUM_RE.search(ln))))
            page_lines.append((pg.page, ls))
        for acc in accounts:
            variants = [acc] + list(self.ACCOUNT_LEXICON.get(acc.lower(), []))
            want = set()
            for v in variants:
                want |= tokens(v)
            best, best_lab, best_pg = 0.0, "", None      # 只算"有数值"的行
            any_j, any_lab = 0.0, ""                     # 含无值行的最好匹配（用于诊断）
            for pg in pages:
                for lab in pg.rows:
                    lt = tokens(lab)
                    if not lt or not want:
                        continue
                    j = len(lt & want) / len(want)
                    if j > any_j:
                        any_j, any_lab = j, lab
                    if not pg.row_vals.get(lab):             # ← L1.5：空行不算命中
                        continue
                    if j > best:
                        best, best_lab, best_pg = j, lab, pg
            if best >= self.MIN_OVERLAP:
                hits[acc] = best_lab
                u = best_pg.row_units.get(best_lab, 1.0) if best_pg else 1.0
                if u and abs(u - 1.0) > 1e-9:
                    name = {1e3: "千", 1e6: "百万", 1e9: "十亿"}.get(round(u), f"×{u:g}")
                    hints.append(f"page {best_pg.page} 行『{best_lab}』所在表单位为{name}"
                                 f"（表中数字未换算，需要绝对量时×{round(u):,}）")
            else:
                tpg = None
                for pno, ls in page_lines:
                    if any(has_num and want and len(tk & want) / len(want) >= self.MIN_OVERLAP
                           for tk, has_num in ls):
                        tpg = pno
                        break
                if tpg is not None:
                    text_hits[acc] = tpg
                    hints.append(f"科目『{acc}』出现在 page {tpg} 的正文段落里（不在表格行，取数时读正文）")
                else:
                    miss.append(acc)
                    if any_j >= self.MIN_OVERLAP:
                        hints.append(f"行『{any_lab}』存在无数值（L1.5 拦截）")
        return hits, miss, hints, text_hits

    # ---- L2 ----
    @staticmethod
    def _number_in_page(pg: Page, value: float) -> bool:
        for scale in (1.0, 1e3, 1e-3, 1e6):
            v = value * scale
            for fmt in (f"{v:,.0f}", f"{v:.0f}", f"{v:,.2f}", f"{v:.2f}"):
                if fmt.lstrip("-") in pg.text:
                    return True
        return False

    def check_accounts(self, company: str, year: str,
                       pages_sel: List[int], accounts: List[str]) -> DocVerdict:
        """L1 + L1.5：在 **Solving 之前** 跑。不需要答案/引用。

        缺科目、或行存在但无数值时，调用方可以直接重检索，省掉一次 solve（CRAG 的做法）。
        """
        if not accounts:
            return DocVerdict(ok=True, note="no accounts parsed; skip L1")
        pm = self.corpus.pages(company, year)
        pgs = [pm[p] for p in pages_sel if p in pm]
        hits, miss, hints, text_hits = self._match_accounts(pgs, accounts)
        return DocVerdict(ok=not miss, hits=hits, missing=miss, hints=hints,
                          text_hits=text_hits,
                          note=(f"L1 table {len(hits)} / text {len(text_hits)} / miss {len(miss)}"
                                f" of {len(accounts)}"))

    # ---- L2 严格版：行级核验（真正有判别力） ----
    @staticmethod
    def _num_match(a: float, b: float) -> bool:
        for s in (1.0, 1e3, 1e-3, 1e6):
            if abs(a * s - b) <= max(1e-6, 1e-4 * max(abs(b), 1e-9)):
                return True
        return False

    def check_citations(self, company: str, year: str,
                        cites: List[Tuple[int, str, float]],
                        base: Optional[DocVerdict] = None) -> DocVerdict:
        """行级核验：cites = [(page, row_label, value)]，来自 Solving 的 CITE 行。

        为什么必须到行级：页级"这个数在不在该页"实测**毫无判别力**——
        300 题里真答案与同量级随机数的命中率都是 99.3%（页面全是数字）。
        行级把搜索空间压到同一行约 2.8 个数，才能抓错行/错页/编造。
        """
        dv = DocVerdict(**(base.__dict__ if base else {})) if base else DocVerdict(ok=True)
        if not cites:
            return dv
        pm = self.corpus.pages(company, year)
        for page, label, val in cites:
            pg = pm.get(page)
            if pg is None:
                dv.bad_citations.append(f"page {page} 不在该报告中")
                continue
            want = tokens(label)
            if not want:
                continue
            # 同一标签可能在一页里出现多次（多张表），只要**任一**匹配行含该值即通过
            matched = []
            for lab, vals in pg.row_vals.items():
                lt = tokens(lab)
                if lt and len(lt & want) / len(want) >= self.MIN_OVERLAP:
                    matched.append((lab, vals))
            if not matched:
                dv.bad_citations.append(f"page {page} 无行『{label}』")
                continue
            if not any(self._num_match(val, v) for _, vals in matched for v in vals):
                dv.bad_citations.append(
                    f"page {page} 行『{matched[0][0]}』无值 {val}")
                dv.conflict = bool(dv.hits) and not dv.missing
        dv.ok = (not dv.missing) and (not dv.bad_citations)
        dv.note = (dv.note + f" | L2row cites {len(cites)} bad {len(dv.bad_citations)}").strip(" |")
        return dv

    # ---- L2 宽松版（保留但标注为弱证据） ----
    def check_citation(self, company: str, year: str,
                       citation: Optional[Tuple[int, float]],
                       base: Optional[DocVerdict] = None) -> DocVerdict:
        """L2：在 **Solving 之后** 跑。核验"引用的数值是否真在引用页里"。

        需要 Solving 的输出，所以不能提前。冲突标记用于触发 LLM 兜底。
        """
        dv = DocVerdict(**(base.__dict__ if base else {})) if base else DocVerdict(ok=True)
        if citation is None:
            return dv
        pm = self.corpus.pages(company, year)
        cpage, cval = citation
        if cpage not in pm:
            dv.bad_citations.append(f"page {cpage} 不在该报告中")
        elif not self._number_in_page(pm[cpage], cval):
            dv.bad_citations.append(f"page {cpage} 未找到数值 {cval}")
            dv.conflict = bool(dv.hits) and not dv.missing
        dv.ok = (not dv.missing) and (not dv.bad_citations)
        dv.note = (dv.note + f" | L2 bad_cite {len(dv.bad_citations)}").strip(" |")
        return dv

    def check(self, company: str, year: str,
              pages_sel: List[int], accounts: List[str],
              citation: Optional[Tuple[int, float]] = None) -> DocVerdict:
        """兼容旧调用：L1 + L2 一次跑完（两端顺序在 run_one 里显式分开）。"""
        dv = self.check_accounts(company, year, pages_sel, accounts)
        return self.check_citation(company, year, citation, dv)

    # ---- L3（选配）----
    def relevance(self, question: str, company: str, year: str,
                  pages_sel: List[int]) -> Dict[int, float]:
        """跨编码器打分。ce 为 None 时返回空字典（不影响主流程）。"""
        if self.ce is None:
            return {}
        pm = self.corpus.pages(company, year)
        out: Dict[int, float] = {}
        for p in pages_sel:
            if p in pm:
                try:
                    out[p] = float(self.ce.score(question, pm[p].text[:3200]))
                except Exception:                  # noqa: BLE001
                    pass
        return out


# ─────────────────────────── 判官 ②：答案侧（LLM，论文原版） ───────────────────────────
class AnswerJudge:
    """论文的 EvaluationAgent：只看「问题 + 解题文本」，返回 NONE 或缺失组件列表。

    局限（论文同样存在）：看不到页面，无法判断"数取对了没有"。
    因此它只做终止信号，不单独决定是否可信——DocJudge 才是硬约束。
    """

    SYS = ("You are an expert assistant that inspects a generated answer against the question.\n"
           "Task 1: if the answer is missing any critical component needed to compute the numeric "
           "result, return a comma-separated list of exactly those missing components, and for each "
           "also give 1-2 common synonyms that might appear in an annual report.\n"
           "Task 2: if the answer uses accounts that differ from those named in the question, return "
           "a comma-separated list of the exact account names from the question plus synonyms.\n"
           "If nothing is missing and the accounts match exactly, reply with 'NONE' only.")

    def __init__(self, llm: LLM):
        self.llm = llm

    def check(self, question: str, solve_text: str) -> str:
        user = f"Question:\n{question}\n\nProposed Answer (from SolvingAgent):\n{solve_text}"
        out = (self.llm.chat(self.SYS, user, max_tokens=120) or "").strip()
        return out if out else "NONE"


# ─────────────────────────── 两个 Agent ───────────────────────────
class SolvingAgent:
    """注意：论文仓库的 SOLVING_SYS_PROMPT 误把 Expansion 的指令粘在结尾并重复追加，
    导致「只返回公式」与「展示逐步计算」互相矛盾。这里已修掉——不要抄回去。
    """

    SYS = ("You are a financial analyst. You are given pages from a company's annual report in "
           "markdown, an expanded formula, and a question.\n"
           "Use ONLY the given pages. Show each step with its page number and the formula used.\n"
           "For every number you take from a table, emit one line in exactly this format:\n"
           "CITE: page=<page number> | row=\"<the row label as printed>\" | value=<the number>\n"
           "Final line must be exactly: ANSWER: <number>  (two decimals; percent as percent).\n"
           "If the pages truly lack the needed data, output: ANSWER: NONE")

    def __init__(self, llm: LLM):
        self.llm = llm

    def solve(self, question: str, formula: str, pages: List[Page],
              max_chars: int = 26000, notes: str = "") -> str:
        body = "\n\n".join(f"[page {p.page}]\n{p.text}" for p in pages)[:max_chars]
        unit = f"\n# Unit hints (from table metadata)\n{notes}\n" if notes else ""
        user = (f"# Question\n{question}\n\n# Expanded Formula\n{formula}\n{unit}\n"
                f"--- Document ---\n{body}\n--- End ---\n")
        return self.llm.chat(self.SYS, user, max_tokens=400)


class ExpansionAgent:
    """问题（+ 上轮缺失组件）→ 一行公式 + 科目列表（JSON）。"""

    SYS = ("You are an expert at financial text understanding. Given a question about a financial "
           "metric in an annual report, identify the accounts that feed into it.\n"
           "Rule: express the formula exactly as asked. Do NOT multiply by 100 unless the question "
           "explicitly asks for a percentage/percent (ratio / times / turnover stay unscaled).\n"
           "Return ONLY compact JSON: {\"formula\": \"<a / b>\", "
           "\"accounts\": [\"<account name as it may appear in a 10-K>\", ...]}\n"
           "No prose, no markdown fences.")

    def __init__(self, llm: LLM):
        self.llm = llm

    def expand(self, question: str, missing: str = "") -> Tuple[str, List[str]]:
        user = question if not missing else f"{question}\n\nMissing components from last round: {missing}"
        raw = self.llm.chat(self.SYS, user, max_tokens=160)
        try:
            m = re.search(r"\{.*\}", raw or "", re.S)
            obj = json.loads(m.group(0)) if m else {}
            formula = str(obj.get("formula") or question).strip()
            accounts = [str(a).strip() for a in obj.get("accounts", []) if str(a).strip()]
            return formula, accounts
        except Exception:                          # noqa: BLE001
            line = next((l.strip() for l in (raw or "").splitlines() if l.strip()), question)
            return line, []


class TieBreakJudge:
    """仅当 L1/L2 冲突时才调用的 LLM 兜底（默认关闭）。"""

    SYS = ("Two candidate pages are given. Decide which one contains the account the question "
           "needs. Answer with exactly one page number, nothing else.")

    def __init__(self, llm: LLM):
        self.llm = llm

    def choose(self, question: str, account: str, cands: Dict[int, str]) -> Optional[int]:
        if not cands:
            return None
        body = "\n\n".join(f"[page {p}]\n{t[:1200]}" for p, t in cands.items())
        out = self.llm.chat(self.SYS, f"Question: {question}\nAccount needed: {account}\n\n{body}",
                            max_tokens=16)
        m = re.search(r"\d+", out or "")
        return int(m.group(0)) if m else None


# ─────────────────────────── 主循环 ───────────────────────────
class A15Agent:
    def __init__(self, retriever: Retriever, corpus: Corpus, llm: LLM,
                 doc_judge: DocJudge, answer_judge: AnswerJudge,
                 expansion: ExpansionAgent, solver: SolvingAgent,
                 rounds: int = 2, topk: int = 15, cum_cap: int = 30,
                 tiebreak: Optional[TieBreakJudge] = None):
        self.retriever = retriever
        self.corpus = corpus
        self.llm = llm
        self.doc_judge = doc_judge
        self.answer_judge = answer_judge
        self.expansion = expansion
        self.solver = solver
        self.rounds = rounds
        self.topk = topk
        self.cum_cap = cum_cap
        self.tiebreak = tiebreak

    def run_one(self, q: Dict[str, Any]) -> Dict[str, Any]:
        company, year, question = q["company"], q["year"], q["question"]
        pm = self.corpus.pages(company, year)
        acc_pages: List[int] = []
        missing_note = ""
        trace: List[RoundTrace] = []
        pred: Optional[float] = None
        solve_text = ""

        prev_formula: str = ""
        for r in range(1, self.rounds + 1):
            formula, accounts = self.expansion.expand(question, missing_note)

            # 检索：用公式文本当 query（论文做法）；若给了候选集则只在其内精排
            hits = self.retriever.search(company, year, formula or question, self.topk,
                                         q.get("_cand"))
            # 累积 + 去重 + 封顶（论文不累积，这是我们的改动）
            merged: List[int] = []
            for p, _ in hits:
                if p not in merged:
                    merged.append(p)
            n_new = sum(1 for p in merged if p not in acc_pages)   # 本轮新增页数
            for p in acc_pages:
                if p not in merged:
                    merged.append(p)
            acc_pages = merged[: self.cum_cap]
            pages_sel = sorted(acc_pages)

            # ══ L1 判官：科目命中（solve 之前，¥0）══
            dv = self.doc_judge.check_accounts(company, year, pages_sel, accounts)

            # L1 缺科目且后面还有轮次 → 不浪费一次 solve，直接带缺失重检
            if dv.missing and r < self.rounds:
                trace.append(RoundTrace(round=r, formula=formula, accounts=accounts,
                                        n_pages=len(pages_sel), doc_note=dv.note,
                                        answer_verdict="SKIPPED(L1 missing)", pred=None))
                note = "accounts not found in retrieved pages: " + ", ".join(dv.missing)
                if dv.hints:
                    note += " | " + "; ".join(dv.hints)
                missing_note = note
                if formula == prev_formula and n_new == 0:
                    break                            # 停滞：再检也一样
                prev_formula = formula
                continue

            # ══ Solving（带 L1.5 的单位提示）══
            unit_notes = "; ".join(dv.hints) if dv.hints else ""
            solve_text = self.solver.solve(question, formula,
                                           [pm[p] for p in pages_sel if p in pm],
                                           notes=unit_notes)
            pred = parse_answer(solve_text)

            # ══ 答案侧判官（LLM）══
            verdict = self.answer_judge.check(question, solve_text)
            is_none = is_none_verdict(verdict)

            # ══ L2 判官：数字核验（solve 之后）══
            # 优先用结构化引用做**行级**核验（有判别力）；没有 CITE 行才退回页级（弱证据）
            cites = parse_cites(solve_text)
            if cites:
                dv = self.doc_judge.check_citations(company, year, cites, dv)
            else:
                citation = None
                m = re.search(r"\[?page\s+(\d+)\]?[^\n]*?(-?[\d,]+(?:\.\d+)?)", solve_text, re.I)
                if m and pred is not None:
                    try:
                        citation = (int(m.group(1)), pred)
                    except Exception:              # noqa: BLE001
                        citation = None
                dv = self.doc_judge.check_citation(company, year, citation, dv)
                if citation is not None:
                    dv.note += " | L2 weak(page-level)"

            # L1/L2 冲突 → 可选 LLM 兜底
            if dv.conflict and self.tiebreak is not None and dv.bad_citations:
                cands = {p: pm[p].text for p in pages_sel[:3] if p in pm}
                picked = self.tiebreak.choose(question, ",".join(dv.missing) or "account", cands)
                if picked in pm:
                    dv.note += f" | tiebreak→page {picked}"

            trace.append(RoundTrace(round=r, formula=formula, accounts=accounts,
                                    n_pages=len(pages_sel), doc_note=dv.note,
                                    answer_verdict="NONE" if is_none else verdict[:120],
                                    pred=pred))

            if is_none and dv.ok:
                break                               # 两个判官都放行

            # ── 反馈构造：四种情形分开处理，避免"无信息反馈"空转 ──
            if dv.missing:
                # ① 科目没找到 → 用科目名（含同义变体）重写 query，**同一份报告内**重检
                missing_note = "accounts not found in retrieved pages: " + ", ".join(dv.missing)
            elif dv.bad_citations:
                # ② 科目在、数字核不上 → 不换 query，让下一轮复核取数（页码提示）
                missing_note = ("citation check failed (%s); re-read that table and re-extract the "
                                "exact figure" % "; ".join(dv.bad_citations))
            elif not is_none:
                # ③ 文档侧放行但答案被判不完整 → 用答案侧缺失列表
                missing_note = verdict
            else:
                break                               # ④ 双方都没新信息 → 再跑也不会变

            # 停滞保护：公式没变且没有新页 → 下一轮必然复现同样结果
            if formula == prev_formula and n_new == 0:
                break
            prev_formula = formula

        ok = score(pred, float(q["answer"]))
        gold = set(q.get("page_numbers") or [])
        return {
            "id": q["id"], "company": company, "year": year, "type": q.get("type"),
            "gold": float(q["answer"]), "pred": pred,
            "em2": ok["em2"], "em_paper": ok["em_paper"], "tol": ok["tol"],
            "abstain": pred is None,
            "pages": sorted(acc_pages),
            "gold_cov": bool(gold) and gold.issubset(set(acc_pages)),
            "rounds": len(trace),
            "trace": [t.__dict__ for t in trace],
            "reply": solve_text[-400:],
        }


# ─────────────────────────── CLI ───────────────────────────
def load_questions(limit: int) -> List[Dict[str, Any]]:
    byid = {}
    with open(QA_PATH, encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            byid[q["id"]] = q
    if not IDS_PATH.exists():
        raise SystemExit(f"缺少 test_ids.json: {IDS_PATH}")
    ids = json.load(open(IDS_PATH, encoding="utf-8"))["ids"]
    return [byid[i] for i in ids if i in byid][:limit]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--topk", type=int, default=15, help="每轮检索页数")
    ap.add_argument("--cum-cap", type=int, default=30, help="累积页数上限")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(HOME / "table_qa/out_agent.jsonl"))
    ap.add_argument("--offline", action="store_true", help="不调用 API，只验证流程")
    ap.add_argument("--ce", default="", help="跨编码器路径（rr_fl），留空跳过 L3")
    ap.add_argument("--tiebreak", action="store_true", help="开启 LLM 兜底（仅冲突时）")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    qs = load_questions(args.limit)
    print(f"题 {len(qs)}｜rounds {args.rounds}｜topk {args.topk}｜cum_cap {args.cum_cap}"
          f"｜offline {args.offline}", flush=True)

    llm = LLM(offline=args.offline, workers=args.workers)
    corpus = Corpus(CORPUS)
    retriever = Retriever(INDEX)
    doc_judge = DocJudge(corpus, ce=None)
    agent = A15Agent(retriever=retriever, corpus=corpus, llm=llm, doc_judge=doc_judge,
                     answer_judge=AnswerJudge(llm), expansion=ExpansionAgent(llm),
                     solver=SolvingAgent(llm), rounds=args.rounds, topk=args.topk,
                     cum_cap=args.cum_cap,
                     tiebreak=TieBreakJudge(llm) if args.tiebreak else None)

    out: List[Dict[str, Any]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(agent.run_one, qs):
            out.append(rec)
            n = len(out)
            if n % 10 == 0 or n == len(qs):
                em2 = sum(r["em2"] for r in out)
                emp = sum(r["em_paper"] for r in out)
                cov = sum(r["gold_cov"] for r in out)
                rnd = sum(r["rounds"] for r in out) / n
                print(f"  {n}/{len(qs)}  EM2 {100*em2/n:.1f}%  EM论文 {100*emp/n:.1f}%  "
                      f"覆盖 {100*cov/n:.1f}%  平均轮数 {rnd:.2f}  {time.time()-t0:.0f}s", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(out)
    print(f"\n== {args.out}｜{n} 题｜EM2 {100*sum(r['em2'] for r in out)/n:.2f}%"
          f"｜EM(论文) {100*sum(r['em_paper'] for r in out)/n:.2f}%"
          f"｜Tol {100*sum(r['tol'] for r in out)/n:.2f}%"
          f"｜弃答 {sum(r['abstain'] for r in out)}"
          f"｜平均轮数 {sum(r['rounds'] for r in out)/n:.2f} ==")


if __name__ == "__main__":
    main()
