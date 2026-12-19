#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Central path defaults for the FinLongDocQA pipeline.

Every path is relative to the current working directory and can be overridden via
environment variables, so a fresh clone can run the README commands without editing code.
"""
import os
from pathlib import Path


def _p(env: str, default: str) -> Path:
    return Path(os.environ.get(env, default))


CORPUS = _p("FDL_CORPUS", "finlongdoc_corpus")       # <TICKER>/<YEAR>.json page store
INDEX = _p("FDL_INDEX", "finlongdoc_index")          # BGE-M3 page vectors + meta.jsonl
QA = _p("FDL_QA", "finlongdoc_qa.jsonl")             # FinLongDocQA QA jsonl
REPORTS_ZIP = _p("FDL_REPORTS_ZIP", "reports.zip")   # original benchmark page-markdown archive
LORA_DIR = _p("FDL_LORA_DIR", "lora")                # candidate pools / prompts (not shipped)
RESULTS_DIR = _p("FDL_RESULTS_DIR", "results")       # run output jsonls
RERANK_MODEL = os.environ.get(
    "RERANK_MODEL", str(Path(__file__).resolve().parent / "models" / "qwen3_reranker_unified")
)
