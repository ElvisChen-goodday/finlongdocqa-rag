#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild lora/test_ids.json from the benchmark QA file + shipped result files.

Output schema:
  {"ids": [300 design-study question ids, in out_q4_5p300 order],
   "test_companies": [97 held-out tickers, sorted]}

No report text or benchmark rows are copied: only ids / tickers are derived from
the user-supplied QA jsonl and the already-shipped result JSONLs.

Usage:
  python code/make_test_ids.py
  python code/make_test_ids.py --qa finlongdoc_qa.jsonl \
      --all-results results/out_all97.jsonl \
      --subset-results results/out_q4_5p300.jsonl \
      --out lora/test_ids.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fdl_paths as P  # noqa: E402


def read_jsonl_ids(path: Path):
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line)["id"])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=str(P.QA))
    ap.add_argument("--all-results", default=str(P.RESULTS_DIR / "out_all97.jsonl"))
    ap.add_argument("--subset-results", default=str(P.RESULTS_DIR / "out_q4_5p300.jsonl"))
    ap.add_argument("--out", default=str(P.LORA_DIR / "test_ids.json"))
    args = ap.parse_args()

    qa_path = Path(args.qa)
    if not qa_path.exists():
        raise SystemExit(f"QA file not found: {qa_path}")
    qa = {}
    with open(qa_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                qa[q["id"]] = q

    all_ids = read_jsonl_ids(Path(args.all_results))
    subset_ids = read_jsonl_ids(Path(args.subset_results))
    if len(all_ids) != len(set(all_ids)):
        raise SystemExit("duplicate ids in --all-results")
    if len(subset_ids) != len(set(subset_ids)):
        raise SystemExit("duplicate ids in --subset-results")
    missing_all = [i for i in all_ids if i not in qa]
    missing_sub = [i for i in subset_ids if i not in qa]
    if missing_all or missing_sub:
        raise SystemExit(f"ids missing from QA: all={len(missing_all)} subset={len(missing_sub)}")
    not_in_all = [i for i in subset_ids if i not in set(all_ids)]
    if not_in_all:
        raise SystemExit(f"subset ids not in all-results: {len(not_in_all)}")

    companies = sorted({qa[i]["company"] for i in all_ids})
    out = {"ids": subset_ids, "test_companies": companies}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {out_path}: ids={len(subset_ids)} test_companies={len(companies)}")


if __name__ == "__main__":
    main()
