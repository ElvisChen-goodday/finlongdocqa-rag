#!/usr/bin/env python3
"""Metric self-test — runs with no data, no GPU, no API key.

    python selftest.py

Asserts the exact behaviour of every metric used in the README, so the numbers in
results/*.jsonl can be re-derived rather than taken on trust. Exits non-zero on failure.
"""
import sys

from em_paper import answer_string, f1, norm, strict_em, tol

CASES = []


def case(name, got, want):
    CASES.append((name, got, want))


# ── normalization (§A.3: commas, currency symbols, whitespace, % removed;
#    parentheses negatives become a leading minus) ──────────────────────────
case("commas + currency", norm("$1,234,567.89"), "1234567.89")
case("euro sign + space", norm("€ 1 234.50"), "1234.50")
case("parenthesized negative", norm("(45.2)"), "-45.2")
case("percent stripped, not rescaled", norm("12.5%"), "12.5")
case("trailing period", norm("52.11."), "52.11")
case("plain int", norm(23), "23")
case("None", norm(None), "")
case("idempotent", norm(norm("(1,000)")), norm("(1,000)"))

# ── strict EM is STRING equality, and trailing zeros are NOT normalized.
#    This is the single biggest source of confusion when comparing with the paper. ──
case("exact match", strict_em("52.11", 52.11), True)
case("trailing zero counts as a miss", strict_em("1234.50", 1234.5), False)
case("trailing zero, same string", strict_em("1234.5", 1234.5), True)
case("int vs float string", strict_em("23", 23.0), False)
case("currency in prediction", strict_em("$52.11", 52.11), True)
case("no answer", strict_em(None, 52.11), False)
case("NONE is not a number", strict_em("NONE", 52.11), False)
case("wrong value", strict_em("52.12", 52.11), False)

# ── Tol: |p-g| <= 1e-4 + 1e-3*max(|g|,1e-12) ────────────────────────────────
case("tol accepts 0.1%", tol(5.0, 5.0001), True)
case("tol rejects 0.4%", tol(5.0, 5.02), False)
case("tol scales with magnitude", tol(1_000_010.0, 1_000_000.0), True)   # 1e-5 rel
case("tol rejects 1%", tol(1_010_000.0, 1_000_000.0), False)
case("tol on zero", tol(0.0, 0.0), True)
case("tol None", tol(None, 1.0), False)

# ── F1: token-level on the normalized string ────────────────────────────────
case("f1 identical", f1("52.11", 52.11), 1.0)
case("f1 disjoint", f1("2.67", 52.11), 0.0)
case("f1 empty", f1("", 52.11), 0.0)

# ── answer extraction: last ANSWER: line wins ───────────────────────────────
case("extract last", answer_string("calc\nANSWER: 3.1\nANSWER: 52.11"), "52.11")
case("extract with spaces", answer_string("ANSWER:   1,234.5  "), "1,234.5")
case("no answer line", answer_string("I cannot find it."), None)
case("NONE reply", answer_string("ANSWER: NONE"), "NONE")


def main():
    bad = [(n, g, w) for n, g, w in CASES if g != w]
    for n, g, w in CASES:
        print(f"{'FAIL' if g != w else ' ok '}  {n:34s} got={g!r:14} want={w!r}")
    print(f"\n{len(CASES) - len(bad)}/{len(CASES)} passed")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
