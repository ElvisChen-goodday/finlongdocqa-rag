"""两态判官的天花板：203 道"触发了但没修好"的题，正确答案到底在不在候选池里？

判官只做"缺组件"检测，看不见数错。所以真正的问题是：
  触发 → 重检索 → 重答 仍然错，是因为
    (a) 候选池里根本没有这个数   → 结构性上限，判官再准也救不了
    (b) 池里有，但模型选错了行/算错了 → 生成器问题

用法：python analyze_ceiling.py [out_judge_full_strict.jsonl] [cands_all97.jsonl]
"""
import json
import re
import sys

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
REL = 1e-3          # 与 Tol 同量级：0.1% 视为"同一个数"


def nums_in(text):
    out = set()
    for m in NUM.finditer(text):
        try:
            out.add(float(m.group().replace(",", "")))
        except ValueError:
            pass
    return out


def reachable(gold, values):
    if not values:
        return False
    tol = 1e-4 + REL * max(abs(gold), 1e-12)
    return any(abs(v - gold) <= max(tol, abs(gold) * REL) for v in values)


def main():
    res_path = sys.argv[1] if len(sys.argv) > 1 else "out_judge_full_strict.jsonl"
    cand_path = sys.argv[2] if len(sys.argv) > 2 else "lora/cands_all97.jsonl"
    rows = [json.loads(l) for l in open(res_path, encoding="utf-8") if l.strip()]
    want = {r["id"]: r for r in rows
            if r["trace"] and r["trace"][0]["verdict"] == "MISSING"}
    print(f"{len(rows)} 题｜触发 {len(want)} 题")

    hit = {}          # id -> (reachable, fixed)
    with open(cand_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            if c["id"] not in want:
                continue
            r = want[c["id"]]
            pool = "\n".join(c["texts"].values())
            hit[c["id"]] = (reachable(float(c["gold"]), nums_in(pool)), bool(r["em_paper"]))
    f.close()

    tab = {(True, True): 0, (True, False): 0, (False, True): 0, (False, False): 0}
    for v in hit.values():
        tab[v] += 1
    n = sum(tab.values())
    fixed = tab[(True, True)] + tab[(False, True)]
    print(f"候选池里找得到金标数值 : {tab[(True, True)] + tab[(True, False)]:4d} 题")
    print(f"候选池里找不到         : {tab[(False, True)] + tab[(False, False)]:4d} 题")
    print()
    print(f"{'':22s}{'修好':>8s}{'仍错':>8s}")
    print(f"{'池里有这个数':22s}{tab[(True, True)]:8d}{tab[(True, False)]:8d}")
    print(f"{'池里没这个数':22s}{tab[(False, True)]:8d}{tab[(False, False)]:8d}")
    print()
    unfixed = n - fixed
    if unfixed:
        print(f"触发后仍错 {unfixed} 题：")
        print(f"  池里没有 → 结构性上限 {100 * tab[(False, False)] / unfixed:.1f}%"
              f"（{tab[(False, False)]} 题，判官救不了）")
        print(f"  池里有但没选中/算错 → 生成器 {100 * tab[(True, False)] / unfixed:.1f}%"
              f"（{tab[(True, False)]} 题，可通过更强 solver 或校验回收）")
    if n:
        print(f"\n触发题中池内可达率 {100 * (tab[(True, True)] + tab[(True, False)]) / n:.1f}%"
              f"；若可达的都答对，判官分支上限 ≈ {100 * (fixed + tab[(True, False)]) / len(rows):.2f}%"
              f"（当前 +{100 * fixed / len(rows):.2f}pp）")


if __name__ == "__main__":
    main()
