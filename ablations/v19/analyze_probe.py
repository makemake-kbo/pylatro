"""Summarise shop_q_probe.py output: does argmax-ΔP(win) agree with the teacher, and where not, why?

usage: analyze_probe.py PROBE_DIR [--key pwin|eante]
"""
import argparse
import collections
import json
import math
from pathlib import Path


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order):
            r[i] = rank
        return r
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", type=Path)
    ap.add_argument("--key", default="pwin")
    a = ap.parse_args()
    rows = [json.loads(line) for line in (a.probe / "shop_decisions.jsonl").open()]
    rows = [r for r in rows if len(r["children"]) > 1]
    k = a.key
    print(f"{len(rows)} shop decisions with >1 legal action, {len({r['seed'] for r in rows})} games")

    by_ante = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, []])
    confusion = collections.Counter()
    disagree_gap = collections.defaultdict(list)
    spreads = collections.defaultdict(list)
    rank_pct = collections.defaultdict(list)
    rho_all = []
    for r in rows:
        kids = r["children"]
        best = max(kids, key=lambda c: c[k])
        teacher = next(c for c in kids if c["a"] == r["teacher"])
        hit = best["a"] == r["teacher"]
        row = by_ante[r["ante"]]
        row[0] += 1
        row[1] += hit
        row[2] += 1 / len(kids)
        vals = sorted(c[k] for c in kids)
        spreads[r["ante"]].append(vals[-1] - vals[0])
        below = sum(c[k] < teacher[k] for c in kids)
        rank_pct[r["ante"]].append(below / (len(kids) - 1))
        confusion[(teacher["type"], best["type"])] += 1
        if not hit:
            disagree_gap[(teacher["type"], best["type"])].append(best[k] - teacher[k])
        gains = r.get("gains") or {}
        pairs = [(gains[str(c["a"])], c[k]) for c in kids if str(c["a"]) in gains]
        if len(pairs) >= 3:
            rho = spearman([p[0] for p in pairs], [p[1] for p in pairs])
            if rho is not None:
                rho_all.append(rho)

    print(f"\ntop-1 agreement with the teacher (critic argmax {k}) vs random choice:")
    tot = [0, 0, 0.0]
    for ante in sorted(by_ante):
        n, hit, rnd, _, _ = by_ante[ante]
        tot[0] += n
        tot[1] += hit
        tot[2] += rnd
        sp = sorted(spreads[ante])
        rp = rank_pct[ante]
        print(f"  ante {ante}: n={n:5d} agree={hit / n:.3f} random={rnd / n:.3f}  "
              f"teacher-action percentile={sum(rp) / len(rp):.2f}  median spread={sp[len(sp) // 2]:.3f}")
    print(f"  all    : n={tot[0]:5d} agree={tot[1] / tot[0]:.3f} random={tot[2] / tot[0]:.3f}")

    print("\nteacher type -> critic-best type (count, share of teacher type):")
    per_teacher = collections.Counter()
    for (t, _b), c in confusion.items():
        per_teacher[t] += c
    for (t, b), c in sorted(confusion.items(), key=lambda x: -x[1]):
        gap = disagree_gap.get((t, b))
        extra = f"  mean gap {sum(gap) / len(gap):+.3f}" if gap else ""
        print(f"  {t:22s} -> {b:22s} {c:6d} ({c / per_teacher[t]:.2f}){extra}")

    if rho_all:
        rho_all.sort()
        print(f"\nSpearman(teacher shop-search gain, critic {k}) over {len(rho_all)} shops with >=3 trials: "
              f"mean {sum(rho_all) / len(rho_all):.2f}, median {rho_all[len(rho_all) // 2]:.2f}")


if __name__ == "__main__":
    main()
