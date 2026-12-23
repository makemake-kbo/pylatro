"""Summarise joker_credit.py output.

usage: analyze_credit.py CREDIT_DIR [--min-n 15]

credit = factual - counterfactual, for wins (+1: the Joker / purchase won a run the counterfactual
lost) and for antes reached. The null_dollar rows say how often a $1 nudge alone flips the outcome:
any per-Joker effect has to be read against that chaos floor.
"""
import argparse
import collections
import json
import math
from pathlib import Path


def mean_se(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, math.sqrt(var / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("credit", type=Path)
    ap.add_argument("--min-n", type=int, default=15)
    a = ap.parse_args()
    rows = [json.loads(line) for line in (a.credit / "credit.jsonl").open()]
    for r in rows:
        r["dwin"] = int(r["won"]) - int(r["cf_won"])
        r["dante"] = r["max_ante"] - r["cf_max_ante"]
    games = len({r["seed"] for r in rows})
    print(f"{len(rows)} counterfactuals over {games} games\n")

    print("flip rates by kind and ante (share of counterfactuals whose win/loss differs; mean credit):")
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["kind"], r["at_ante"] if r["kind"] != "unbuy" else min(r["at_ante"], 8))].append(r)
    for kind in ("null_dollar", "remove", "unbuy"):
        for ante in sorted({k[1] for k in by if k[0] == kind}):
            rs = by[(kind, ante)]
            flips = sum(r["dwin"] != 0 for r in rs) / len(rs)
            m, se = mean_se([r["dwin"] for r in rs])
            ma, sea = mean_se([r["dante"] for r in rs])
            print(f"  {kind:11s} ante {ante}: n={len(rs):5d} flip {flips:.3f}  win credit {m:+.3f} ± {se:.3f}  ante credit {ma:+.2f} ± {sea:.2f}")

    for kind, title in (("remove", "value of HOLDING (remove at a checkpoint ante)"), ("unbuy", "value of the PURCHASE (unbuy)")):
        per = collections.defaultdict(list)
        for r in rows:
            if r["kind"] == kind:
                per[r["name"]].append(r)
        table = []
        for name, rs in per.items():
            if len(rs) < a.min_n:
                continue
            m, se = mean_se([r["dwin"] for r in rs])
            ma, _ = mean_se([r["dante"] for r in rs])
            table.append((m / se if se else 0.0, name, len(rs), m, se, ma))
        table.sort(key=lambda t: -t[3])
        print(f"\n{title}, Jokers with n >= {a.min_n}, by mean win credit:")
        for z, name, n, m, se, ma in table:
            print(f"  {name:22s} n={n:4d} win credit {m:+.3f} ± {se:.3f} (z {z:+.1f})  ante credit {ma:+.2f}")

    print("\nholding value curve for scaling Jokers (remove credit by checkpoint ante):")
    scaling = ("Red Card", "Ride the Bus", "Green Joker", "Runner", "Square Joker", "Wee Joker", "Ice Cream", "Constellation",
               "Hologram", "Lucky Cat", "Spare Trousers", "Castle", "Obelisk", "Flash Card", "Madness", "Vampire",
               "Hit the Road", "Campfire", "Throwback", "Glass Joker", "Caino", "Yorick", "Ceremonial Dagger", "Rocket",
               "Fortune Teller", "Steel Joker", "Supernova", "Card Sharp")
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["kind"] == "remove" and r["name"] in scaling:
            per[r["name"]][r["at_ante"]].append(r["dwin"])
    for name in sorted(per, key=lambda n: -sum(len(v) for v in per[n].values())):
        cells = []
        for ante in (2, 4, 6, 8):
            xs = per[name].get(ante, [])
            cells.append(f"a{ante} {sum(xs) / len(xs):+.2f} (n={len(xs):3d})" if xs else f"a{ante}    -        ")
        print(f"  {name:18s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
