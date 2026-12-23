"""Summarise loss_replay.py output. usage: loss_report.py LOSSES.jsonl"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

rows = [json.loads(x) for x in open(sys.argv[1])]
print(f"{len(rows)} games, {sum(r['won'] for r in rows)} won, {sum(not r['matches_panel'] for r in rows)} replays differ "
      f"from the panel, {sum(r['stalled'] for r in rows)} stalled")
losses = [r for r in rows if not r["won"]]
decks = sorted({r["deck"] for r in rows})

print("\n== losses by death ante (all decks / per deck)")
print("ante  " + "  ".join(f"{d[2:]:>9s}" for d in decks) + "      all")
for ante in range(1, 9):
    c = [sum(1 for r in losses if r["deck"] == d and r["death"].get("ante") == ante) for d in decks]
    print(f"{ante:4d}  " + "  ".join(f"{x:9d}" for x in c) + f"  {sum(c):7d}")

print("\n== losses by blind and ante")
bt = Counter((r["death"].get("ante"), r["death"].get("blind")) for r in losses)
for ante in range(1, 9):
    print(f"ante {ante}: " + ", ".join(f"{b} {bt[(ante, b)]}" for b in ("Small", "Big", "Boss")))

print("\n== boss deaths (count); boss deaths are", sum(r["death"].get("blind") == "Boss" for r in losses), "of", len(losses))
bc = Counter(r["death"]["boss"] for r in losses if r["death"].get("blind") == "Boss")
for b, n in bc.most_common(15):
    antes = Counter(r["death"]["ante"] for r in losses if r["death"].get("boss") == b and r["death"].get("blind") == "Boss")
    print(f"  {b:18s} {n:3d}   antes {dict(sorted(antes.items()))}")

print("\n== how close: final score / target at death")
fr = np.array([r["death"].get("final_score", r["death"].get("score", 0)) / max(r["death"].get("target", 1), 1) for r in losses])
for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, .9), (.9, 1.01)):
    print(f"  {lo:.2f}-{hi:.2f}: {int(((fr >= lo) & (fr < hi)).sum()):4d}")
print(f"  median {np.median(fr):.2f}")
for ante_lo, ante_hi in ((1, 2), (3, 5), (6, 8)):
    s = np.array([lo <= r["death"].get("ante", 0) <= ante_hi for r, lo in zip(losses, [ante_lo] * len(losses))])
    if s.any():
        print(f"  antes {ante_lo}-{ante_hi}: n {s.sum()}, median fraction {np.median(fr[s]):.2f}, "
              f">=0.75 {int((fr[s] >= .75).sum())}")


def shop_at(r, ante):
    sh = [s for s in r["shops"] if s["ante"] == ante]
    return sh[0] if sh else None


print("\n== build at the first shop of each ante: games that went on to win vs lose (reaching that ante)")
print("ante   n_win n_lose | jokers W/L | $ W/L | hand levels W/L | top-hand level W/L")
for ante in range(1, 9):
    w = [shop_at(r, ante) for r in rows if r["won"] and shop_at(r, ante)]
    lo = [shop_at(r, ante) for r in losses if shop_at(r, ante)]
    if not w or not lo:
        continue
    f = lambda xs, g: np.mean([g(x) for x in xs])
    nj = lambda x: len(x["jokers"])
    lv = lambda x: sum(v - 1 for v in x["levels"].values())
    tl = lambda x: x["levels"].get(x["top_hand"], 1) if x["top_hand"] else 1
    print(f"{ante:4d}   {len(w):5d} {len(lo):6d} | {f(w, nj):4.2f}/{f(lo, nj):4.2f} | {f(w, lambda x: x['dollars']):5.1f}/"
          f"{f(lo, lambda x: x['dollars']):5.1f} | {f(w, lv):5.2f}/{f(lo, lv):5.2f} | {f(w, tl):4.2f}/{f(lo, tl):4.2f}")

print("\n== top hand type at death (losses) vs at the end (wins)")
th_l = Counter(r["final"]["top_hand"] for r in losses)
th_w = Counter(r["final"]["top_hand"] for r in rows if r["won"])
for h in sorted(set(th_l) | set(th_w), key=lambda h: -(th_l[h] + th_w[h]))[:10]:
    print(f"  {str(h):18s} losses {th_l[h]:4d} ({th_l[h] / len(losses):.0%})  wins {th_w[h]:4d} ({th_w[h] / max(1, len(rows) - len(losses)):.0%})")

print("\n== Jokers held at death/end: over-represented in losses (held by >=20 games)")
jl = Counter(j for r in losses for j in set(r["final"]["jokers"]))
jw = Counter(j for r in rows if r["won"] for j in set(r["final"]["jokers"]))
nl, nw = len(losses), len(rows) - len(losses)
tab = [(j, jl[j], jw[j], (jl[j] / nl) / max(jw[j] / nw, 1e-3)) for j in set(jl) | set(jw) if jl[j] + jw[j] >= 20]
for j, a, b, ratio in sorted(tab, key=lambda t: -t[3])[:12]:
    print(f"  {j:22s} losses {a:4d} ({a / nl:.0%})  wins {b:4d} ({b / nw:.0%})  ratio {ratio:.2f}")
print("  ... most win-associated:")
for j, a, b, ratio in sorted(tab, key=lambda t: t[3])[:12]:
    print(f"  {j:22s} losses {a:4d} ({a / nl:.0%})  wins {b:4d} ({b / nw:.0%})  ratio {ratio:.2f}")

print("\n== Jokers held at death, by death ante (losses), mean count")
for ante in range(1, 9):
    xs = [len(r["final"]["jokers"]) for r in losses if r["death"].get("ante") == ante]
    if xs:
        print(f"  ante {ante}: n {len(xs):3d}, jokers {np.mean(xs):.2f}, $ {np.mean([r['final']['dollars'] for r in losses if r['death'].get('ante') == ante]):.1f}")

print("\n== actions per game, antes 1-4, wins vs losses that reached ante 4+")
acts = defaultdict(lambda: [0, 0])
wg = [r for r in rows if r["won"]]
lg = [r for r in losses if r["death"].get("ante", 0) >= 5]
for grp, idx in ((wg, 0), (lg, 1)):
    for r in grp:
        for k, v in r["actions"].items():
            a, name = k.split(":", 1)
            if int(a) <= 4:
                acts[name][idx] += v
for name, (w, l) in sorted(acts.items(), key=lambda t: -(t[1][0] + t[1][1])):
    print(f"  {name:20s} wins {w / len(wg):6.2f}   losses(ante>=5) {l / max(len(lg), 1):6.2f}")
