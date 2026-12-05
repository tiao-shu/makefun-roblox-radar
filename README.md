# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun bounty](https://make.fun/badge/news-image-20261204.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/news-image-20261204/tiao-shu/makefun-news-image-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![reward](https://make.fun/badge/news-image-20261204/tiao-shu/makefun-news-image-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty ($500 in USDC):
https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

## What it does

`main.py` (Python 3.13, standard library only, offline, deterministic)
reads every snapshot JSON in `/input/<id>.in` and writes
`{"ranked": [...]}` to `/output/<id>.out`: the games under 25,000
visits most likely to pass 100,000 visits within the next 30 days,
likeliest first, at most ten. For local runs, pass the directories:
`python3 main.py <input_dir> <output_dir>`.

## Approach

Each eligible game is scored from eight features of its snapshot
record: recent level (mean of the last 3 daily counts), smoothed
week-over-week ratio, a recency-weighted log-growth slope over the
14 daily counts, favorites share and average session length (both as
within-snapshot percentiles), total visits, a spike penalty for a
last-two-days surge over an established base, and a young-game flag.
A linear score over the features goes through a logistic curve whose
intercept shifts with the established games' platform drift.

Weights were fitted on the 12 practice snapshots in the competition
kit. The fitted model says the sustained daily slope is the dominant
signal; the raw week ratio is penalised once the slope is known (a
big ratio without a daily trend is usually a one-off spike); and
favorites/session length act as staying-power corrections.

The list length is adaptive: only games with breakout probability at
least 0.10 are listed. A snapshot with weak whole-platform drift
(< 1.075) and weak candidates (top-10 probabilities summing to
< 0.83) is answered with an empty list — the signature of a
nothing-broke-out week, which only an empty list can score on.

Version 2 adds a second-opinion gate. Two more rankings of the same
games are computed from independent views: the growth slope of just
the last seven live days, and a physical projection that walks the
recent daily level forward thirty days at that slope (fading weekly)
and compares the projected total with the visits still needed to
reach 100,000. The final order averages the three rank positions
(the two extra rankings weighted 0.4 each) and only its first ten
games can be picked. On the practice snapshots this removes exactly
the decorative extra picks that diluted quiet-week scores — the
weakest quiet week improves from 0.390 to 0.613 — while the
nothing-week answers stay empty. Ideas were synthesised from public
discussion of breakout prediction (growth-day counts, velocity plus
acceleration, conversion-style staying-power signals) and from the
practice data itself; all code here is original.

## Validation on the 12 practice snapshots

DCG-style score per snapshot (competition formula), final version:

| case | kind | score | | case | kind | score |
|------|------|-------|-|------|------|-------|
| p01 | quiet | 0.613 | | p07 | viral | 0.584 |
| p02 | quiet | 0.613 | | p08 | viral | 0.791 |
| p03 | quiet | 0.637 | | p09 | viral | 0.562 |
| p04 | normal | 0.640 | | p10 | nothing | 1.000 |
| p05 | normal | 0.454 | | p11 | nothing | 1.000 |
| p06 | normal | 0.412 | | p12 | nothing | 1.000 |

Mean 0.692 (version 1: 0.679), versus 0.064 / 0.046 / 0.051 for the
naive baselines (top-10 by last-day visits, by total visits, and by
simple momentum). Every practice snapshot passes its bar: 69 of the
69 points the practice set offers (version 1: 63). Split by halves
of the practice set, version 2 scores a perfect 35/35 and 34/34;
version 1 dropped the second half to 28/34 through the one quiet
week it missed. Weight searches around the chosen ensemble weights
sit on a broad plateau — many nearby weight pairs give the same
69 points — which is the robustness check for the gate.
