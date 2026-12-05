"""Undervisited Radar: rank the next Roblox breakout.

Reads snapshot JSON files from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out for each. Local runs may pass
<input_dir> <output_dir> as argv.

Model (fitted and cross-checked on the 12 practice snapshots shipped
in the competition kit):

Each eligible game (visits < 25000) is described by eight features
computed from its snapshot record:

  L  log10 of the mean daily visits over the last 3 days (level)
  R  log week-over-week ratio of daily visits, smoothed
  S  daily log-growth slope: weighted least squares over log1p(daily
     visits) since the first nonzero day, recent days weighted more,
     clipped to [-0.10, 0.35]
  F  favorites / visits, as a within-snapshot percentile
  E  average session minutes, as a within-snapshot percentile
  A  log10 of total visits (distance already covered toward 100k)
  P  spike penalty: how far the last two days tower over the median
     of the preceding week, beyond a factor of three (only when that
     preceding level is real, >= 30/day, so genuine launches are not
     punished for starting from zero)
  Y  1 when the game is at most 5 days old

A linear score over these features is mapped to a breakout
probability by a logistic curve whose intercept shifts with the
established games' week-over-week drift (the platform's week kind
lifts or damps every game's chances). Two lessons from the practice
data are baked into the fitted signs: the sustained daily slope S is
the strongest single signal, while the raw week ratio R is *penalised*
once the slope is known, because a big ratio with no daily trend is
usually a one-off spike; and total visits A earns almost no weight,
because what matters is the next 30 days, not the stock so far.

Picks are the games with probability at least 0.10, best first, at
most ten. A snapshot whose whole-platform drift is under 1.075 and
whose ten best probabilities sum to less than 0.83 is answered with
an empty list: on the practice snapshots the nothing weeks sit at
drift <= 1.061 and prob-sum <= 0.768 while every breakout week sits
at drift >= 1.088 and prob-sum >= 0.902, and that joint signature is
the only way to score on a nothing-broke-out week.

Version 2 adds a second-opinion gate on top of the probability
ranking. Two further rankings of the same eligible games are built
from independent views of the data: the growth slope of just the
last seven live days (is the rise still accelerating into the
snapshot, or already spent?) and a physical projection that walks
the recent daily level forward thirty days at that recent slope,
the slope fading a little each week, and compares the projected
total with the visits still needed to reach 100,000. The final
order averages the three rank positions, the two extra rankings
weighted 0.4 each, and only the first ten of that combined order
can be picked. A game the probability likes but whose recent trend
and projection both dislike is pushed out of the ten, which on the
practice snapshots removes exactly the decorative extra picks that
were diluting quiet-week scores, while leaving every nothing-week
answer untouched (the empty-list test still reads the plain
probability ranking).
"""

import json
import math
import os
import statistics
import sys

# Fitted on the 12 practice snapshots (see README.md).
W_LEVEL = 0.61
W_RATIO = -0.52
W_SLOPE = 6.5
W_FAV = -0.09
W_SESS = 0.26
W_VISITS = 0.09
W_SPIKE = 0.78
W_YOUNG = -0.19
LOGISTIC_K = 1.58
LOGISTIC_B = -6.10
DRIFT_SHIFT = 0.9
PICK_BAR = 0.10
EMPTY_ALL_DRIFT = 1.075
EMPTY_PROB_SUM = 0.83
MAX_PICKS = 10
ENS_SLOPE_W = 0.4
ENS_PROJ_W = 0.4
PROJ_FADE = 0.88


def _percentiles(values):
    """Rank percentile in [0, 1] for each value, ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pct = [0.0] * len(values)
    n = len(values)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mid = (i + j) / 2.0
        p = mid / (n - 1) if n > 1 else 0.5
        for k in range(i, j + 1):
            pct[order[k]] = p
        i = j + 1
    return pct


def _slope(daily):
    """Weighted log-growth slope of the daily counts, recent days heavier."""
    n = len(daily)
    first = 0
    while first < n and daily[first] == 0:
        first += 1
    days = list(range(first, n))
    if len(days) < 3:
        return 0.0
    xs = [float(i) for i in range(len(days))]
    ys = [math.log1p(daily[t]) for t in days]
    ws = [1.0 + i / max(len(days) - 1, 1) for i in range(len(days))]
    sw = sum(ws)
    mx = sum(w * x for w, x in zip(ws, xs)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    if den <= 0:
        return 0.0
    num = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
    return max(-0.10, min(0.35, num / den))


def _spike(daily):
    """Last-two-days spike over the preceding week's median, beyond 3x."""
    if len(daily) < 4:
        return 0.0
    prev = daily[-9:-2] if len(daily) >= 9 else daily[:-2]
    if not prev:
        return 0.0
    base = statistics.median(prev)
    if base < 30:
        return 0.0
    last2 = sum(daily[-2:]) / 2.0
    return max(0.0, math.log((last2 + 1.0) / (base + 1.0)) - math.log(3.0))


def _live(daily):
    """The daily counts from the first nonzero day on."""
    first = 0
    while first < len(daily) and daily[first] == 0:
        first += 1
    return daily[first:]


def _recent_slope(daily):
    """Growth slope over just the last seven live days."""
    live = _live(daily)
    if len(live) < 4:
        return _slope(daily)
    return max(-0.10, min(0.35, _slope(live[-7:])))


def _projection_log(daily, visits, level, recent_slope):
    """log10 of (projected next-30-days visits / visits still needed).

    The recent daily level is walked forward thirty days, growing at
    the recent slope, with that slope faded by PROJ_FADE each week.
    """
    need = max(100000 - visits, 1)
    total = 0.0
    daily_level = max(level, 0.0)
    s = recent_slope
    for day in range(30):
        if day and day % 7 == 0:
            s *= PROJ_FADE
        daily_level *= math.exp(max(-0.05, min(0.30, s)))
        total += daily_level
    return math.log10((total + 1.0) / need)


def _drift(games, established_only):
    """Second-half / first-half daily visits, over a subset of games."""
    w1 = 0
    w2 = 0
    for g in games:
        if established_only and g.get("visits", 0) < 25000:
            continue
        d = g.get("daily_visits") or []
        half = len(d) // 2
        w1 += sum(d[:half])
        w2 += sum(d[half:])
    if w1 <= 0:
        return 1.0
    return w2 / float(w1)


def score_games(games):
    """Return (combined-order [(game_id, probability)], all_drift,
    est_drift, prob_top_sum) where prob_top_sum sums the ten best
    probabilities in plain probability order (the empty-list test)."""
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    all_drift = _drift(games, established_only=False)
    est_drift = _drift(games, established_only=True)
    if not eligible:
        return [], all_drift, est_drift, 0.0
    fav_pct = _percentiles(
        [g.get("favorites", 0) / max(g.get("visits", 0), 1) for g in eligible]
    )
    sess_pct = _percentiles([float(g.get("avg_session_min", 0)) for g in eligible])
    shift = DRIFT_SHIFT * math.log(max(est_drift, 0.2))
    scored = []
    extra = {}
    for idx, g in enumerate(eligible):
        d = g.get("daily_visits") or []
        n = len(d)
        level = sum(d[-3:]) / float(len(d[-3:])) if n else 0.0
        half = n // 2
        ratio = math.log((sum(d[half:]) + 20.0) / (sum(d[:half]) + 20.0)) if n else 0.0
        score = (
            W_LEVEL * math.log10(level + 1.0)
            + W_RATIO * ratio
            + W_SLOPE * _slope(d)
            + W_FAV * fav_pct[idx]
            + W_SESS * sess_pct[idx]
            + W_VISITS * math.log10(g.get("visits", 0) + 1.0)
            - W_SPIKE * _spike(d)
            + W_YOUNG * (1.0 if g.get("days_since_release", 99) <= 5 else 0.0)
        )
        logit = LOGISTIC_K * score + LOGISTIC_B + shift
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        scored.append((g["id"], prob))
        rs = _recent_slope(d)
        extra[g["id"]] = (rs, _projection_log(d, g.get("visits", 0), level, rs))
    scored.sort(key=lambda item: (-item[1], item[0]))
    prob_top_sum = sum(p for _i, p in scored[:MAX_PICKS])
    ids = [gid for gid, _p in scored]
    rank_prob = {gid: i for i, gid in enumerate(ids)}
    rank_slope = {
        gid: i
        for i, gid in enumerate(
            sorted(ids, key=lambda gid: (-extra[gid][0], gid))
        )
    }
    rank_proj = {
        gid: i
        for i, gid in enumerate(
            sorted(ids, key=lambda gid: (-extra[gid][1], gid))
        )
    }
    combined = sorted(
        scored,
        key=lambda item: (
            rank_prob[item[0]]
            + ENS_SLOPE_W * rank_slope[item[0]]
            + ENS_PROJ_W * rank_proj[item[0]],
            item[0],
        ),
    )
    return combined, all_drift, est_drift, prob_top_sum


def rank_snapshot(games):
    """Return the ranked list of game ids for one snapshot."""
    scored, all_drift, _est_drift, prob_top_sum = score_games(games)
    if not scored:
        return []
    if all_drift < EMPTY_ALL_DRIFT and prob_top_sum < EMPTY_PROB_SUM:
        return []
    return [gid for gid, p in scored[:MAX_PICKS] if p >= PICK_BAR]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot.get("games", []))
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
