import json, math, os, statistics, sys

def slope(vals):
    n = len(vals)
    if n < 3:
        return 0.0
    ys = [math.log1p(v) for v in vals]
    ws = [1 + i / (n - 1) for i in range(n)]
    sw = sum(ws)
    mx = sum(w * i for i, w in enumerate(ws)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    num = sum(w * (i - mx) * (y - my) for i, (w, y) in enumerate(zip(ws, ys)))
    den = sum(w * (i - mx) ** 2 for i, w in enumerate(ws))
    s = num / den if den else 0.0
    return max(-0.10, min(0.35, s))

def live(g):
    d = g['daily_visits']
    age = g['days_since_release']
    return d if age >= len(d) else d[len(d) - age:]

def drift(games):
    num = den = 0.0
    for g in games:
        d = g['daily_visits']
        h = len(d) // 2
        num += sum(d[h:]); den += sum(d[:h])
    return num / den if den > 0 else 1.0

def pcts(vals):
    n = len(vals)
    if n == 1:
        return [0.5]
    out = []
    for v in vals:
        less = sum(1 for x in vals if x < v)
        eq = sum(1 for x in vals if x == v)
        out.append((less + 0.5 * (eq - 1)) / (n - 1))
    return out

def probs(games):
    el = [g for g in games if g['visits'] < 25000]
    est = [g for g in games if g['visits'] >= 25000]
    dall = drift(games)
    dest = drift(est) if est else dall
    favp = pcts([g['favorites'] / g['visits'] if g['visits'] else 0.0 for g in el])
    sesp = pcts([g['avg_session_min'] for g in el])
    out = []
    for k, g in enumerate(el):
        d = g['daily_visits']; v = g['visits']
        level = math.log10(sum(d[-3:]) / len(d[-3:]) + 1)
        h = len(d) // 2
        ratio = math.log((sum(d[h:]) + 20) / (sum(d[:h]) + 20)) if h else 0.0
        spike = 0.0
        if len(d) >= 9:
            base = statistics.median(d[-9:-2])
            if base >= 30:
                surge = (sum(d[-2:]) / 2 + 1) / (base + 1)
                if surge > 3:
                    spike = -math.log(surge / 3)
        s = (0.61 * level - 0.52 * ratio + 6.5 * slope(live(g))
             - 0.09 * favp[k] + 0.26 * sesp[k] + 0.09 * math.log10(v + 1)
             + 0.78 * spike - (0.19 if g['days_since_release'] <= 5 else 0.0))
        t = 1.58 * s - 6.1 + 0.9 * math.log(dest)
        try:
            p = 1 / (1 + math.exp(-t))
        except OverflowError:
            p = 0.0
        out.append(p)
    return el, out, dall

def rank_snapshot(games):
    el, ps, dall = probs(games)
    if not el:
        return []
    ids = [g['id'] for g in el]
    top = sorted(range(len(el)), key=lambda i: (-ps[i], ids[i]))[:10]
    if dall < 1.075 and sum(ps[i] for i in top) < 0.83:
        return []
    s7 = [slope(live(g)[-7:]) for g in el]
    pj = []
    for k, g in enumerate(el):
        d = g['daily_visits']
        b = sum(d[-3:]) / 3
        cur = math.log(b) if b > 0 else 0.0
        ss = s7[k]; tot = 0.0
        for day in range(30):
            if day and day % 7 == 0:
                ss *= 0.88
            cur += ss; tot += math.exp(cur)
        pj.append(tot / max(100000 - g['visits'], 1))
    def rk(vals):
        order = sorted(range(len(el)), key=lambda i: (-vals[i], ids[i]))
        out = [0] * len(el)
        for pos, i in enumerate(order):
            out[i] = pos + 1
        return out
    rp, r7, rj = rk(ps), rk(s7), rk(pj)
    final = sorted(range(len(el)), key=lambda i: (5 * rp[i] + 2 * r7[i] + 2 * rj[i], ids[i]))
    return [ids[i] for i in final[:10] if ps[i] >= 0.10]

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else '/input'
    dst = sys.argv[2] if len(sys.argv) > 2 else '/output'
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if name.endswith('.in'):
            games = json.load(open(os.path.join(src, name)))['games']
            out = {'ranked': rank_snapshot(games)}
            json.dump(out, open(os.path.join(dst, name[:-3] + '.out'), 'w'))

if __name__ == '__main__':
    main()
