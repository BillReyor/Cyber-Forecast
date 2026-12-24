"""
Draws the README charts from the results in expected/. Standard library only.
Run:  python3 charts.py [results folder] [output folder]
Each chart is written twice, for light and dark pages.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "expected")
DST = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "charts")
load = lambda n: json.load(open(os.path.join(SRC, n)))
head, cost, who, score = (load(n) for n in ("headline_results.json", "national_cost_results.json", "who_is_hit_results.json", "scorecard_results.json"))
THEME = {
    "light": dict(bg="#ffffff", ink="#191919", sub="#666666", grid="#e7e7e7", base="#c2c2c2", s1="#257de0", s2="#f47230", early="#84b9f3", late="#2370cd"),
    "dark": dict(bg="#191919", ink="#efefef", sub="#9c9c9c", grid="#303030", base="#474747", s1="#338ced", s2="#e76624", early="#1757ac", late="#519ced")}
PER = ("2025", "ytd", "next", "after")
PNAME = {"2025": ("2025", ""), "ytd": ("2026", "Jan-Nov"), "next": ("Year to", "Nov 2027"), "after": ("Year to", "Nov 2028")}
W = 760


class Svg:
    def __init__(self, h, title, subtitle, t):
        self.t, self.h = t, h
        self.o = [f'<rect width="{W}" height="{h}" fill="{t["bg"]}"/>']
        self.title = title
        self.text(24, 34, title, size=18, weight=600)
        self.text(24, 56, subtitle, fill="sub")

    def text(self, x, y, s, size=13, fill="ink", anchor="start", weight=400):
        s = str(s).replace("&", "&amp;").replace("<", "&lt;")
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{self.t[fill]}" text-anchor="{anchor}">{s}</text>')

    def line(self, x1, y1, x2, y2, c="grid", w=1):
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.t[c]}" stroke-width="{w}" stroke-linecap="{"round" if w > 1 else "butt"}"/>')

    def dot(self, x, y, c, r=5):
        self.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.t[c]}" stroke="{self.t["bg"]}" stroke-width="2"/>')

    def path(self, pts, c):
        self.o.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{self.t[c]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')

    def bar(self, x, y, w, h, c, end=None):
        """Rounded only at the data end: 'right', 'top' or None."""
        r = min(4, w / 2, h / 2)
        if end == "right":
            d = f"M{x:.1f},{y:.1f}h{w-r:.1f}q{r},0 {r},{r}v{h-2*r:.1f}q0,{r} -{r},{r}h-{w-r:.1f}z"
        elif end == "top":
            d = f"M{x:.1f},{y+h:.1f}v-{h-r:.1f}q0,-{r} {r},-{r}h{w-2*r:.1f}q{r},0 {r},{r}v{h-r:.1f}z"
        else:
            d = f"M{x:.1f},{y:.1f}h{w:.1f}v{h:.1f}h-{w:.1f}z"
        self.o.append(f'<path d="{d}" fill="{self.t[c]}"/>')

    def key(self, x, y, c, label):
        self.o.append(f'<rect x="{x}" y="{y-10}" width="12" height="12" rx="3" fill="{self.t[c]}"/>')
        self.text(x + 18, y, label, fill="sub")

    def save(self, name, mode):
        os.makedirs(DST, exist_ok=True)
        with open(os.path.join(DST, f"{name}-{mode}.svg"), "w") as fh:
            fh.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" role="img" '
                     f'aria-label="{self.title}" font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">' + "".join(self.o) + "</svg>\n")


def period_axis(s, xs, y):
    for p, x in zip(PER, xs):
        a, b = PNAME[p]
        s.text(x, y, a, anchor="middle", fill="sub")
        s.text(x, y + 17, b, anchor="middle", fill="sub")


def headline(t):
    s = Svg(400, "Chance of at least one serious cyber harm", "Per US adult, per year. Dot: middle estimate. Bar: 80% range.", t)
    y = lambda v: 330 - v * 240
    for v in (0, 0.25, 0.5, 0.75, 1):
        s.line(70, y(v), W - 24, y(v), "base" if v == 0 else "grid")
        s.text(60, y(v) + 4, f"{100*v:.0f}%", anchor="end", fill="sub")
    xs = [70 + 666 * (i + 0.5) / 4 for i in range(4)]
    for p, x in zip(PER, xs):
        lo, mid, hi = head[p]["headline"]
        s.line(x, y(lo), x, y(hi), "early", 10)
        s.dot(x, y(mid), "late", 8)
        s.text(x + 18, y(mid) + 6, f"{100*mid:.0f}%", size=17, weight=600)
    period_axis(s, xs, 352)
    return s


HARM = dict(ato="Account taken over", outage="Serious outage", scam="Money lost to a scam", care="Medical care disrupted",
            supply="Supply-chain shortage", state="State-backed attack", worm="Self-spreading attack", util="Water, power or fuel cut")


def harms(t):
    s = Svg(446, "What the harm is", "Average yearly chance of each, per US adult", t)
    s.key(24, 84, "early", "2025")
    s.key(100, 84, "late", "Year to Nov 2027")
    ks = sorted(HARM, key=lambda k: -head["next"]["harms"][k])
    x0, sc = 210, 480 / max(head["next"]["harms"].values())
    for i, k in enumerate(ks):
        y = 106 + i * 40
        s.text(x0 - 12, y + 19, HARM[k], anchor="end")
        for j, (p, c) in enumerate((("2025", "early"), ("next", "late"))):
            v = head[p]["harms"].get(k, 0.0)
            if v * sc >= 1:
                s.bar(x0, y + j * 14, max(v * sc, 2), 12, c, "right")
            s.text(x0 + v * sc + 6, y + j * 14 + 10.5, f"{100*v:.1f}%" if v else "not estimated", size=11, fill="sub")
    s.line(x0, 100, x0, 422, "base")
    return s


def money(t):
    s = Svg(420, "What it costs the United States", "Billions of dollars a year, average across simulations", t)
    s.key(24, 84, "s1", "Spent on defence")
    s.key(170, 84, "s2", "Cost of failure")
    P = cost["periods"]
    top = 250 * -(-max(P[p]["T"]["mean"] for p in PER) // 250)
    y = lambda v: 360 - v / top * 240
    for i in range(int(top // 250) + 1):
        s.line(80, y(250 * i), W - 24, y(250 * i), "grid" if i else "base")
        s.text(70, y(250 * i) + 4, f"${250*i:,}B" if i else "$0", anchor="end", fill="sub")
    xs = [80 + 656 * (i + 0.5) / 4 for i in range(4)]
    for p, x in zip(PER, xs):
        d, f = P[p]["D"]["mean"], P[p]["F"]["mean"]
        s.bar(x - 12, y(d), 24, y(0) - y(d), "s1")
        s.bar(x - 12, y(d + f), 24, y(d) - y(d + f) - 2, "s2", "top")
        s.text(x, y(d + f) - 8, f"${d+f:,.0f}B", anchor="middle", weight=600)
    period_axis(s, xs, 382)
    return s


def income(t):
    s = Svg(280, "Who can least absorb it", "Share of adults hit by a serious harm with no $400 cushion, year to Nov 2027, by family income", t)
    d = who["income"]["next"]
    x0, sc = 180, 480 / max(v["hit_nocush"][0] for v in d.values())
    for i, (k, v) in enumerate(d.items()):
        y, m = 88 + i * 44, v["hit_nocush"][0]
        s.text(x0 - 12, y + 16, k, anchor="end")
        s.bar(x0, y, m * sc, 22, "s1", "right")
        s.text(x0 + m * sc + 8, y + 16, f"{m:.0f}%", weight=600)
    s.line(x0, 78, x0, 256, "base")
    return s


MON = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def backtest(t):
    s = Svg(400, "Testing the model on 2026", "Fitted to January-August only, then asked to predict the rest. Bar: 80% range.", t)
    s.key(24, 84, "s1", "What happened")
    s.key(150, 84, "s2", "Model's prediction")
    for j, (k, name) in enumerate((("cve", "New software flaws a month"), ("kev", "Flaws added to CISA's exploited list"))):
        x0, w = 66 + j * 368, 300
        H, B = score["history"][k], score["backtest"][k]
        top = max([v for _, v in H] + [b["observed"] for b in B] + [b["model"][2] for b in B])
        step = 10000 if k == "cve" else 25
        top = step * -(-top // step)
        x, y = lambda i: x0 + w * (i + 0.5) / 12, lambda v: 350 - v / top * 200
        s.text(x0 - 42, 122, name, weight=600)
        for i in range(int(top // step) + 1):
            s.line(x0, y(step * i), x0 + w, y(step * i), "grid" if i else "base")
            s.text(x0 - 8, y(step * i) + 4, (f"{step*i//1000}K" if k == "cve" and i else step * i), anchor="end", fill="sub", size=12)
        for i in (0, 2, 4, 6, 8, 10):
            s.text(x(i), 370, MON[i], anchor="middle", fill="sub", size=12)
        for i, b in enumerate(B):
            lo, mid, hi = b["model"]
            s.line(x(8 + i), y(lo), x(8 + i), y(hi), "s2", 3)
        s.path([(x(i), y(v)) for i, v in enumerate([v for _, v in H] + [b["observed"] for b in B])], "s1")
        for i, b in enumerate(B):
            s.dot(x(8 + i), y(b["model"][1]), "s2")
    s.text(24, 392, "December is 23 days scaled to a full month.", fill="sub", size=12)
    return s


for mode, t in THEME.items():
    for name, f in (("headline", headline), ("harms", harms), ("cost", money), ("income", income), ("backtest", backtest)):
        f(t).save(name, mode)
print("wrote charts to", DST)
