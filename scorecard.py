"""
Scorecard: does the model predict things that get counted?

  1. Backtest. Reweight the draws on Jan-Aug 2026 targets only, predict each later month, and
     compare with what happened and with two simple guesses.
  2. Score any forecast saved in forecast_log/ against observations.csv.
  3. With "log", save this version's monthly predictions to forecast_log/<date>.json.

Series: cve   CVEs published (NVD, rejected excluded)      <- model's flaws-found index
        kev   additions to CISA's exploited list           <- model's exploitation index
        itrc  US data compromises, by quarter (ITRC)       <- model's breach index, delayed, times
                                                              growth in reporting
Each index is turned into a count by scaling: prediction = index / index over the anchor period x
count over the anchor period. The anchor is the last three months known (all known quarters for
itrc). So the test is about growth from there, not the level.
Ranges add month-to-month noise, measured as the scatter of the counts around their own trend.
Limits: this is a backtest of the fit, not a blind forecast. The input ranges, and the way new flaws
and breach notices are modelled, were chosen by someone who had seen the autumn. Four months of two series is also a
small sample. The saved forecasts are the real test.
Run:  python3 scorecard.py [log YYYY-MM-DD]     (needs the stage 1-9 scripts alongside)
"""
import contextlib, csv, glob, io, json, os, sys
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import recency_check as rc
c, s7 = rc.c, rc.s7
N, QS = c.N, np.arange(1, 100) / 100
HERE = os.path.dirname(os.path.abspath(__file__))
NAME = dict(cve="New software flaws", kev="Exploited-flaw list additions", itrc="US data compromises")
KEY = dict(cve="found", kev="A", itrc="B")

# ---- monthly paths, recency-corrected: a mix of the continuing and the one-off-step world
def monthly(freeze):
    c.MONTHLY, c.FREEZE = {}, freeze
    o = c.simulate({})
    m, c.MONTHLY, c.FREEZE = c.MONTHLY, None, False
    return m, o
m2, o2 = monthly(False)
mF, _ = monthly(True)
assert np.array_equal(o2["next"]["head"], rc.on2["next"]["head"]), "recording changed the model"
M = {t: {k: np.where(rc.blip, mF[t][k], m2[t][k]) for k in m2[t]} for t in m2}

def tidx(p):                                  # months since mid-2025 covered by "2026-09" or "2026-Q3"
    y, r = int(p[:4]), p[5:]
    ms = range(3 * int(r[1]) - 2, 3 * int(r[1]) + 1) if r[0] == "Q" else [int(r)]
    return [12 * (y - 2025) + m - 7 for m in ms]
_T = sorted(M)
def logged(t):                                # breach notices logged in month t: earlier break-ins x reporting
    u = np.clip(t - s7.F["lag_n"], _T[0], _T[-1] - 1e-6)
    i, out = np.floor(u).astype(int), np.zeros(N)
    for k in np.unique(i):
        j = i == k
        out[j] = (M[k]["B"][j] * (1 - u[j] + k) + M[k + 1]["B"][j] * (u[j] - k))
    return out * s7.F["rep_n"] ** np.clip((t + 0.5 - 6) / 9, 0, 1)
idx = lambda s, ps: np.mean([logged(t) if s == "itrc" else M[t][KEY[s]] for p in ps for t in tidx(p)], axis=0)
FULL = lambda p: 91.25 if "Q" in p else 30.4
OBS, PART = {}, set()
with open(os.path.join(HERE, "observations.csv")) as fh:
    for r in csv.DictReader(fh):
        full = 90 if "Q" in r["period"] else 28
        OBS[r["series"], r["period"]] = float(r["count"]) / float(r["days_covered"]) * FULL(r["period"])
        if float(r["days_covered"]) < full:
            PART.add((r["series"], r["period"]))       # incomplete month, scaled up: provisional

def weights(targets):
    lw = sum(-0.5 * ((np.log(np.maximum(x, 1e-9)) - np.log(o)) / sd) ** 2 for x, o, sd in targets)
    w = np.exp(lw - lw.max())
    return w / w.sum()

def noise(s, months):                         # scatter of log counts around their own straight line
    y = np.log([OBS[s, p] for p in months])
    x = np.arange(len(y))
    res = y - np.polyval(np.polyfit(x, y, 1), x)
    return np.sqrt((res ** 2).sum() / (len(y) - 2))

def wquant(x, w):
    o = np.argsort(x)
    return x[o][np.minimum(np.searchsorted(np.cumsum(w[o]), QS), N - 1)]

def predict(s, p, anchor, w, sd, seed):
    level = np.mean([OBS[s, a] for a in anchor])
    z = np.random.default_rng([c.s1.SEED, 77, seed]).normal(0, sd, N)
    return wquant(np.log(idx(s, [p]) / idx(s, anchor) * level) + z, w)       # 99 log-quantiles

def crps(q, y):                               # average pinball loss x2, log scale: lower is better
    return float(2 * np.mean(np.where(y >= q, QS * (y - q), (1 - QS) * (q - y))))

show = lambda q: f"{np.exp(q[49]):8,.0f} ({np.exp(q[9]):,.0f}-{np.exp(q[89]):,.0f})"

# ================================================================= 1. BACKTEST
R = s7.R["per"]["cal"]
TRAIN = [(R["Ez"], 1.375, 0.15), (R["Ek"], 2.80, 0.25), 
         *[(s7.R["per"][k]["found"], o, 0.20) for k, o in (("q1", 1.26), ("q2", 1.72), ("ja", 2.74))],
         (s7.notices(range(6, 9)), 774 / 830.25, 0.13), (s7.notices(range(9, 12)), 1029 / 830.25, 0.13)]
Wb = weights(TRAIN)
JA = [f"2026-{m:02d}" for m in range(1, 9)]
TEST = [f"2026-{m:02d}" for m in range(9, 13)]
print(f"=== Backtest: fitted to Jan-Aug 2026 only (effective sample {1/np.sum(Wb**2):,.0f}). Median and 80% range")
print("    Percentile = where the outcome fell in the model's range (10-90 is inside). Score: lower is better.")
T6 = np.quantile(np.random.default_rng(1).standard_t(6, 400_000), QS)
from statistics import NormalDist
ZQ = np.array([NormalDist().inv_cdf(q) for q in QS])
SC, CH = {}, {}
for s in ("cve", "kev"):
    sd = noise(s, JA)
    y = np.log([OBS[s, p] for p in JA]); x = np.arange(8)
    b, a = np.polyfit(x, y, 1)
    step = np.sqrt(np.mean(np.diff(y) ** 2))
    print(f"\n  {NAME[s]} (month-to-month noise {100*sd:.0f}%)")
    print(f"  {'':9s}{'observed':>9s} {'model':>26s} {'percentile':>11s} {'same as Aug':>26s} {'trend continues':>26s}")
    for i, p in enumerate(TEST):
        o = np.log(OBS[s, p])
        qm = predict(s, p, JA[-3:], Wb, sd, i)
        qa = predict(s, p, JA, Wb, sd, i)
        qf = y[-1] + step * np.sqrt(i + 1) * ZQ
        x0 = 8 + i
        qt = a + b * x0 + sd * np.sqrt(1 + 1 / 8 + (x0 - 3.5) ** 2 / 42) * T6
        for n_, q in (("model", qm), ("model, anchored on Jan-Aug", qa), ("same as August", qf), ("trend continues", qt)):
            SC.setdefault((s, n_), []).append((crps(q, o), abs(o - q[49]), q[9] <= o <= q[89], (s, p) in PART))
        CH.setdefault(s, []).append(dict(period=p, observed=OBS[s, p], provisional=(s, p) in PART,
                                         model=[float(np.exp(qm[j])) for j in (9, 49, 89)], trend=float(np.exp(qt[49]))))
        print(f"  {p:9s}{OBS[s,p]:9,.0f}{'*' if (s,p) in PART else ' '}{show(qm):>26s} {int(np.sum(qm < o)):>11d} {show(qf):>26s} {show(qt):>26s}")
o = np.log(OBS["itrc", "2026-Q3"])
qm = predict("itrc", "2026-Q3", ["2026-Q1", "2026-Q2"], Wb, 0.12, 9)     # [JUDGMENT] quarterly noise 12%
print(f"\n  {NAME['itrc']}, Q3 2026: observed {OBS['itrc','2026-Q3']:,.0f}; model{show(qm)}, percentile {int(np.sum(qm < o))}; "
      f"same as Q2 {OBS['itrc','2026-Q2']:,.0f}")
print("  * 23 days, scaled to a full month: provisional")
print(f"\n  {'Scores':34s} {'Sep-Nov score':>14s} {'typical miss':>13s} {'in range':>9s} {'Sep-Dec score':>14s} {'typical miss':>13s} {'in range':>9s}")
for (s, n_), v in SC.items():
    f3 = [r for r in v if not r[3]]
    g = lambda r: f"{np.mean([k[0] for k in r]):14.3f} {100*(np.exp(np.mean([k[1] for k in r]))-1):12.0f}% {sum(k[2] for k in r)}/{len(r)}".rjust(38)
    print(f"  {s + ': ' + n_:34s}{g(f3)}{g(v)}")

json.dump(dict(history={s: [[p, OBS[s, p]] for p in JA] for s in CH}, backtest=CH,
               miss={f"{s}|{n_}": float(np.exp(np.mean([r[1] for r in v if not r[3]])) - 1) for (s, n_), v in SC.items()}),
          open("scorecard_results.json", "w"), indent=1)

# ================================================================= 2. SAVED FORECASTS
for path in sorted(glob.glob(os.path.join(HERE, "forecast_log", "*.json"))):
    L = json.load(open(path))
    done = [(k, OBS[tuple(k.split("|"))]) for k in L["predictions"] if tuple(k.split("|")) in OBS and tuple(k.split("|")) not in PART]
    print(f"\n=== Saved forecast {L['made']}: {len(done)} of {len(L['predictions'])} predictions can be scored")
    for k, o in done:
        q = np.array(L["predictions"][k])
        print(f"  {k:16s} observed {o:9,.0f}   predicted{show(q)}   percentile {int(np.sum(q < np.log(o)))}   score {crps(q, np.log(o)):.3f}")

# ================================================================= 3. THIS VERSION'S PREDICTIONS
SN = [f"2026-{m:02d}" for m in (9, 10, 11)]
JN = JA + SN
AHEAD = [f"2027-{m:02d}" for m in range(1, 12)]
P_ = {}
for s in ("cve", "kev"):
    for i, p in enumerate(AHEAD):
        P_[f"{s}|{p}"] = predict(s, p, SN, c.W, noise(s, JN), 20 + i)
for i, p in enumerate(("2026-Q4", "2027-Q1", "2027-Q2", "2027-Q3")):
    P_[f"itrc|{p}"] = predict("itrc", p, ["2026-Q1", "2026-Q2", "2026-Q3"], c.W, 0.12, 40 + i)
print("\n=== This version's predictions, scaled to a 30.4-day month or 91-day quarter")
for k, q in P_.items():
    print(f"  {k:16s}{show(q):>28s}")
r = c.s1.outage_events0 * np.mean([M[t]["gout"] for t in range(18, 29)], axis=0) / 12
print(f"  Major outages a month, 2027 (not scored: no agreed count exists): {c.wq(r,50):.1f} ({c.wq(r,10):.1f}-{c.wq(r,90):.1f})")
if len(sys.argv) == 3 and sys.argv[1] == "log":
    path = os.path.join(HERE, "forecast_log", sys.argv[2] + ".json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x") as fh:               # refuses to overwrite a saved forecast
        json.dump(dict(made=sys.argv[2], seed=c.s1.SEED, note="99 quantiles (1%-99%) of the natural log of the count",
                       predictions={k: [round(float(v), 4) for v in q] for k, q in P_.items()}), fh)
    print("saved", path)
