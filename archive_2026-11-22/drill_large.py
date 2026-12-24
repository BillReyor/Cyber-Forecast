import contextlib, io, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import goods_stock_mc as s8
N, W, C, T, CC = s8.N, s8.W, s8.C, s8.T, s8.CC
wm = s8.wm
POP = 340e6
def events(r, rate, c, zero_buf=False, dur=None):
    n = r.poisson(np.maximum(rate, 0)); idx = np.repeat(np.arange(N), n); m = idx.size
    med, sig, cap = c["reach"]
    reach = np.minimum(r.lognormal(np.log(med), sig, m), cap)
    dmed, dsig = dur or c["dur"]
    days = r.lognormal(np.log(dmed), dsig, m)
    buf = np.zeros(m) if zero_buf else c["buf"][idx] * r.lognormal(0, 0.3, m)
    kap = np.where(r.random(m) < T["tau"][idx], T["kappa"][idx], 1.0)
    L = np.maximum(days - buf * kap, 0)
    return idx, reach, L
def count(idx, mask):
    return np.bincount(idx, weights=mask.astype(float), minlength=N)
TH = {"blood": (0.03, 0.09, 0.30), "medicines": (0.10, 0.30, 0.60), "food": (0.03, 0.09, 0.25), "pay": (0.03, 0.09, 0.15),
      "devices": (0.10, 0.25, 0.40), "cold": (0.025, 0.10, 0.25)}
res = {}
for p in ("2025", "next"):
    r = np.random.default_rng([11, s8.PER.index(p)])
    out = {}
    for n_ in ("blood", "devices", "medicines", "food", "pay", "cold"):
        if n_ == "cold":
            idx, reach, L = events(r, s8.cold_rate(p), C["cold"], zero_buf=True)
        else:
            idx, reach, L = events(r, C[n_]["lam"] * s8.growth(n_, p), C[n_])
        o = {"all": count(idx, np.ones(idx.size, bool))}
        for j, th in enumerate(TH[n_]):
            o[j] = count(idx, (reach >= th) & (L > C[n_]["bigL"]))
        o["long"] = count(idx, (reach >= TH[n_][0]) & (L > 7))
        if n_ == "blood":
            idx2, reach2, L2 = events(r, s8.cold_rate(p) * CC["q_blood"], C["blood"], zero_buf=True, dur=(5, 0.4))
            o["all"] += count(idx2, np.ones(idx2.size, bool))
            for j, th in enumerate(TH[n_]):
                o[j] += count(idx2, (reach2 >= th) & (L2 > 0))
        out[n_] = o
    res[p] = out
names = dict(blood="Blood supply", devices="Medical devices", medicines="Medicines", food="Food distribution", pay="Pay", cold="Refrigeration attacks")
desc = dict(blood="10M / 30M / 100M people", medicines="34M / 100M / 200M people", food="10M / 30M / 85M people", pay="5M / 14M / 24M workers",
            devices="10% / 25% / 40% of procedures", cold="1,000 / 4,000 / 10,000 stores")
for p in ("2025", "next"):
    print(f"\n=== {p}: incidents per year (weighted means) and chance of at least one")
    print(f"  {'chain':22s} {'all major':>10s} {'large':>8s} {'P(>=1 large)':>13s} {'3x larger':>10s} {'P(>=1)':>8s} {'largest tier':>13s} {'P(>=1)':>8s} {'large & >7 days':>16s}   thresholds")
    tot = {k: np.zeros(N) for k in ("all", 0, 1, 2, "long")}
    for n_, o in res[p].items():
        for k in tot: tot[k] += o[k]
        print(f"  {names[n_]:22s} {wm(o['all']):10.2f} {wm(o[0]):8.2f} {100*wm(o[0]>0):12.0f}% {wm(o[1]):10.2f} {100*wm(o[1]>0):7.0f}% {wm(o[2]):13.3f} {100*wm(o[2]>0):7.1f}% {100*wm(o['long']>0):15.0f}%   {desc[n_]}")
    print(f"  {'Any of the six':22s} {wm(tot['all']):10.2f} {wm(tot[0]):8.2f} {100*wm(tot[0]>0):12.0f}% {wm(tot[1]):10.2f} {100*wm(tot[1]>0):7.0f}% {wm(tot[2]):13.3f} {100*wm(tot[2]>0):7.1f}% {100*wm(tot['long']>0):15.0f}%")
    c0 = tot[0]
    print("  number of large incidents in the year:  " + "  ".join(f"{k}: {100*wm(c0==k):.0f}%" for k in range(0, 4)) + f"  4+: {100*wm(c0>=4):.0f}%")
    res[p]["tot"] = tot
# sensitivity of the headline probability to base rates
t = res["next"]["tot"][0]
lam = wm(t)
print(f"\nNext year: expected large incidents {lam:.2f}. If every rate were halved, chance of at least one: "
      f"{100*wm(1-np.exp(-0.5*np.where(t>=0, 1, 1)*0)) :.0f}% (placeholder)")
# proper: thin events by half
r = np.random.default_rng(5)
for f_ in (0.5, 0.25):
    thinned = r.binomial(t.astype(int), f_)
    print(f"  rates x{f_}: chance of at least one large incident {100*wm(thinned>0):.0f}%; of a 3x-larger one "
          f"{100*wm(r.binomial(res['next']['tot'][1].astype(int), f_)>0):.0f}%")
# without each chain
for n_ in names:
    rest = sum(res["next"][k][0] for k in names if k != n_)
    print(f"  without {names[n_]:22s}: {100*wm(rest>0):.0f}%")
