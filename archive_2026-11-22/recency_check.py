"""
Recency check for stages 8 and 9.

Three places the model leans on the last year or two:
  1. base rates for supply incidents come from 2024-25 clusters (blood, devices, medicines)
     and, for refrigeration, from a wave three weeks old; the worm rate leans the other way,
     on a quiet recent decade
  2. 2026 surges (water, device makers) happened in a year with open hostilities
  3. the attack curve is fitted to one year of change and extrapolated

Correction: blend each recent rate with a 10-year (worms: ~40-year) rate; fade the 2026
surges further; and give some weight to "2026 was a one-off step" by holding AI capability
at today's level. Long-run counts are from memory and marked as such.
Run:  python3 recency_check.py   (needs coupled_mc.py and stages 1-8 alongside)
"""
import contextlib, io, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import coupled_mc as c
s8, s7 = c.s8, c.s7
N, W, wm, wq = c.N, c.W, c.wm, c.wq
r = np.random.default_rng(c.s1.SEED + 10)
def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2; sg = (np.log(p90) - np.log(p10)) / (2 * c.s1.Z90)
    return r.lognormal(mu, sg, N)
fmt = lambda x: f"{100*wq(x,50):.1f}% ({100*wq(x,10):.0f}-{100*wq(x,90):.0f})"

# ---- 1. how recent are the base rates?  [counts 2016-2023 are from memory]
print("How the model's 2025 base rates compare with the eight years before the window they came from")
print(f"  {'chain':20s} {'model rate/yr':>14s} {'expected 2016-23':>17s} {'recalled 2016-23':>17s} {'chance of that few':>19s}")
from math import exp, factorial
for n_, seen in (("blood", 0), ("devices", 2), ("medicines", 1), ("food", 6), ("pay", 2)):
    lam = c.s8.C[n_]["lam"]
    pk = sum(np.exp(-8 * lam) * (8 * lam) ** k / factorial(k) for k in range(seen + 1))
    print(f"  {s8.NAME[n_]:20s} {wm(lam):14.2f} {8*wm(lam):17.1f} {seen:17d} {100*wm(pk):18.1f}%")

# ---- corrected inputs
q = r.uniform(0.3, 0.7, N)                 # [JUDGMENT] chance the recent rate is the new normal
recent = r.random(N) < q
LONG = dict(blood=lognorm(0.08, 0.40), devices=lognorm(0.15, 0.80), medicines=lognorm(0.15, 0.80))
LONG_W = lognorm(0.12, 0.60)             # [DATA->JUDGMENT, from memory] ~11 global worm outbreaks in 1988-2025
keep = {k: s8.C[k]["lam"].copy() for k in LONG}
keep.update(lnext=s8.CC["lnext"].copy(), geo=s8.G["dev_geo"].copy(), lam_w=c.K["lam_w"].copy(),
            util={p: c.util7[p].copy() for p in c.PER}, sup={p: c.supply8[p].copy() for p in c.PER})
FADE = r.uniform(0.3, 0.9, N)              # [JUDGMENT] extra fade of the 2026 surge in water and device attacks

def stage8(corr_rates, fade):
    for k in LONG:
        s8.C[k]["lam"] = np.where(recent, keep[k], LONG[k]) if corr_rates else keep[k]
    s8.CC["lnext"] = np.where(recent, keep["lnext"], s8.CC["lytd"]) if corr_rates else keep["lnext"]
    out, big, anyb = {}, {}, {}
    for p in c.PER:
        s8.G["dev_geo"] = keep["geo"] * (fade if (fade is not None and p in ("next", "after")) else 1.0)
        o = s8.run(p)
        lis = s8.total(o, "ser")
        out[p] = 1 - (1 - lis) * (1 - s8.other(lis))
        big[p] = np.any([o[n_]["big"] for n_ in s8.LISTED], axis=0)
        anyb[p] = {n_: o[n_]["big"] for n_ in s8.LISTED}
    s8.G["dev_geo"] = keep["geo"]
    for k in LONG:
        s8.C[k]["lam"] = keep[k]
    s8.CC["lnext"] = keep["lnext"]
    return out, big, anyb

def setup(corr_rates, fade):
    sup, big, anyb = stage8(corr_rates, fade)
    for p in c.PER:
        c.supply8[p] = sup[p]
        if fade is not None and p in ("next", "after"):
            w_ = 1 - (1 - s7.SEC[p]["water"]["p"]) ** fade
            c.util7[p] = 1 - (1 - w_) * (1 - s7.SEC[p]["power"]["p"]) * (1 - s7.SEC[p]["fuel"]["p"])
        else:
            c.util7[p] = keep["util"][p]
    c.K["lam_w"] = np.where(recent, keep["lam_w"], LONG_W) if corr_rates else keep["lam_w"]
    return big, anyb

def run(freeze=False):
    c.FREEZE = freeze
    off, on = c.simulate({k: False for k in c.SWITCHES}), c.simulate({})
    c.FREEZE = False
    return off, on

rows = []
big0, any0 = setup(False, None); off0, on0 = run()
rows.append(("As delivered", off0, on0, big0))
big1, any1 = setup(True, None); off1, on1 = run()
rows.append(("1. base rates blended with the long run", off1, on1, big1))
big2, any2 = setup(True, FADE); off2, on2 = run()
rows.append(("2. + 2026 surges fade further", off2, on2, big2))
offF, onF = run(freeze=True)
w_blip = r.uniform(0.2, 0.5, N)            # [JUDGMENT] chance 2026 was a one-off step
blip = r.random(N) < w_blip
mix = lambda a, b: {p: {k: np.where(blip, b[p][k], a[p][k]) for k in ("head", "net", "worms", "A")} for p in ("next", "after")}
off3, on3 = mix(off2, offF), mix(on2, onF)
rows.append(("3. + chance 2026 was a one-off step", off3, on3, big2))

print("\nHeadline: at least one serious harm per adult, per year")
print(f"  {'':42s} {'in sequence 2027':>18s} {'coupled 2027':>16s} {'in sequence 2028':>18s} {'coupled 2028':>16s}")
for label, off, on, _ in rows:
    print(f"  {label:42s} {fmt(off['next']['head']):>18s} {fmt(on['next']['head']):>16s} {fmt(off['after']['head']):>18s} {fmt(on['after']['head']):>16s}")
print(f"  {'   (if 2026 was a one-off step, for certain)':42s} {fmt(offF['next']['head']):>18s} {fmt(onF['next']['head']):>16s} {fmt(offF['after']['head']):>18s} {fmt(onF['after']['head']):>16s}")
print("\nOther figures (as delivered -> recency-corrected)")
print(f"  attack index, 2027 (x 2025):          {wq(on0['next']['A'],50):.1f} -> {wq(on3['next']['A'],50):.1f}   (one-off step world: {wq(onF['next']['A'],50):.1f})")
print(f"  coupled 2028 reaches 50%:             {100*wm(on0['after']['head']>=0.5):.0f}% -> {100*wm(on3['after']['head']>=0.5):.0f}%")
print(f"  self-spreading attack next year:      {100*wm(on0['next']['worms']>0):.0f}% -> {100*wm(on3['next']['worms']>0):.0f}%")
print(f"  at least one large supply incident:   {100*wm(big0['next']):.0f}% -> {100*wm(big2['next']):.0f}%   (2025: {100*wm(big0['2025']):.0f}% -> {100*wm(big2['2025']):.0f}%)")
for n_ in s8.LISTED:
    print(f"     {s8.NAME[n_]:22s} {100*wm(any0['next'][n_]):.0f}% -> {100*wm(any2['next'][n_]):.0f}%")
print(f"  after reimbursement, coupled 2027/28: {100*wq(on0['next']['net'],50):.1f}% / {100*wq(on0['after']['net'],50):.1f}%  ->  {100*wq(on3['next']['net'],50):.1f}% / {100*wq(on3['after']['net'],50):.1f}%")
