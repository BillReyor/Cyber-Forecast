"""
Stage 3: critical infrastructure by sector, per US adult.

Sectors: internet/telecom/cloud, banking/payments, drinking water, electricity, fuel.
Three scenarios, each a full year:
  2025      baseline conditions
  first     first-order forecast, Nov 2026 - Nov 2027 (stage-1 drivers, nobody reacts)
  react     year two with the stage-2 reaction loops running (to Nov 2028)

Events are simulated one by one: how many in a year, what share of people each one
reaches, how long it lasts. IT-heavy sectors (internet, banks) fail mostly through
change; OT-heavy sectors (water, power, fuel) fail through attack on equipment that
cannot be patched quickly. Inputs are tagged [DATA] / [JUDGMENT]; lognormal ranges are
10th-90th percentiles.

Run:  python3 critical_infrastructure_mc.py   (needs the stage-1 and stage-2 scripts alongside)
"""
import contextlib
import io
import json
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import individual_impact_mc as s1
    import reaction_loops_mc as s2

N = s1.N
rng = np.random.default_rng(s1.SEED + 2)
POP = s1.US_POP


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return rng.lognormal(mu, sigma, N)


def beta(mean, n):
    return rng.beta(mean * n, (1 - mean) * n, N)


# ------------------------------------------------- DRIVERS FROM STAGES 1 AND 2
g_change = s1.drv["outage_growth"]                                 # change-failure events vs 2025
g_attack = s1.drv["exploit_growth"] ** s1.drv["passthrough"]       # exploit-driven attacks vs 2025
g_ot = s1.drv["ot_growth"]                                         # physical-consequence OT attacks
ALL = s2.runs["ABCDEF"]
om2 = ALL["outage_rate"][1]                 # year-two outage-rate multiplier from reactions
bm2 = ALL["breach_vol"][1]                  # year-two breach multiplier from reactions
dev2 = ALL["device"][1] / s2.fo["device"][1]  # year-two unpatchable-device stock multiplier
# public reaction: primed by the Nov 2026 cluster, more so if outages keep running hot
panic = np.maximum(1 + s2.P["pi"] * (1 + (om2 > 1.2)), 0.2)

# ------------------------------------------------------------------ SECTORS
# reach = (median, sigma, cap) of the share of people hit by one event;
# dur = (median hours, sigma). "Serious" = lasts at least `thr` hours.
S = {}

# INTERNET / MOBILE / CLOUD
# [DATA->JUDGMENT] major multi-hour US events per year, 2025 conditions. Anchors: AWS and
#   Azure (Oct 2025), Cloudflare (Nov and Dec 2025), Verizon (Jan 2026, ~10 hours).
# [DATA] cause: Verizon "a software issue"; AT&T 2024 a software update (125M devices);
#   Cloudflare a bad configuration; Microsoft Nov 2026 a defect from a July update.
S["internet"] = dict(
    lam0=lognorm(4, 9), change=beta(0.80, 20), attack=beta(0.10, 20),
    reach=(0.04, 1.1, 0.50), dur=(5, 0.7), thr=4, big=0.10, big_hours=4,
    g_att=g_attack, react_change=om2, react_att=bm2, amp=None)

# BANKING / PAYMENTS
# [DATA->JUDGMENT] UK Treasury Committee: nine banks logged 158 IT failures and 803 hours
#   in two years (~9 incidents and ~45 hours per bank per year, ~5 hours each); system
#   change was the leading cause, then third parties. Scaled to broad, multi-hour US events.
# [DATA] Nov 16 2026: a Chase software bug delayed payments at several other large banks.
S["banking"] = dict(
    lam0=lognorm(8, 25), change=beta(0.60, 20), attack=beta(0.10, 20),
    reach=(0.02, 0.9, 0.35), dur=(4, 0.8), thr=4, big=0.10, big_hours=4,
    g_att=g_attack, react_change=om2, react_att=bm2, amp=None)

# DRINKING WATER (consumer-visible: boil-water notice, pressure or supply loss)
# [DATA->JUDGMENT] 2025 conditions: about one visible US incident a year, small systems.
# [DATA] 2026: EPA counts 100+ water and wastewater systems targeted in 12 states; some
#   pressure loss, flooding and boil-water notices; systems hit served 400-1,700 people.
# [JUDGMENT] forecast-window growth vs 2025 is wide because it tracks a live conflict.
# [DATA->JUDGMENT] reaction: FBI/EPA told operators to pull exposed controls off the
#   internet (hardening, 0.5-1.1x) while unpatchable devices keep accumulating (dev2).
S["water"] = dict(
    lam0=lognorm(0.5, 3.0), change=np.zeros(N), attack=np.ones(N),
    reach=(3_000 / POP, 2.0, 5e6 / POP), dur=(36, 0.7), thr=0, big=1e5 / POP, big_hours=0,
    g_att=lognorm(2, 25), react_change=1.0, react_att=dev2 * rng.uniform(0.5, 1.1, N),
    amp=panic)

# ELECTRICITY (cyber- or software-caused loss of supply to customers)
# [DATA] NERC: no loss of load in North America has been attributed to a cyberattack.
#   So the 2025 baseline is zero and the forecast is the chance of a first.
# [JUDGMENT] events per year in the forecast window. Anchors: Ukraine 2015 (~230,000
#   customers, hours); Poland Dec 2025 (30+ renewable sites, 2 heat-and-power plants);
#   Dragos: a group scanned exposed US industrial devices for four months; the 2026 water
#   intrusions show small-utility control systems are reachable.
S["power"] = dict(
    lam0=np.zeros(N), change=np.zeros(N), attack=np.ones(N),
    reach=(1e5 / POP, 1.5, 3e7 / POP), dur=(6, 1.0), thr=0, big=1e5 / POP, big_hours=0,
    lam1=lognorm(0.05, 0.45), g_att=1.0, react_change=1.0, react_att=dev2, amp=None)

# FUEL (shortage at the pump)
# [DATA->JUDGMENT] one Colonial-scale event in roughly six years. Colonial carried 45% of
#   East Coast fuel; NC stations dry went 8.5% -> ~70% in two days on panic buying.
S["fuel"] = dict(
    lam0=lognorm(0.08, 0.40), change=np.zeros(N), attack=np.ones(N),
    reach=(2e6 / POP, 1.3, 5e7 / POP), dur=(96, 0.5), thr=0, big=1e6 / POP, big_hours=0,
    g_att=g_ot, react_change=1.0, react_att=dev2, amp=panic)


def simulate(rates, sec, amp=None):
    """rates: list of per-draw annual event rates (one per cause class)."""
    med, sig, cap = sec["reach"]
    dmed, dsig = sec["dur"]
    logq, hours = np.zeros(N), np.zeros(N)
    big, any_ev = np.zeros(N, bool), np.zeros(N, bool)
    for rate in rates:
        n = rng.poisson(np.maximum(rate, 0))
        idx = np.repeat(np.arange(N), n)
        f = rng.lognormal(np.log(med), sig, idx.size)
        if amp is not None:
            f = f * amp[idx]
        f = np.minimum(f, cap)
        d = rng.lognormal(np.log(dmed), dsig, idx.size)
        serious = d >= sec["thr"]
        logq += np.bincount(idx, weights=np.log1p(-f * serious), minlength=N)
        hours += np.bincount(idx, weights=f * d, minlength=N)
        hit = (f >= sec["big"]) & (d >= sec["big_hours"])
        big |= np.bincount(idx, weights=hit.astype(float), minlength=N) > 0
        any_ev |= n > 0
    return dict(p=1 - np.exp(logq), hours=hours, big=big, any=any_ev)


def scenarios(sec):
    lam0, c, a = sec["lam0"], sec["change"], sec["attack"]
    other = np.maximum(1 - c - a, 0)
    lam_att1 = sec.get("lam1", lam0 * a * sec["g_att"])
    return {
        "2025": simulate([lam0 * c, lam0 * a, lam0 * other], sec),
        "first": simulate([lam0 * c * g_change, lam_att1, lam0 * other], sec),
        "react": simulate([lam0 * c * g_change * sec["react_change"],
                           lam_att1 * sec["react_att"], lam0 * other], sec, sec["amp"]),
    }


BIG_LABEL = {"internet": "10%+ of adults, 4h+", "banking": "10%+ of adults, 4h+",
             "water": "100,000+ people", "power": "100,000+ people", "fuel": "1M+ people"}
NAME = {"internet": "Internet / mobile / cloud (down 4h+)", "banking": "Banking / payments (down 4h+)",
        "water": "Drinking water (notice or supply loss)", "power": "Electricity (cyber/software-caused)",
        "fuel": "Fuel (shortage at the pump)"}


def q(v, pct):
    return float(np.percentile(v, pct))


out, res = [], {}
print(f"{N:,} draws per scenario. Per US adult, per year.\n")
for k, sec in S.items():
    res[k] = r = scenarios(sec)
    print(f"=== {NAME[k]}")
    print(f"  {'':34s} {'2025':>12s} {'first-order':>12s} {'with reactions':>15s}")
    row = lambda label, f: print(f"  {label:34s} " + " ".join(f"{f(r[s]):>12s}" if s != 'react' else f"{f(r[s]):>15s}"
                                                             for s in ("2025", "first", "react")))
    if k in ("internet", "banking"):
        row("chance adult is hit (median)", lambda x: f"{100*q(x['p'],50):.0f}%")
        row("  80% interval", lambda x: f"{100*q(x['p'],10):.0f}-{100*q(x['p'],90):.0f}%")
    else:
        row("chance adult is hit (mean)", lambda x: f"{100*x['p'].mean():.3f}%")
        row("  i.e. about 1 in", lambda x: "-" if x['p'].mean() == 0 else f"{1/x['p'].mean():,.0f}")
    row("hours lost per adult (mean)", lambda x: f"{x['hours'].mean():.2f}")
    row(f"P(event: {BIG_LABEL[k]})", lambda x: f"{100*x['big'].mean():.0f}%")
    if k == "power":
        row("P(any cyber-caused outage event)", lambda x: f"{100*x['any'].mean():.0f}%")
    print()
    for s in ("2025", "first", "react"):
        out.append(dict(sector=k, scenario=s, p_median=q(r[s]["p"], 50), p_mean=float(r[s]["p"].mean()),
                        p10=q(r[s]["p"], 10), p90=q(r[s]["p"], 90), hours=float(r[s]["hours"].mean()),
                        p_big=float(r[s]["big"].mean())))

print("=== Across sectors")
for s, label in (("2025", "2025"), ("first", "first-order"), ("react", "with reactions")):
    miss = np.ones(N)
    for k in S:
        miss *= 1 - res[k][s]["p"]
    anyp = 1 - miss
    phys = 1 - (1 - res["water"][s]["p"]) * (1 - res["power"][s]["p"]) * (1 - res["fuel"][s]["p"])
    bigphys = res["water"][s]["big"] | res["power"][s]["big"] | res["fuel"][s]["big"]
    twoit = res["internet"][s]["big"] & res["banking"][s]["big"]
    hrs = sum(res[k][s]["hours"].mean() for k in S)
    print(f"  {label:15s} adult loses at least one of the five: median {100*q(anyp,50):.0f}% "
          f"(80% {100*q(anyp,10):.0f}-{100*q(anyp,90):.0f}%) | water/power/fuel: mean {100*phys.mean():.2f}% "
          f"| hours lost {hrs:.1f} | P(large water/power/fuel event) {100*bigphys.mean():.0f}% "
          f"| P(national internet AND banking event same year) {100*twoit.mean():.0f}%")
print("\nContext, all causes (EIA): the average US electricity customer had 1.5 interruptions and "
      "11 hours without power in 2024; about 2 hours a year excluding major events.")
json.dump(out, open("sector_results.json", "w"), indent=1)
