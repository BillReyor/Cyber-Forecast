"""
Stage 5: AI drivers on a timeline -- 2025 baseline, 2026 year to date, year to Nov 2027.

Earlier stages took "exploit growth" and "outage growth" as direct judgments. Here they
are DERIVED from AI inputs and then calibrated against what 2026 has shown so far:

  frontier capability pace     how fast the best closed models improve
  open-model lag               months until unrestricted open weights match the frontier
  adoption delay               months until criminals have working harnesses around them
  inference efficiency         cost of a fixed capability level, per year
  chip supply                  hardware prices, and rationing of frontier compute

Two indices come out, each relative to 2025 = 1:
  ATTACK index     exploit activity, driven by what unrestricted models can automate
  DISCOVERY index  flaws found (and so patches shipped), driven by frontier models

Calibration: every draw is weighted by how well it reproduces three 2026 observations
(importance weighting). Results are weighted statistics.

Time is in months since mid-2025. Periods are represented by their midpoints.
Run:  python3 ai_timeline_mc.py     (needs the stage 1-3 scripts alongside)
"""
import contextlib
import io
import json
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import individual_impact_mc as s1
    import critical_infrastructure_mc as s3

N = s1.N
rng = np.random.default_rng(s1.SEED + 4)
T_NOW = 17.0                                     # Nov 2026
T = {"2025": 0.0, "ytd": 11.5, "next": 23.0}     # period midpoints
YEARS = {"2025": 0.0, "ytd": 1.0, "next": 2.0}
LABEL = {"2025": "2025", "ytd": "2026 YTD", "next": "Year to Nov 2027"}


def U(lo, hi):
    return rng.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return rng.lognormal(mu, sigma, N)


def logistic(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------ AI INPUTS
AI = dict(
    # [DATA->JUDGMENT] frontier progress after today relative to the 2025-26 pace.
    #   METR: task-horizon doubling ~7 months long-run, ~4.3 months since 2023.
    pace=lognorm(0.7, 1.6),
    # [DATA] months by which the best open-weight model trails the closed frontier on
    #   cyber tasks. Epoch (Oct 2026): 6-7; UK AISI (Jul 2026): 4-7, down from 6-10 in
    #   2025; NIST CAISI (Sep 2026): about 4 on an aggregate index.
    lag=lognorm(4, 8),
    # [DATA->JUDGMENT] change in that lag over the coming year (AISI saw it shrink).
    lag_shrink=U(0.6, 1.1),
    # [DATA->JUDGMENT] months from open release to working criminal tooling. GLM-5.3 and
    #   Qwen3.8 shipped in Aug 2026; Google found a fully automated exploit framework on
    #   locally hosted models by Nov 2026. Abliterated variants follow each open release.
    adopt=U(1, 6),
    # [DATA->JUDGMENT] frontier-month (since mid-2025) at which half the attack chain is
    #   automatable, and how sharp the transition is. Mythos Preview (Apr 2026, month ~9.5)
    #   built working exploits unaided; GLM-5.3 nearly matched it on ExploitBench (50 vs 56
    #   of 410) five months later.
    m50=U(6, 14), w=U(2, 6),
    # [JUDGMENT] exploit activity at full automation relative to 2025. Wide prior; the
    #   calibration below does most of the work.
    uplift=lognorm(2, 40),
    # [DATA] cost of a fixed capability level falls ~13x a year (Epoch, Sep 2026):
    #   75x a year when a capability is new, 4.7x two years on.
    eff=lognorm(4.7, 40),
    # [DATA->JUDGMENT] hardware price change per year. Memory prices are up ~400% since
    #   2024 (JP Morgan) and on-demand GPU prices are rising (SemiAnalysis).
    hw=lognorm(0.9, 1.6),
    # [JUDGMENT] how much cheaper runs raise attack volume. Low: attackers are limited by
    #   cashing out, and a 27B open model already runs on one consumer GPU.
    b_att=U(0.03, 0.20),
    # ---- defenders use the frontier directly
    # [DATA->JUDGMENT] the halfway month for finding flaws may lie well ahead: published flaws were
    #   still speeding up in late 2026, so the range runs to Feb 2027 (month 20).
    d_adopt=U(0, 4), m50d=U(6, 20), wd=U(2, 6), uplift_d=lognorm(2, 80),
    b_def=U(0.10, 0.40),
    # [DATA->JUDGMENT] frontier compute available for defensive scanning, per year.
    #   SemiAnalysis: "available compute is scarce"; labs are supply-constrained.
    ration=U(0.7, 1.0),
)


def indices(t, ai=AI):
    """Attack and discovery indices at time t (months since mid-2025); 2025 = 1."""
    def tau(x):                                   # frontier capability, in frontier-months
        return np.where(x <= T_NOW, x, T_NOW + ai["pace"] * (x - T_NOW))
    lag_t = ai["lag"] * (1 - (1 - ai["lag_shrink"]) * np.clip((t - T_NOW) / 12, 0, 1))
    cost = (ai["eff"] / ai["hw"]) ** (t / 12)     # fall in cost per run since mid-2025
    s_a0 = logistic((tau(-ai["lag"] - ai["adopt"]) - ai["m50"]) / ai["w"])
    s_a = logistic((tau(t - lag_t - ai["adopt"]) - ai["m50"]) / ai["w"])
    attack = 1 + ai["uplift"] * (s_a * cost ** ai["b_att"] - s_a0)
    s_d0 = logistic((tau(-ai["d_adopt"]) - ai["m50d"]) / ai["wd"])
    s_d = logistic((tau(t - ai["d_adopt"]) - ai["m50d"]) / ai["wd"])
    disc = 1 + ai["uplift_d"] * (s_d * cost ** ai["b_def"] * ai["ration"] ** (t / 12) - s_d0)
    return np.maximum(attack, 0.3), np.maximum(disc, 0.3), s_a, cost


# -------------------------------------------------------- DOWNSTREAM PARAMETERS
P = dict(
    theta=U(0.1, 1.0),                   # pass-through: exploit activity -> breaches
    sv=s1.drv["vuln_share"], e_f=s1.drv["fraud_elasticity"],
    go_y=lognorm(0.95, 1.15), go_step=lognorm(0.97, 1.20),      # non-exploit breach vectors
    # [DATA->JUDGMENT] scam incidence. FTC 2025: reports +15%. UK Cifas H1 2026: identity
    #   fraud +9%, account takeover +5%.
    gs_y=lognorm(1.03, 1.30), gs_step=lognorm(1.03, 1.30), eps_s=U(0.0, 0.15),
    e_load=U(0.3, 0.8),                  # patch load -> change-failure outages
    absorb=U(0.85, 1.00),                # yearly gain from hotpatching, staged rollout
    k_care=U(0.2, 0.6), k_dev=U(0.4, 0.9), k_ot=U(0.1, 0.5),
    # [DATA] water: EPA counts 100+ systems targeted in 12 states in 2026 versus roughly
    #   one visible incident a year before.
    water_y=lognorm(4, 25),
    water_geo=lognorm(0.3, 2.0),         # [JUDGMENT] conflict fades or escalates
    k_water=U(0.2, 0.6), k_power=U(0.2, 0.6),
    s_ib=U(0.10, 0.40),                  # internet -> payments cascade (stage 4)
)


def drivers(period, A, D):
    """Everything downstream of the two indices, for one period."""
    if period == "2025":
        one = np.ones(N)
        return dict(A=one, D=one, B=one, gs=one, gout=one, care=one, dev=one, ot=one)
    go = P["go_y"] if period == "ytd" else P["go_y"] * P["go_step"]
    B = P["sv"] * A ** P["theta"] + (1 - P["sv"]) * go
    gs = P["gs_y"] if period == "ytd" else P["gs_y"] * P["gs_step"] * (A / IDX["ytd"][0]) ** P["eps_s"]
    gout = D ** P["e_load"] * P["absorb"] ** YEARS[period]
    return dict(A=A, D=D, B=B, gs=gs, gout=gout, care=A ** P["k_care"], dev=A ** P["k_dev"],
                ot=A ** P["k_ot"])


IDX = {p: indices(T[p]) for p in T}
IDX["2025"] = (np.ones(N), np.ones(N), IDX["2025"][2], np.ones(N))
DRV = {p: drivers(p, IDX[p][0], IDX[p][1]) for p in T}

# ------------------------------------------------- CALIBRATION TO 2026 SO FAR
# Targets cover Jan-Nov 2026; sources and arithmetic are in flaw_stock_mc.py.
# [DATA->JUDGMENT] exploitation: 1.71x Jan-Aug (Google GTIG), ~2.35x Sep-Nov -> 1.88x.
# [DATA] disclosures: 107,061 CVEs in 11 months against 48,149 in 2025 -> 2.43x.
# [DATA] ITRC: 3,064 US data compromises Jan-Sep 2026 -> ~1.21x.
OBS = [("attack index", DRV["ytd"]["A"], 1.88, 0.20),
       ("discovery index", DRV["ytd"]["D"], 2.43, 0.20),
       ("breach volume", DRV["ytd"]["B"], 1.21, 0.10)]
logw = np.zeros(N)
for _, model, obs, sd in OBS:
    logw += -0.5 * ((np.log(model) - np.log(obs)) / sd) ** 2
W = np.exp(logw - logw.max())
W /= W.sum()
ESS = 1 / np.sum(W ** 2)


def wq(x, q):
    """Weighted quantile."""
    o = np.argsort(x)
    c = np.cumsum(W[o])
    return float(x[o][np.searchsorted(c, q / 100)])


def wm(x):
    return float(np.sum(W * x))


# ----------------------------------------------------------------- OUTCOMES
def individual(d):
    b, fc = s1.base, {}
    fc["breach_notice"] = 1 - (1 - b["breach_notice"]) ** d["B"]
    fc["card_fraud"] = np.clip(b["card_fraud"] * d["B"] ** P["e_f"], 0, .99)
    fc["account_takeover"] = np.clip(b["account_takeover"] * d["B"] ** P["e_f"] * d["gs"] ** 0.5, 0, .99)
    fc["scam_loss"] = np.clip(b["scam_loss"] * d["gs"] * d["B"] ** (0.5 * P["e_f"]), 0, .99)
    ev = s1.outage_events0 * d["gout"]
    fc["serious_outage"] = 1 - (1 - s1.outage_hit * s1.outage_conseq_share) ** ev
    fc["care_disrupted"] = np.clip(b["care_disrupted"] * d["care"], 0, .99)
    fc["home_device"] = np.clip(b["home_device_compromised"] * d["dev"], 0, .99)
    return fc


def sectors(period, d):
    S, out = s3.S, {}
    ratio = DRV["next"]["A"] / DRV["ytd"]["A"]
    for k in ("internet", "banking"):
        sec = S[k]
        c, a = sec["change"], sec["attack"]
        other = np.maximum(1 - c - a, 0)
        out[k] = s3.simulate([sec["lam0"] * c * d["gout"], sec["lam0"] * a * d["A"] ** P["theta"],
                              sec["lam0"] * other], sec)
    wmult = {"2025": 1.0, "ytd": P["water_y"],
             "next": P["water_y"] * P["water_geo"] * ratio ** P["k_water"]}[period]
    out["water"] = s3.simulate([S["water"]["lam0"] * wmult], S["water"])
    lam_p = {"2025": np.zeros(N), "ytd": S["power"]["lam1"] / ratio ** P["k_power"],
             "next": S["power"]["lam1"]}[period]
    out["power"] = s3.simulate([lam_p], S["power"])
    out["fuel"] = s3.simulate([S["fuel"]["lam0"] * d["ot"]], S["fuel"])
    # stage-4 cascade: internet and cloud events take payments down with them
    out["banking_total"] = 1 - (1 - out["banking"]["p"]) * (1 - out["internet"]["p"]) ** P["s_ib"]
    return out


IND = {p: individual(DRV[p]) for p in T}
SEC = {p: sectors(p, DRV[p]) for p in T}
for p in T:
    miss = np.ones(N)
    for k in ("scam_loss", "account_takeover", "serious_outage", "care_disrupted"):
        miss *= 1 - IND[p][k]
    IND[p]["harm_ex_utilities"] = 1 - miss
    for k in ("water", "power", "fuel"):
        miss *= 1 - SEC[p][k]["p"]
    IND[p]["any_serious_harm"] = 1 - miss

# ------------------------------------------------------------------- REPORT
PER = ("2025", "ytd", "next")
print(f"{N:,} draws, calibrated to 2026 observations. Effective sample size {ESS:,.0f}.\n")
print("Calibration fit (weighted median of the model vs what was observed):")
for name, model, obs, sd in OBS:
    print(f"  {name:16s} observed {obs:.2f}x   model {wq(model,50):.2f}x  ({wq(model,10):.2f}-{wq(model,90):.2f})")

hdr = f"  {'':40s}" + "".join(f"{LABEL[p]:>22s}" for p in PER)
print("\n=== AI drivers and the two indices (2025 = 1)\n" + hdr)


def row(label, f):
    print(f"  {label:40s}" + "".join(f"{f(p):>22s}" for p in PER))


rng_s = lambda x: f"{wq(x,50):.2f} ({wq(x,10):.2f}-{wq(x,90):.2f})"
pct_s = lambda x: f"{100*wq(x,50):.1f}% ({100*wq(x,10):.0f}-{100*wq(x,90):.0f})"
row("Attack index (exploit activity)", lambda p: rng_s(DRV[p]["A"]))
row("Discovery index (flaws found)", lambda p: rng_s(DRV[p]["D"]))
row("Attack chain automatable, open models", lambda p: pct_s(IDX[p][2]))
row("Cost per run, fixed capability", lambda p: "1" if p == "2025" else f"1/{wq(IDX[p][3],50):,.0f}")
row("Organisations breached", lambda p: rng_s(DRV[p]["B"]))
row("Major-outage rate", lambda p: rng_s(DRV[p]["gout"]))

print("\n=== Per US adult, per year\n" + hdr)
for k, name in (("any_serious_harm", "At least one serious harm"), ("serious_outage", "Serious outage"),
                ("card_fraud", "Fraudulent card charge"), ("account_takeover", "Account taken over"),
                ("scam_loss", "Loses money to a scam"), ("home_device", "Home device compromised"),
                ("care_disrupted", "Care disrupted"), ("breach_notice", "Receives a breach notice")):
    row(name, lambda p, k=k: pct_s(IND[p][k]))

print("\n=== Critical sectors, per US adult, per year\n" + hdr)
row("Internet down 4h+", lambda p: pct_s(SEC[p]["internet"]["p"]))
row("Banking down 4h+ (with cascade)", lambda p: pct_s(SEC[p]["banking_total"]))
for k in ("fuel", "water", "power"):
    row(f"{k.capitalize()} affected: 1 in", lambda p, k=k: "-" if wm(SEC[p][k]["p"]) == 0 else f"{1/wm(SEC[p][k]['p']):,.0f}")
row("P(internet event, 10%+ adults)", lambda p: f"{100*wm(SEC[p]['internet']['big']):.0f}%")
row("P(banking event, 10%+ adults)", lambda p: f"{100*wm(SEC[p]['banking']['big']):.0f}%")
row("P(water event, 100k+ people)", lambda p: f"{100*wm(SEC[p]['water']['big']):.0f}%")
row("P(power event, any)", lambda p: f"{100*wm(SEC[p]['power']['any']):.0f}%")
row("P(fuel event, 1M+ people)", lambda p: f"{100*wm(SEC[p]['fuel']['big']):.0f}%")


# ---- what each AI input is worth: change one input, hold the calibration weights
def alt(**change):
    ai = dict(AI)
    ai.update(change)
    A, D, s_a, _ = indices(T["next"], ai)
    d = drivers("next", A, D)
    f = individual(d)
    miss = np.ones(N)
    for k in ("scam_loss", "account_takeover", "serious_outage", "care_disrupted"):
        miss *= 1 - f[k]
    return wq(A, 50), wq(D, 50), 100 * wq(s_a, 50), 100 * wq(f["serious_outage"], 50), 100 * wq(1 - miss, 50)


print("\n=== What each AI input is worth in the year to Nov 2027 (medians)")
print(f"  {'scenario':46s} {'attack':>7s} {'discovery':>10s} {'automatable':>12s} {'serious outage':>15s} {'harm ex-utilities':>18s}")
CASES = [("central case", {}),
         ("open models: lag halves", dict(lag=AI["lag"] * 0.5)),
         ("open models: lag doubles", dict(lag=AI["lag"] * 2)),
         ("criminal tooling arrives with no delay", dict(adopt=np.zeros(N))),
         ("criminal tooling delayed 6 more months", dict(adopt=AI["adopt"] + 6)),
         ("frontier progress twice as fast", dict(pace=AI["pace"] * 2)),
         ("frontier progress half as fast", dict(pace=AI["pace"] * 0.5)),
         ("inference: 10x faster cost decline", dict(eff=AI["eff"] * 10)),
         ("inference: cost stops falling", dict(eff=np.ones(N))),
         ("chips: shortage eases", dict(hw=np.full(N, 0.7), ration=np.ones(N))),
         ("chips: shortage worsens", dict(hw=np.full(N, 2.0), ration=np.full(N, 0.6)))]
for name, ch in CASES:
    a, dsc, auto, so, harm = alt(**ch)
    print(f"  {name:46s} {a:6.2f}x {dsc:9.2f}x {auto:11.0f}% {so:14.1f}% {harm:17.1f}%")


def wspearman(a, b):
    idx = rng.choice(N, size=min(N, 60_000), p=W)       # resample by weight
    ra, rb = np.argsort(np.argsort(a[idx])), np.argsort(np.argsort(b[idx]))
    return float(np.corrcoef(ra, rb)[0, 1])


print("\n=== Which uncertain inputs drive next year's attack index (rank correlation)")
sens = sorted(((k, wspearman(v, DRV["next"]["A"])) for k, v in AI.items()), key=lambda t: -abs(t[1]))
for k, r in sens[:7]:
    print(f"  {k:12s} {r:+.2f}")
json.dump({p: {k: [wq(v, 10), wq(v, 50), wq(v, 90)] for k, v in IND[p].items()} for p in PER},
          open("timeline_results.json", "w"), indent=1)
