"""
Stage 8: stocks of the things people need.

Earlier stages ask "is the service on?". This one asks what happens to goods and money that
sit in stock between a supplier and a person: blood, medical devices, medicines, food,
refrigerated stock, and pay.

For each chain, an event is a cyber incident at a supplier many people depend on:
  supplier outage (days)  vs  chain buffer (days of cover downstream)
  -> shortage window L = outage - buffer
  -> people served who need the thing during L are disrupted, unless they can switch supplier
  -> of those, the ones whose personal buffer is shorter than the wait are seriously harmed
Personal buffer: a share z has none (no spare medicine, no pantry, no savings); the rest
hold a cushion of about beta days.

Extra pieces:
  cold chain   attacks on refrigeration controls destroy the buffer itself (buffer = 0)
  timing       some attacks land when buffers are already thin (holiday, storm, shortage)
  everything   a residual for functions not on the list, sized from how often major
  else         incidents have been the first of their kind

Rates grow with stage 7's drivers. Draws are weighted by stage 7's calibration and by the
number of disruptive device-maker incidents seen in 2026.
Run:  python3 goods_stock_mc.py     (needs the stage 1-7 scripts alongside; takes about a minute)
"""
import contextlib
import io
import json
import os
import numpy as np

os.environ.setdefault("QUICK", "1")
with contextlib.redirect_stdout(io.StringIO()):
    import flaw_stock_mc as s7

s1, P5 = s7.s1, s7.P5
N, PER, LABEL = s7.N, s7.PER, s7.LABEL
ADULTS = s1.US_ADULTS
prm = np.random.default_rng(s1.SEED + 7)      # parameter draws
YTD_YEARS = 11.75 / 12                         # 1 Jan - 23 Dec 2026


def U(lo, hi):
    return prm.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return prm.lognormal(mu, sigma, N)


def chain(**k):
    base = dict(pop=1.0, sev=1.0, personal=False, hassle=np.zeros(N), z=np.zeros(N), beta=np.ones(N),
                bigL=0.0, big_raw=False)
    base.update(k)
    return base


# ------------------------------------------------------------------ INPUTS
# lam    major US incidents a year at the 2025 level
# reach  share of people served by the supplier hit: (median, log-sd, cap)
# dur    supplier outage in days: (median, log-sd)
# buf    days of cover downstream before the shortage is felt
# sub    share who can switch supplier or get a workaround at once
# nu     chance per day that a served person needs the thing
# z,beta personal buffer: share with none, and days of cushion for the rest
# hassle share of served people disrupted even when a workaround exists
# sev    depth of the shortfall (share of the need that goes unmet)
C = dict(
    blood=chain(
        # [DATA] OneBlood (Jul 2024) and New York Blood Center (Jan 2025): two regional suppliers
        #   in two years, none known before. [JUDGMENT] spread.
        lam=lognorm(0.3, 1.5),
        # [DATA] OneBlood serves 250-350 hospitals in four states; NYBC's regions hold ~75M people;
        #   the Red Cross collects ~40% of US blood (the cap).
        reach=(0.07, 0.7, 0.40),
        dur=(10, 0.5),                     # [DATA] OneBlood: 29 Jul to 8 Aug
        # [DATA] America's Blood Centers: 3+ days is normal, ~20% of centres had 1-2 days (Jan 2025).
        buf=U(1, 4),
        sub=U(0.3, 0.7),                   # [DATA->JUDGMENT] other centres shipped in; platelets 20-30% of normal
        # [DATA->JUDGMENT] more than 5% of hospital patients are transfused; per adult-year,
        #   transfusions plus operations that need blood on hand.
        nu=U(0.010, 0.025) / 365, big=0.03),
    devices=chain(
        lam=lognorm(0.3, 1.5),             # [DATA->JUDGMENT] one disruptive maker incident in late 2024, one in 2025
        reach=(0.15, 0.6, 0.50),           # [JUDGMENT] the maker's share of the procedure types it supplies
        dur=(14, 0.7),                     # [DATA] Boston Scientific 25 Aug to ~10 Sep 2026; Stryker much longer
        buf=lognorm(7, 21),                # [JUDGMENT] hospital shelf and consignment stock
        sub=U(0.4, 0.8),                   # [JUDGMENT] another maker's device can be used
        nu=U(0.008, 0.020) / 365, big=0.10, bigL=3.0),
    medicines=chain(
        # [DATA] Change Healthcare (Feb 2024), Ahold Delhaize pharmacies (Nov 2024), UNFI-run
        #   pharmacies (Jun 2025).
        lam=lognorm(0.4, 1.5),
        # [DATA] Change touched over 90% of 70,000 pharmacies; a regional chain is 1-3%.
        reach=(0.04, 1.4, 0.90),
        dur=(8, 0.7), buf=U(0, 1),
        # [DATA->JUDGMENT] UnitedHealth: only a small number could not get medicine at some price;
        #   pharmacists' groups: many went without. Workarounds were cash price or a few days' supply.
        sub=U(0.85, 0.98),
        nu=0.6 * U(8, 16) / 365,           # [JUDGMENT] ~6 in 10 adults on medication, 8-16 fill days a year
        personal=True, hassle=U(0.3, 0.7),  # [JUDGMENT] fills delayed or mis-priced despite workarounds
        z=U(0.10, 0.30), beta=U(3, 8),     # [JUDGMENT] refill at the last minute; days in hand otherwise
        big=0.10, bigL=1.0),
    food=chain(
        # [DATA] Ahold Delhaize USA (Nov 2024), UNFI (Jun 2025); earlier JBS (2021), Dole (2023).
        lam=lognorm(0.5, 2.0),
        # [DATA] UNFI: $30B+ of sales, ~3% of US grocery; largest chain ~25% (the cap).
        reach=(0.03, 1.0, 0.30),
        dur=(10, 0.5),                     # [DATA] UNFI: weeks of delays, sales loss equal to ~4.5 days
        buf=U(2, 5),                       # [DATA->JUDGMENT] shelves thinned within days
        sub=U(0.85, 0.96),                 # [DATA->JUDGMENT] another store nearby; ~6% live in low-access areas
        nu=np.full(N, 1.6 / 7),
        personal=True, hassle=np.ones(N),
        # [DATA] USDA 2024: 5.4% of households very low food security, 13.7% food insecure.
        z=U(0.054, 0.137), beta=U(7, 21),
        sev=0.3,                           # [DATA->JUDGMENT] shelves thin, not empty: UNFI lost ~20-30% of sales
        big=0.03, bigL=2.0),
    pay=chain(
        lam=lognorm(0.1, 0.6),             # [DATA->JUDGMENT] Kronos (Dec 2021), nothing comparable since
        reach=(0.03, 1.0, 0.17),           # [DATA] Kronos ~8M of ~160M workers; largest processor pays 1 in 6
        dur=(28, 0.5),                     # [DATA] Kronos: more than a month
        buf=np.zeros(N),
        sub=U(0.4, 0.8),                   # [DATA->JUDGMENT] employers paid estimates or paper cheques
        nu=np.full(N, 1 / 14),
        personal=True,
        # [DATA] Fed SHED 2025: 12% could not pay a $400 expense at all; 37% not from cash.
        z=U(0.12, 0.37), beta=U(20, 60),
        pop=0.62, big=0.03, bigL=7.0),
)
# Refrigeration controls. [DATA] Oct-Nov 2026: thousands of exposed controllers attacked in France,
#   grocery stores across Europe hit, set-points raised at the French blood service and an Estonian
#   supermarket; alarms caught each case before stock was lost. US agencies issued a joint warning.
#   Two-thirds of North American grocery stores use one maker's controllers.
#   reach = share of people whose main store is attacked (France: thousands of controllers in a month).
C["cold"] = chain(reach=(0.01, 1.3, 0.30), dur=(3, 0.5), buf=np.zeros(N), sub=C["food"]["sub"],
                  nu=C["food"]["nu"], personal=True, hassle=np.ones(N), z=C["food"]["z"],
                  beta=C["food"]["beta"], sev=0.4, big=0.025, big_raw=True)
CC = dict(
    l25=lognorm(0.005, 0.05),              # [JUDGMENT] campaigns a year reaching US sites, 2025
    lytd=lognorm(0.03, 0.4),               # [JUDGMENT] 2026: Europe hit, US disruptions under investigation
    lnext=lognorm(0.3, 3.0),               # [JUDGMENT] the wave reaches the US, as it did for water
    p_spoil=lognorm(0.005, 0.10),          # [DATA->JUDGMENT] share of attacked sites that lose stock; none so far
    q_blood=U(0.02, 0.15),                 # [JUDGMENT] chance a campaign spoils a blood supplier's stock
)
T = dict(
    # [DATA->JUDGMENT] attacks that land when buffers are thin: NYBC days after a shortage
    #   emergency, OneBlood with a hurricane, Kronos before Christmas.
    tau=U(0.2, 0.5), kappa=U(0.3, 0.7),
)
G = dict(
    dev_geo=lognorm(1, 6),                 # [JUDGMENT, then calibrated] state-linked targeting of device makers, 2026
    # [JUDGMENT, rough tally] share of major public-facing incidents in functions not on the list.
    phi=U(0.25, 0.50),
)
PSI = G["phi"] / (1 - G["phi"])
LISTED = ("blood", "devices", "medicines", "food", "cold", "pay")
NAME = dict(blood="Blood supply", devices="Medical devices", medicines="Medicines (pharmacy)",
            food="Food distribution", cold="Refrigerated stock", pay="Pay")


def growth(name, p):
    d = s7.D[p]
    if name in ("food", "pay"):
        return d["B"]                       # organisations breached
    g = d["care"]                           # health-sector disruption, as in stages 5 and 7
    if name == "devices" and p != "2025":
        g = g * G["dev_geo"] * (1.0 if p == "ytd" else P5["water_geo"])
    return g


def cold_rate(p):
    if p == "2025":
        return CC["l25"]
    if p == "ytd":
        return CC["lytd"]
    if p == "next":
        return CC["lnext"]
    return CC["lnext"] * P5["water_geo"] * (s7.D["after"]["Eleg"] / s7.D["next"]["Eleg"]) ** P5["k_water"]


KEYS = ("dis", "ser", "dis_nt", "ser_nt", "ser_nobuf", "ser_buf")


def sim(r, rate, c, zero_buf=False, dur=None, popfac=None):
    """Simulate one chain for one year. Returns per-draw probabilities for one adult."""
    n = r.poisson(np.maximum(rate, 0))
    idx = np.repeat(np.arange(N), n)
    m = idx.size
    med, sig, cap = c["reach"]
    reach = np.minimum(r.lognormal(np.log(med), sig, m), cap)
    dmed, dsig = dur or c["dur"]
    days = r.lognormal(np.log(dmed), dsig, m)
    buf = np.zeros(m) if zero_buf else c["buf"][idx] * r.lognormal(0, 0.3, m)
    stressed = r.random(m) < T["tau"][idx]
    kap = np.where(stressed, T["kappa"][idx], 1.0)
    pf = 1.0 if popfac is None else popfac[idx]
    out, logs = {}, {}
    for tag, k in (("", kap), ("_nt", 1.0)):
        L = np.maximum(days - buf * k, 0)
        s = 1 - np.minimum((1 - c["sub"][idx]) / k, 1.0)      # fewer alternatives when everyone is short
        base = reach * (1 - np.exp(-c["nu"][idx] * L)) * c["pop"] * pf
        tail = 1 - np.exp(-(L / 2) / c["beta"][idx]) if c["personal"] else 1.0
        fb = c["z"][idx] + (1 - c["z"][idx]) * tail if c["personal"] else 1.0
        logs["dis" + tag] = base * np.maximum(c["hassle"][idx], 1 - s)
        logs["ser" + tag] = base * (1 - s) * fb * c["sev"]
        if tag == "":
            logs["ser_nobuf"] = base * (1 - s) * c["sev"]
            logs["ser_buf"] = base * (1 - s) * tail * c["sev"]
            hit = (reach * (1.0 if c["big_raw"] else pf) >= c["big"]) & (L > c["bigL"])
            out["big"] = np.bincount(idx, weights=hit.astype(float), minlength=N) > 0
    for k, v in logs.items():
        out[k] = 1 - np.exp(np.bincount(idx, weights=np.log1p(-np.minimum(v, 0.999)), minlength=N))
    out["any"] = n > 0
    return out


def combine(a, b):
    out = {k: 1 - (1 - a[k]) * (1 - b[k]) for k in KEYS}
    out["any"], out["big"] = a["any"] | b["any"], a["big"] | b["big"]
    return out


def run(p, buf_mult=1.0, sub_gain=0.0, cold_mult=1.0):
    r = np.random.default_rng([s1.SEED, 8, PER.index(p)])   # same random stream for every scenario
    adj = lambda c: dict(c, buf=c["buf"] * buf_mult, sub=1 - (1 - c["sub"]) * (1 - sub_gain))
    out = {n_: sim(r, C[n_]["lam"] * growth(n_, p), adj(C[n_])) for n_ in ("blood", "devices", "medicines", "food", "pay")}
    cc = cold_rate(p) * cold_mult
    out["blood"] = combine(out["blood"], sim(r, cc * CC["q_blood"], adj(C["blood"]), zero_buf=True, dur=(5, 0.4)))
    out["cold"] = sim(r, cc, adj(C["cold"]), zero_buf=True, popfac=CC["p_spoil"])
    return out


def total(o, key, names=LISTED):
    miss = np.ones(N)
    for n_ in names:
        miss = miss * (1 - o[n_][key])
    return 1 - miss


def other(x):
    return 1 - (1 - x) ** PSI


# ------------------------------------------- WEIGHTS: stage 7, plus device-maker incidents in 2026
# [DATA] 2026: two device makers suffered significant operational disruption (Stryker in March,
#   Boston Scientific in August); other makers were hit without comparable disruption. No third
#   found to 23 Dec. Not counted: West Pharmaceutical (May; packaging and delivery parts, not
#   procedures) and UFP Technologies (February; short shipping delays).
lam_dev = C["devices"]["lam"] * growth("devices", "ytd") * YTD_YEARS
W = s7.W * lam_dev ** 2 * np.exp(-lam_dev)
W = W / W.sum()
ESS = 1 / np.sum(W ** 2)


def wm(x):
    return float(np.sum(W * x))


def wq(x, q):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(W[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), N - 1)])


RES = {p: run(p) for p in PER}

# ------------------------------------------------------------------- REPORT
pc = lambda x: f"{100 * wm(x):.0f}%"
odds = lambda x: "-" if wm(x) <= 0 else (f"{100 * wm(x):.1f}%" if wm(x) >= 0.005 else f"1 in {1 / wm(x):,.0f}")
hdr = f"  {'':40s}" + "".join(f"{LABEL[p]:>19s}" for p in PER)


def row(label, f_):
    print(f"  {label:40s}" + "".join(f"{f_(p):>19s}" for p in PER))


print(f"{N:,} draws. Effective sample size {ESS:,.0f}.")
print(f"Device-maker incidents with real disruption, 2026 so far: observed 2, model {wm(lam_dev):.1f}")
print("Major incidents expected in 2026 so far (model): " + ", ".join(
    f"{NAME[n_].split()[0].lower()} {wm(C[n_]['lam'] * growth(n_, 'ytd')) * YTD_YEARS:.1f}"
    for n_ in ("blood", "medicines", "food", "pay")) + f", cold chain {wm(cold_rate('ytd')) * YTD_YEARS:.2f}")

print("\n=== Chance of at least one major incident in the US in a year\n" + hdr)
for n_ in LISTED:
    row(NAME[n_], lambda p, n_=n_: pc(RES[p][n_]["any"]))
print("\n=== Chance of a LARGE incident (10M+ people's supplier short; 1,000+ stores attacked for refrigeration)\n" + hdr)
for n_ in LISTED:
    row(NAME[n_], lambda p, n_=n_: pc(RES[p][n_]["big"]))
row("Any of the six", lambda p: pc(np.any([RES[p][n_]["big"] for n_ in LISTED], axis=0)))

print("\n=== Per adult, per year: DISRUPTED (supplier short when you needed it)\n" + hdr)
for n_ in LISTED:
    row(NAME[n_], lambda p, n_=n_: odds(RES[p][n_]["dis"]))
row("Any of the six", lambda p: odds(total(RES[p], "dis")))
row("Everything else (not on the list)", lambda p: odds(other(total(RES[p], "dis"))))

print("\n=== Per adult, per year: SERIOUS (ran out, went without, or care delayed)\n" + hdr)
for n_ in LISTED:
    row(NAME[n_], lambda p, n_=n_: odds(RES[p][n_]["ser"]))
row("Any of the six", lambda p: odds(total(RES[p], "ser")))
row("Everything else (not on the list)", lambda p: odds(other(total(RES[p], "ser"))))

NONHEALTH = ("food", "cold", "pay")
HEAD = {}
for p in PER:
    old = s7.IND[p]["any_serious_harm"]
    lis, non = total(RES[p], "ser"), total(RES[p], "ser", NONHEALTH)
    HEAD[p] = dict(old=old, new=1 - (1 - old) * (1 - lis) * (1 - other(lis)),
                   low=1 - (1 - old) * (1 - non) * (1 - other(non)))
print("\n=== Headline: at least one serious harm per adult, per year\n" + hdr)
fmt = lambda x: f"{100 * wq(x, 50):.1f}% ({100 * wq(x, 10):.0f}-{100 * wq(x, 90):.0f})"
row("Stage 7", lambda p: fmt(HEAD[p]["old"]))
row("With supply chains and everything else", lambda p: fmt(HEAD[p]["new"]))
row("  same, health chains not double-counted", lambda p: fmt(HEAD[p]["low"]))
row("Points added (mean)", lambda p: f"{100 * wm(HEAD[p]['new'] - HEAD[p]['old']):.2f}")

nx = RES["next"]
print("\n=== Year to Nov 2027: who is hit (serious harm, per year)")
print(f"  {'':24s} {'average adult':>15s} {'no cushion':>12s} {'with cushion':>13s} {'ratio':>7s}")
for n_ in ("medicines", "food", "cold", "pay"):
    a, b, c_ = wm(nx[n_]["ser"]), wm(nx[n_]["ser_nobuf"]), wm(nx[n_]["ser_buf"])
    print(f"  {NAME[n_]:24s} {100*a:14.2f}% {100*b:11.2f}% {100*c_:12.2f}% {b/c_:6.1f}x")
PB = ("medicines", "food", "cold", "pay")
a, b, c_ = wm(total(nx, "ser", PB)), wm(total(nx, "ser_nobuf", PB)), wm(total(nx, "ser_buf", PB))
print(f"  {'Any of the four':24s} {100*a:14.2f}% {100*b:11.2f}% {100*c_:12.2f}% {b/c_:6.1f}x")

print("\n=== Year to Nov 2027: does attack timing matter? (serious harm, any of the six)")
print(f"  attacks land at random          {100 * wm(total(nx, 'ser_nt')):.2f}%")
print(f"  some land when buffers are thin {100 * wm(total(nx, 'ser')):.2f}%   "
      f"(x{wm(total(nx, 'ser')) / wm(total(nx, 'ser_nt')):.2f})")

print("\n=== Check against known incidents (adults disrupted per incident, millions, 2025 level)")
for n_, known in (("food", "UNFI supplied ~3% of US grocery sales; shelves thinned for 2-3 weeks"),
                  ("medicines", "Change: >90% of pharmacies changed process; most patients still served"),
                  ("pay", "Kronos: ~8M employees at affected employers"),
                  ("blood", "OneBlood: 250+ hospitals on shortage protocols for ~10 days")):
    per_event = wm(RES["2025"][n_]["dis"]) / wm(C[n_]["lam"]) * ADULTS / 1e6
    print(f"  {NAME[n_]:22s} model mean {per_event:6.2f}M    {known}")

print("\n=== Year to Nov 2027: what changes it (means)")
print(f"  {'scenario':46s} {'disrupted':>10s} {'serious':>9s} {'large event':>12s}")


def scen(label, o):
    big = np.any([o[n_]["big"] for n_ in LISTED], axis=0)
    print(f"  {label:46s} {100*wm(total(o,'dis')):9.2f}% {100*wm(total(o,'ser')):8.2f}% {100*wm(big):11.0f}%")


scen("central case", nx)
scen("chain buffers doubled", run("next", buf_mult=2.0))
scen("half of those with no alternative get one", run("next", sub_gain=0.5))
scen("both", run("next", buf_mult=2.0, sub_gain=0.5))
scen("refrigeration attacks never reach the US", run("next", cold_mult=0.0))
scen("refrigeration attacks three times as common", run("next", cold_mult=3.0))

json.dump(dict(
    ess=ESS,
    big={p: {n_: wm(RES[p][n_]["big"]) for n_ in LISTED} for p in PER},
    any={p: {n_: wm(RES[p][n_]["any"]) for n_ in LISTED} for p in PER},
    disrupted={p: {n_: wm(RES[p][n_]["dis"]) for n_ in LISTED} for p in PER},
    serious={p: {n_: wm(RES[p][n_]["ser"]) for n_ in LISTED} for p in PER},
    headline={p: {k: [wq(v, q) for q in (10, 50, 90)] for k, v in HEAD[p].items()} for p in PER},
), open("goods_stock_results.json", "w"), indent=1)
