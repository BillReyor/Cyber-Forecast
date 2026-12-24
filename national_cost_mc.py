"""
Stage 11: what it costs the United States.

Total = what is spent on defence + what failures cost, per year, in current dollars, for
  2025, 2026 (annual rate, Jan-Nov), the year to Nov 2027, and the year to Nov 2028.

Method. Each line starts from a published 2025 figure (or a stated judgment where none exists) and
is moved forward by the driver in the recency-corrected coupled model that it depends on:
  DEFENCE
    D1 products and services bought     Gartner forecast x US share, plus a response to attack growth
    D2 in-house security staff          CyberSeek workforce x pay, less staff already inside D1
    D3 patching and change work         2025 estimate x (patch load index) ^ elasticity
    D4 insurance overhead               premiums less claims (claims are counted under failure)
    D5 federal, not already in D1/D2    part of the civilian and military cyber budgets
  FAILURE
    F1 households: fraud and scams      Fed SHED net loss x (scam + account-takeover rate) x loss per victim
    F2 card fraud borne by banks/shops  Nilson x fraud index
    F3 organisations: breaches, ransomware, extortion, recovery   2025 range x breach index ^ 0.7-1.0 x cost per breach
    F4 outages from failed changes and shared services            2025 range x outage index
    F5 knock-on cost of supply, care and utility incidents        2025 range x those harm rates
    F6 rare events                      self-spreading attacks, state flare-ups and crises, as simulated
Not counted: lost time and distress, theft of trade secrets and espionage, long-run loss of trust.
Every input is tagged [DATA], [DATA->JUDGMENT] or [JUDGMENT]; ranges are 10th-90th percentiles.
Run:  python3 national_cost_mc.py     (needs stage10_cache.npz from stage10_cache.py)
"""
import json, os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Zc = np.load(os.path.join(HERE, "stage10_cache.npz"))
W = Zc["W"].astype(float)
N = W.size
rng = np.random.default_rng(int(Zc["seed"]) + int(os.environ.get("S11", 12)))
Z90 = 1.2815515655
U = lambda lo, hi: rng.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu, sg = (np.log(p10) + np.log(p90)) / 2, (np.log(p90) - np.log(p10)) / (2 * Z90)
    return rng.lognormal(mu, sg, N)


def wq(x, q):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(W[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), N - 1)])


wm = lambda x: float(np.sum(W * x))
PER = ("2025", "ytd", "next", "after")
LABEL = {"2025": "2025", "ytd": "2026 (annual rate)", "next": "year to Nov 2027", "after": "year to Nov 2028"}
YRS = {"2025": 0.0, "ytd": 0.95, "next": 1.87, "after": 2.87}        # years from mid-2025 to the middle of each window
one = np.ones(N)
arr = lambda k: Zc[k].astype(float)
haz = lambda k: -np.log1p(-np.minimum(arr(k), 0.999))
drv = lambda p, k: one if p == "2025" else arr(f"{p}_{k}")            # indices are 1.0 in 2025 by construction

# ============================================================================ DEFENCE
# D1. [DATA] Gartner (3Q26): worldwide end-user security spending $217.7B in 2025, $247.5B in 2026,
#     $276.1B in 2027, $372.8B by 2030 (10.8% a year).
g28 = U(1.09, 1.12)
GW = {"2025": 217.7 * one, "ytd": 247.5 * one, "next": (247.5 + 11 * 276.1) / 12 * one, "after": (276.1 + 11 * 276.1 * g28) / 12}
S_US = U(0.38, 0.46)      # [DATA->JUDGMENT] US share: IDC put it at 42.7% (2018); market studies give about 40%
SCOPE = U(1.0, 1.25)      # [DATA] IDC's wider definition gives $310B for 2026 against Gartner's $247.5B
E_D = U(0.0, 0.15)        # [JUDGMENT] budgets move slowly: a doubling of attacks adds 0-11% beyond the forecast
surge = lambda p: one if p in ("2025", "ytd") else (arr(f"{p}_A") / arr("ytd_A")) ** E_D
# D2. [DATA] CyberSeek (June 2025): 1,251,007 people employed in the US cybersecurity workforce.
F_FTE = U(0.5, 0.85)      # [JUDGMENT] full-time-equivalent share (the count includes part-security roles)
PAY = U(150e3, 210e3)     # [DATA->JUDGMENT] loaded cost per person; median analyst pay is about $125k
O_VEND = U(0.20, 0.35)    # [JUDGMENT] share working for vendors and service firms, already paid through D1
G_LAB = U(1.03, 1.07)     # [JUDGMENT] pay and headcount growth per year
# D3. [JUDGMENT] testing and deploying fixes, and planned downtime to do it. Anchor: 2-3 million
#     operations staff spending 5-10% of their time on it at about $150k loaded = $15-45B.
PATCH0 = lognorm(12, 45)
E_P = U(0.3, 0.8)         # [JUDGMENT] automation absorbs part of the extra load
# D4. [DATA] NAIC: US cyber premiums $9.46B in 2025, loss ratio 53% (48.7% in 2024).
PREM0, LR = 9.46, U(0.45, 0.60)
G_PREM = U(1.03, 1.20)    # [JUDGMENT] premiums harden after a bad year
# D5. [DATA] federal civilian cyber $12.5B (FY26), $12.2B (FY27 request); military cyberspace
#     activities $15.1B (FY26), $20.5B (FY27 request). Most of what is bought is already in D1/D2.
FED = {"2025": 27.0 * one, "ytd": 27.6 * one, "next": 32.7 * one, "after": 32.7 * U(1.0, 1.1)}
R_FED = U(0.2, 0.5)       # [JUDGMENT] share not already counted (uniformed staff, operations, classified)

# ============================================================================ FAILURE
# F1. [DATA] Fed SHED 2025: non-card fraud took $100B, of which $56B was never recovered
#     (2024: $84B and $63B). Cross-checks: FBI IC3 $20.9B reported (+26%), FTC $15.9B reported (+25%).
F1_0 = lognorm(42, 75)
G_LOSS = U(1.00, 1.15)    # [DATA->JUDGMENT] loss per victim: FTC and FBI losses grew 8-9 points faster than reports
r_fraud = lambda p: (haz(f"{p}_scam") + haz(f"{p}_ato")) / (haz("2025_scam") + haz("2025_ato"))
# F2. [DATA] Nilson: card fraud losses $33.41B worldwide in 2024, 41.87% in the US = $14.0B.
F2_0 = 14.0 * U(0.9, 1.1)
E_F = U(0.2, 0.6)         # [JUDGMENT] same range as the model's fraud elasticity
# F3. organisations. No single measured total exists. [DATA->JUDGMENT] anchors for 2025:
#       insurers paid about $5B (53% of $9.46B) and insure perhaps 5-15% of losses  -> $33-100B
#       3,322 reported compromises (ITRC) x $10-11.5M US average (IBM)             -> $34-38B for
#         notified breaches alone, before ransomware recovery ($2.5M US mean, Sophos) and invoice fraud
#       White House CEA: $57-109B in 2016; the same share of today's economy        -> $94-180B
F3_0 = lognorm(50, 160)
G_SEV = U(1.03, 1.13)     # [DATA] cost per breach: IBM US +11-13% (2026), Sophos recovery +11% globally
E_B = U(0.7, 1.0)         # [JUDGMENT] extra breaches reach further down to smaller organisations, which lose less each
# F4. [JUDGMENT] outages caused by failed changes and by shared providers, borne by their customers.
#     Anchors: one faulty update in 2024 cost the Fortune 500 $5.4B; Splunk/Oxford put all downtime
#     at the 2,000 largest firms at $400B (2024) and $600B (2026) worldwide, which is self-reported
#     and includes attack downtime already in F3.
F4_0 = lognorm(8, 40)
G_DEP = U(1.00, 1.08)     # [JUDGMENT] growing dependence on always-on services, per year
# F5. [DATA->JUDGMENT] cost to customers and partners of incidents at suppliers, hospitals and
#     utilities (the victim's own cost is in F3). Anchors: about 2 large supply incidents in 2025;
#     car-dealer software 2024 ~$1B to dealers; the 2024 claims-clearing outage cost providers billions.
F5_0 = lognorm(1.5, 10)
r_sup = lambda p: (haz(f"{p}_supply") + haz(f"{p}_care") + haz(f"{p}_util")) / (haz("2025_supply") + haz("2025_care") + haz("2025_util"))
# F6. rare events, cost to the US per event. [DATA->JUDGMENT] NotPetya about $10B worldwide (2017),
#     WannaCry $4-8B; a flare-up is a campaign against utilities or hospitals; a crisis is sustained
#     disruption of power, payments or communications (insurers' grid scenarios run $240B-$1T).
C_WORM, C_FLARE, C_CRISIS = lognorm(2, 60), lognorm(1, 15), lognorm(30, 300)

GDP = {"2025": 30.78e3, "ytd": 32.6e3, "next": 34.3e3, "after": 36.0e3}  # [DATA] BEA: $30.78T in 2025, $33.0T rate in Q3 2026; [JUDGMENT] about 5% a year after
HOUSEHOLDS = 129.2e6                                                     # [DATA] ACS 2024

R = {}
for p in PER:
    y = YRS[p]
    d = dict(
        D1=GW[p] * S_US * SCOPE * surge(p),
        D2=1.251007e6 * F_FTE * PAY * (1 - O_VEND) / 1e9 * G_LAB ** y * surge(p),
        D3=PATCH0 * drv(p, "load") ** E_P * 1.04 ** y,
        D4=PREM0 * G_PREM ** y * (1 - LR),
        D5=FED[p] * R_FED,
        F1=F1_0 * r_fraud(p) * G_LOSS ** y,
        F2=F2_0 * drv(p, "Q") ** E_F,
        F3=F3_0 * drv(p, "Bx") ** E_B * G_SEV ** y,
        F4=F4_0 * drv(p, "gout") * G_DEP ** y,
        F5=F5_0 * r_sup(p),
    )
    if p in ("next", "after"):
        reg = arr(f"{p}_regime")
        d["F6"] = arr(f"{p}_worms") * C_WORM + (reg == 1) * C_FLARE + (reg == 2) * C_CRISIS
    else:
        d["F6"] = np.zeros(N)
    d["D"] = sum(d[k] for k in ("D1", "D2", "D3", "D4", "D5"))
    d["F"] = sum(d[k] for k in ("F1", "F2", "F3", "F4", "F5", "F6"))
    d["T"] = d["D"] + d["F"]
    R[p] = d

rng_s = lambda x: f"${wq(x,50):,.0f}B (${wq(x,10):,.0f}-{wq(x,90):,.0f}B)"
NAME = dict(D1="Products and services bought", D2="In-house security staff", D3="Patching and change work",
            D4="Insurance overhead", D5="Federal, not counted above", F1="Households: fraud and scams (net)",
            F2="Card fraud borne by banks and shops", F3="Organisations: breaches, ransomware, recovery",
            F4="Outages from failed changes", F5="Knock-on cost: supply, care, utilities", F6="Rare events (worms, state action)")
print(f"{N:,} draws, recency-corrected coupled forecast. All figures $ billions a year, current dollars.\n")
hdr = f"  {'':46s}" + "".join(f"{LABEL[p]:>22s}" for p in PER)
print("=== Bottom line (median and 10th-90th percentile)\n" + hdr)
for k, n_ in (("D", "Spent on defence"), ("F", "Cost of failure"), ("T", "Total")):
    print(f"  {n_:46s}" + "".join(f"{rng_s(R[p][k]):>22s}" for p in PER))
print(f"  {'Total as a share of the economy':46s}" + "".join(f"{100*wq(R[p]['T'],50)/GDP[p]:>21.1f}%" for p in PER))
print(f"  {'Total per household':46s}" + "".join(f"{'$%s' % format(round(wq(R[p]['T'],50)*1e9/HOUSEHOLDS, -1), ',.0f'):>22s}" for p in PER))
print(f"  {'Failure cost per $1 of defence':46s}" + "".join(f"{wq(R[p]['F']/R[p]['D'],50):>22.2f}" for p in PER))
print(f"  {'Chance failure costs more than defence':46s}" + "".join(f"{100*wm(R[p]['F']>R[p]['D']):>21.0f}%" for p in PER))
print(f"  {'Chance the total passes $1 trillion':46s}" + "".join(f"{100*wm(R[p]['T']>1000):>21.0f}%" for p in PER))

print("\n=== Line by line (means, so the lines add up)\n" + hdr)
for k in ("D1", "D2", "D3", "D4", "D5"):
    print(f"  {NAME[k]:46s}" + "".join(f"{wm(R[p][k]):>22,.0f}" for p in PER))
print(f"  {'  defence, total':46s}" + "".join(f"{wm(R[p]['D']):>22,.0f}" for p in PER))
for k in ("F1", "F2", "F3", "F4", "F5", "F6"):
    print(f"  {NAME[k]:46s}" + "".join(f"{wm(R[p][k]):>22,.0f}" for p in PER))
print(f"  {'  failure, total':46s}" + "".join(f"{wm(R[p]['F']):>22,.0f}" for p in PER))
print(f"  {'  total':46s}" + "".join(f"{wm(R[p]['T']):>22,.0f}" for p in PER))

two = R["next"]["T"] + R["after"]["T"]
base2 = 2 * R["2025"]["T"]
print("\n=== The two forecast years together (Nov 2026 - Nov 2028)")
print(f"  total                      {rng_s(two)}")
print(f"    defence                  {rng_s(R['next']['D'] + R['after']['D'])}")
print(f"    failure                  {rng_s(R['next']['F'] + R['after']['F'])}")
print(f"  above two years at the 2025 rate   {rng_s(two - base2)}")
grow = lambda k: R["after"][k] / R["2025"][k]
print(f"  growth 2025 -> year to Nov 2028:  defence x{wq(grow('D'),50):.2f} ({wq(grow('D'),10):.2f}-{wq(grow('D'),90):.2f}),  "
      f"failure x{wq(grow('F'),50):.2f} ({wq(grow('F'),10):.2f}-{wq(grow('F'),90):.2f}),  total x{wq(grow('T'),50):.2f}")
for k in ("D1", "D2", "D3", "F1", "F3", "F4"):
    print(f"    {NAME[k]:46s} x{wq(grow(k),50):.2f} ({wq(grow(k),10):.2f}-{wq(grow(k),90):.2f})")
print(f"  share of the rise in the total (2025 -> year to Nov 2028) that is failure cost: "
      f"{100*wm(R['after']['F']-R['2025']['F'])/wm(R['after']['T']-R['2025']['T']):.0f}%")
print(f"  households' fraud losses, year to Nov 2027: {rng_s(R['next']['F1'])}; per household ${wq(R['next']['F1'],50)*1e9/HOUSEHOLDS:,.0f} (2025: ${wq(R['2025']['F1'],50)*1e9/HOUSEHOLDS:,.0f})")

print("\n=== Checks")
print(f"  drivers (median index, 2025 = 1):  " + "   ".join(
    f"{n_} {wq(drv('ytd',k),50):.2f}/{wq(drv('next',k),50):.2f}/{wq(drv('after',k),50):.2f}" for k, n_ in (("Bx", "breaches"), ("gout", "outages"), ("load", "patch load"), ("A", "attack"))))
print(f"  fraud rate index (scam + takeover): {wq(r_fraud('ytd'),50):.2f}/{wq(r_fraud('next'),50):.2f}/{wq(r_fraud('after'),50):.2f};  "
      f"model's 2026 household loss {rng_s(R['ytd']['F1'])} vs 2025 {rng_s(R['2025']['F1'])} (reported losses grew 25-26% in 2025)")
print(f"  US products and services 2025: {rng_s(R['2025']['D1'])}  (Gartner worldwide $217.7B)")
print(f"  insured claims paid 2025 (~$5.0B) as a share of F3: {100*5.0/wq(R['2025']['F3'],50):.0f}% at the median")
print(f"  reported consumer losses 2025 (FBI $20.9B, FTC $15.9B) as a share of F1: {100*20.9/wq(R['2025']['F1'],50):.0f}% and {100*15.9/wq(R['2025']['F1'],50):.0f}%")

# what the answer is most sensitive to: rank correlation of the year-to-Nov-2027 total with each input
def rank(x):
    return np.argsort(np.argsort(x)).astype(float)
tr = rank(R["next"]["T"])
sens = []
for n_, v in (("organisations' 2025 loss (F3 base)", F3_0), ("breach index, year to Nov 2027", drv("next", "Bx")),
              ("staff: full-time share", F_FTE), ("staff: cost per person", PAY), ("patching 2025 cost", PATCH0),
              ("patch load index", drv("next", "load")), ("household 2025 loss (F1 base)", F1_0), ("fraud rate index", r_fraud("next")),
              ("US share of spending", S_US), ("scope of spending", SCOPE), ("outage 2025 cost", F4_0), ("rare events cost", R["next"]["F6"]),
              ("cost per breach growth", G_SEV)):
    sens.append((abs(np.corrcoef(tr, rank(v))[0, 1]), np.corrcoef(tr, rank(v))[0, 1], n_))
print("  what moves the year-to-Nov-2027 total most (rank correlation):")
for a_, c_, n_ in sorted(sens, reverse=True)[:8]:
    print(f"    {n_:38s} {c_:+.2f}")
lo_f3, hi_f3 = F3_0 < np.quantile(F3_0, 1 / 3), F3_0 > np.quantile(F3_0, 2 / 3)
wsub = lambda x, m: float(np.sum(W[m] * x[m]) / np.sum(W[m]))
print(f"  if organisations' losses are at the low / high end of the range: year-to-Nov-2027 total ${wsub(R['next']['T'], lo_f3):,.0f}B / ${wsub(R['next']['T'], hi_f3):,.0f}B (means)")

out = {"labels": LABEL, "gdp_assumed": GDP, "households": HOUSEHOLDS,
       "periods": {p: {k: dict(median=wq(v, 50), p10=wq(v, 10), p90=wq(v, 90), mean=wm(v)) for k, v in R[p].items()} for p in PER},
       "two_years": dict(median=wq(two, 50), p10=wq(two, 10), p90=wq(two, 90)), "names": NAME}
with open(os.path.join(HERE, "national_cost_results.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("\nwrote national_cost_results.json")
