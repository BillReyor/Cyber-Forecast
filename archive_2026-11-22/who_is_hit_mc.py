"""
Stage 10: who is hit.

Splits the recency-corrected forecast (stage 9 + recency check) three ways:
  1. by wealth    - family income band, and with / without a cash cushion
  2. by race and ethnicity (national)
  3. by town      - the 29 towns of Hartford County, Connecticut, and by race within the county

How the split works. The national model gives, per draw, a yearly chance of each kind of harm for
the average adult (scam, account takeover, serious outage, care, utilities, supply chains, state
action, self-spreading attack). A group differs from the average in three measured ways:
  cushion      share who could not cover a $400 emergency from cash (Fed SHED)
               -> supply-chain harm uses stage 8's own with/without-cushion results, chain by chain
               -> outage harm: people without a cushion turn an outage into a serious problem more often
  exposure     how often the group loses money to scams (Pew, Fed SHED)
  local facts  (towns only) transport insecurity and self-rated health from the DataHaven survey
Everything else (account takeover, utilities, state action, worms) is applied equally.
Differences by race are read from measured differences in cushions and scam losses. Race is not a
cause in the model and the two cuts (income, race) overlap, so they must not be multiplied.

Every input is tagged [DATA], [DATA->JUDGMENT] or [JUDGMENT]. Ranges are 10th-90th percentiles.
Run:  python3 who_is_hit_mc.py      (needs stage10_cache.npz from stage10_cache.py, and
                                      stage10/hartford_county_inputs.csv)
"""
import csv, json, os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
Zc = np.load(os.path.join(HERE, "stage10_cache.npz"))
W = Zc["W"].astype(float)
N = W.size
SEED = int(Zc["seed"])
rng = np.random.default_rng(SEED + int(os.environ.get("S10", 11)))
U = lambda lo, hi, size=None: rng.uniform(lo, hi, N if size is None else size)
ORD = {}


def wq(x, q):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(W[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), N - 1)])


wm = lambda x: float(np.sum(W * x))
pct = lambda x: f"{100*wq(x,50):.1f}% ({100*wq(x,10):.0f}-{100*wq(x,90):.0f})"
PER = ("2025", "next", "after")
LABEL = {"2025": "2025", "next": "year to Nov 2027", "after": "year to Nov 2028"}
CH = ("scam", "ato", "outage", "care", "util", "supply", "state", "worm")
haz = lambda p: -np.log1p(-np.minimum(np.asarray(p, dtype=float), 0.999))
LAM = {p: {c: haz(Zc[f"{p}_{c}"]) for c in CH} for p in PER}
HEAD = {p: Zc[f"{p}_head"].astype(float) for p in PER}

# stage-8 pieces: yearly hazard of serious supply harm, by chain, with and without a personal buffer
SUP = {}
for p in PER:
    d = {}
    for n_ in ("medicines", "food", "cold", "pay"):
        d[n_] = {k: haz(Zc[f"{p}_{n_}_{k}"]) for k in ("ser", "ser_nobuf", "ser_buf")}
    d["fixed"] = haz(Zc[f"{p}_blood_ser"]) + haz(Zc[f"{p}_devices_ser"])
    d["nat"] = d["fixed"] + sum(d[n_]["ser"] for n_ in ("medicines", "food", "cold", "pay"))
    SUP[p] = d
ZCH = dict(medicines=Zc["z_medicines"].astype(float), food=Zc["z_food"].astype(float),
           cold=Zc["z_food"].astype(float), pay=Zc["z_pay"].astype(float))

# ============================================================================ INPUTS
Z_US = 0.37     # [DATA] Fed SHED 2025: 63% would cover a $400 emergency from cash or equivalent

# ---- family income bands (Fed SHED 2025: <$25k, $25-50k, $50-100k, $100k+)
INC = ("Under $25,000", "$25,000-49,999", "$50,000-99,999", "$100,000 or more")
# [DATA] SHED 2025 tables by band, with the published all-adult figure last
T_RAINY = (21, 39, 55, 75, 55)      # has three months of expenses saved
T_BILLS = (34, 26, 13, 7, 16)       # did not pay all bills last month
T_EAT = (21, 14, 5, 1, 8)           # sometimes or often not enough to eat
T_UNBANK = (21, 8, 3, 1, 6)         # no bank account
# adult share in each band is not published with the tables. [DATA->JUDGMENT] shares close to the
#   Census income distribution; the check below shows they reproduce the four all-adult figures.
W_INC = np.array([0.15, 0.18, 0.30, 0.37])
# share without a $400 cash cushion by band: the $400 table is published by race, education and age
# but not by income, so map from the rainy-day table using the five published pairs
# (rainy-day %, $400-cash %): White, Black, Hispanic, Asian, all adults [DATA->JUDGMENT]
PAIRS = np.array([(61, 73), (38, 40), (43, 46), (68, 77), (55, 63)], dtype=float)
sl, ic = np.polyfit(PAIRS[:, 0], PAIRS[:, 1], 1)
z_inc0 = 1 - (ic + sl * np.array(T_RAINY[:4])) / 100
z_inc = np.clip(z_inc0[None, :] + U(-0.05, 0.05, (N, 4)), 0.03, 0.95)
z_inc *= (Z_US / (z_inc @ W_INC))[:, None]
food_inc = np.array(T_EAT[:4]) / T_EAT[4]
food_inc = np.tile(food_inc / (food_inc @ W_INC), (N, 1))
# scam losses by income. [DATA] Pew 2025: lost money to an online scam or attack 26% lower / 20%
#   middle / 15% upper income (21% all). [DATA] SHED 2025: non-card fraud 10% under $50k, 8%
#   $50-99k, 7% $100k+. Pew's three tiers are mapped onto four bands [JUDGMENT], and each draw
#   weights the two sources at random.
a_, b_ = U(0.3, 0.8), U(0.2, 0.6)
pew = np.stack([np.full(N, 26.0), 20 + 6 * a_, np.full(N, 20.0), 15 + 5 * b_], axis=1)
pew /= (pew @ W_INC)[:, None]
shed = np.array([10, 10, 8, 7.0])
shed = shed / (shed @ W_INC)
u_src = U(0, 1)[:, None]
S_inc = u_src * pew + (1 - u_src) * shed[None, :]
# how much more often people without a cushion lose money to scams: read off the income gradient
zbar = z_inc @ W_INC
cov = ((z_inc - zbar[:, None]) * (S_inc - 1) * W_INC).sum(1)
var = ((z_inc - zbar[:, None]) ** 2 * W_INC).sum(1)
slope = cov / var
RHO_S = 1 + np.clip(slope / (1 - slope * zbar), 0, 3)      # [DATA->JUDGMENT]

# ---- race and ethnicity (Fed SHED categories)
RACE = ("White", "Black", "Hispanic", "Asian", "Other or multiracial")
W_RACE = np.array([0.60, 0.12, 0.175, 0.062, 0.043])   # [DATA->JUDGMENT] adult shares, from ACS 2024
# [DATA] SHED 2025: would cover $400 from cash: White 73, Black 40, Hispanic 46, Asian 77
z_race = np.stack([np.full(N, 0.27), np.full(N, 0.60), np.full(N, 0.54), np.full(N, 0.23), U(0.35, 0.55)], axis=1)
z_race = np.clip(z_race + U(-0.02, 0.02, (N, 5)), 0.03, 0.95)
z_race *= (Z_US / (z_race @ W_RACE))[:, None]
# food: [DATA] SHED 2025 not enough to eat 5/15/13/2 (8 all); USDA 2024 food-insecure households
#   White 10.1%, Black 24.4%, Hispanic 20.2% (13.7% all); Asian and other [JUDGMENT]
f_shed = np.stack([np.full(N, 5 / 8), np.full(N, 15 / 8), np.full(N, 13 / 8), np.full(N, 2 / 8), U(0.9, 1.5)], axis=1)
f_usda = np.stack([np.full(N, 10.1 / 13.7), np.full(N, 24.4 / 13.7), np.full(N, 20.2 / 13.7), U(5, 8) / 13.7, U(0.9, 1.5)], axis=1)
v_src = U(0, 1)[:, None]
food_race = v_src * f_shed + (1 - v_src) * f_usda
food_race /= (food_race @ W_RACE)[:, None]
# scam losses by race. [DATA] Pew 2025: Black, Hispanic and Asian adults are more likely than White
#   adults to have lost money (no figures published in the article; 21% overall), and about 30% of
#   Black and Hispanic adults met three or more kinds of scam against 18% of White adults.
#   [DATA->JUDGMENT] ratios to White, bounded by what is consistent with the 21% total.
S_race = np.stack([np.ones(N), U(1.2, 1.7), U(1.2, 1.7), U(1.1, 1.6), U(1.0, 1.5)], axis=1)
S_race /= (S_race @ W_RACE)[:, None]

# ---- behaviour inputs shared by every cut
RHO_O = U(1.0, 2.5)    # [JUDGMENT] no cushion: an outage turns serious this many times as often
RHO_ALT = U(1.5, 3.0)  # [JUDGMENT] cannot travel: this many times as likely to have no alternative
#                         supplier (stage 8: removing alternatives roughly doubles serious harm)
R_HEALTH = U(1.5, 3.0) # [JUDGMENT] people not in very good health meet care disruption this much more

# ---- Hartford County towns
TOWNS, CT = [], None
with open(os.path.join(HERE, "stage10", "hartford_county_inputs.csv")) as fh:
    for r in csv.DictReader(fh):
        r = {k: (v if k == "town" else float(v)) for k, v in r.items()}
        if r["town"] == "Connecticut":
            CT = r
        else:
            TOWNS.append(r)
US = dict(pov=0.12, low=0.28, med=80734.0)   # [DATA] ACS 2024 5-year, United States
K_Z = U(0.85, 1.0)     # [JUDGMENT] Connecticut's no-cushion share relative to the US (richer state)
K_F = U(0.85, 1.05)    # [JUDGMENT] same for food hardship
K_M = U(0.85, 1.15)    # [JUDGMENT] US transport insecurity relative to Connecticut's
K_H = U(0.95, 1.10)    # [JUDGMENT] US share not in very good health relative to Connecticut's
ETA = U(0.3, 0.9)      # [JUDGMENT] how fast the cushion gap closes with town income, above 200% of poverty
V_Z = U(0, 1)          # weight on the survey estimate of the cushion share vs the income-structure one
# [DATA] water suppliers by town, Connecticut PURA list; MDC member towns from the MDC
MDC_MEMBER = ("Bloomfield", "East Hartford", "Hartford", "Newington", "Rocky Hill", "West Hartford", "Wethersfield", "Windsor")
MDC_PART = ("East Granby", "Farmington", "Glastonbury", "South Windsor", "Windsor Locks", "East Windsor", "Manchester")
WATER = {"Avon": "Avon Water (CT Water)", "Berlin": "Town of Berlin; Kensington and Worthington fire districts; New Britain",
         "Bloomfield": "MDC", "Bristol": "City of Bristol", "Burlington": "Bristol; CT Water; New Britain; wells",
         "Canton": "CT Water", "East Granby": "CT Water; Aquarion; MDC (part)", "East Hartford": "MDC",
         "East Windsor": "CT Water; MDC (part)", "Enfield": "CT Water; Hazardville Water",
         "Farmington": "New Britain; Valley Water; MDC (part); CT Water", "Glastonbury": "MDC (part); Manchester",
         "Granby": "Salmon Brook; Aquarion; wells", "Hartford": "MDC", "Hartland": "no public system (wells)",
         "Manchester": "Town of Manchester; CT Water", "Marlborough": "CT Water; wells", "New Britain": "City of New Britain",
         "Newington": "MDC; New Britain", "Plainville": "Valley Water; New Britain", "Rocky Hill": "MDC",
         "Simsbury": "Aquarion; Avon Water; Tariffville FD", "South Windsor": "MDC (part); Manchester; CT Water",
         "Southington": "Southington Water", "Suffield": "CT Water", "West Hartford": "MDC", "Wethersfield": "MDC",
         "Windsor": "MDC", "Windsor Locks": "CT Water; MDC (part)"}

# ============================================================================ MODEL
Z_HI_US = (z_inc[:, 2] * W_INC[2] + z_inc[:, 3] * W_INC[3]) / (W_INC[2] + W_INC[3])


def z_income_structure(pov, low, med):
    """No-cushion share from poverty, low-income and median income, scaled so the US gives 37%."""
    f_ = lambda pv, lw, md: pv * z_inc[:, 0] + (lw - pv) * z_inc[:, 1] + (1 - lw) * Z_HI_US * (US["med"] / md) ** ETA
    return np.clip(f_(pov, low, med) * Z_US / f_(US["pov"], US["low"], US["med"]), 0.03, 0.95)


def supply_mult(p, q_food, q_other, mu):
    """Relative supply hazard for people without (1) and with (0) a cushion. q = chance that someone
    without a cash cushion also has no buffer in that chain; mu = no-alternative multiplier."""
    s = SUP[p]
    none = s["fixed"].copy()
    cush = s["fixed"].copy()
    for n_ in ("medicines", "food", "cold", "pay"):
        q = q_food if n_ in ("food", "cold") else q_other[n_]
        m = 1.0 if n_ == "pay" else mu
        none = none + m * (q * s[n_]["ser_nobuf"] + (1 - q) * s[n_]["ser_buf"])
        cush = cush + m * s[n_]["ser_buf"]
    ok = s["nat"] > 0
    nat = np.where(ok, s["nat"], 1.0)
    return np.where(ok, none / nat, 1.0), np.where(ok, cush / nat, 1.0)


def cell(p, z, food_ratio, S, mu=1.0, care=1.0):
    """One group in one period. Returns chance of harm without / with a cushion and expected harms."""
    l = LAM[p]
    q_food = np.minimum(ZCH["food"] * food_ratio / z, 1.0)
    q_other = {n_: np.minimum(ZCH[n_] / Z_US, 1.0) for n_ in ("medicines", "pay")}
    m1, m0 = supply_mult(p, q_food, q_other, mu)
    sc = l["scam"] * S / (1 + (RHO_S - 1) * z)
    ou = l["outage"] / (1 + (RHO_O - 1) * Z_US)
    rest = l["ato"] + l["util"] + l["state"] + l["worm"] + l["care"] * care
    L1 = sc * RHO_S + ou * RHO_O + l["supply"] * m1 + rest
    L0 = sc + ou + l["supply"] * m0 + rest
    return dict(p1=1 - np.exp(-L1), p0=1 - np.exp(-L0), L1=L1, L0=L0, z=z)


def summarise(c):
    any_ = c["z"] * c["p1"] + (1 - c["z"]) * c["p0"]
    return dict(any=any_, nocush=c["p1"], cush=c["p0"], hit_nocush=c["z"] * c["p1"],
                exp=c["z"] * c["L1"] + (1 - c["z"]) * c["L0"], z=c["z"],
                two=c["z"] * (1 - np.exp(-c["L1"]) * (1 + c["L1"])) + (1 - c["z"]) * (1 - np.exp(-c["L0"]) * (1 + c["L0"])))


def mix(cells, w):
    """Population-weighted mix of group summaries (w: weights, fixed or per draw)."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum(0)
    keys = cells[0].keys()
    return {k: sum(w[i] * cells[i][k] for i in range(len(cells))) for k in keys}


OUT = {"periods": LABEL, "national": {}, "income": {}, "race": {}, "towns": {}, "county": {}, "checks": {}}
res = lambda s: {k: [round(100 * wq(v, q), 2) for q in (50, 10, 90)] for k, v in s.items() if k != "exp"} | {"exp": [round(wq(s["exp"], q), 3) for q in (50, 10, 90)]}

print(f"{N:,} draws, recency-corrected coupled forecast.\n")
print("Check: supply harm splits cleanly into with- and without-buffer parts")
for p in PER:
    s = SUP[p]
    rebuilt = s["fixed"] + sum(ZCH[n_] * s[n_]["ser_nobuf"] + (1 - ZCH[n_]) * s[n_]["ser_buf"] for n_ in ("medicines", "food", "cold", "pay"))
    print(f"  {LABEL[p]:18s} rebuilt / model supply hazard: {wm(rebuilt)/wm(s['nat']):.4f}")
print("\nCheck: assumed adult shares by income band (" + ", ".join(f"{100*w_:.0f}%" for w_ in W_INC) + ") against the published all-adult figures")
for nm, t_ in (("three months saved", T_RAINY), ("bills unpaid", T_BILLS), ("not enough to eat", T_EAT), ("no bank account", T_UNBANK)):
    print(f"  {nm:20s} rebuilt {float(np.array(t_[:4]) @ W_INC):.1f}%   published {t_[4]}%")
print("Share without a $400 cash cushion by band (mapped from the rainy-day table): "
      + ", ".join(f"{100*np.median(z_inc[:, i]):.0f}%" for i in range(4)))
print(f"Scam-loss multiplier for adults without a cushion (from the income gradient): {wq(RHO_S,50):.2f} ({wq(RHO_S,10):.2f}-{wq(RHO_S,90):.2f})")

# ---------------------------------------------------------------- national, income, race
for p in PER:
    nat = summarise(cell(p, np.full(N, Z_US), np.ones(N), np.ones(N)))
    OUT["national"][p] = res(nat) | {"model_headline": [round(100 * wq(HEAD[p], q), 2) for q in (50, 10, 90)]}
    inc = [summarise(cell(p, z_inc[:, i], food_inc[:, i], S_inc[:, i])) for i in range(4)]
    rac = [summarise(cell(p, z_race[:, i], food_race[:, i], S_race[:, i])) for i in range(5)]
    OUT["income"][p] = {INC[i]: res(inc[i]) for i in range(4)}
    OUT["race"][p] = {RACE[i]: res(rac[i]) for i in range(5)}
    mi, mr = mix(inc, W_INC), mix(rac, W_RACE)
    OUT["checks"][p] = dict(model_head=wq(HEAD[p], 50), one_population=wq(nat["any"], 50), income_mix=wq(mi["any"], 50), race_mix=wq(mr["any"], 50),
                            two_model=wm(1 - np.exp(-sum(LAM[p][c] for c in CH)) * (1 + sum(LAM[p][c] for c in CH))), two_groups=wm(nat["two"]),
                            hit_nocush=[wq(nat["hit_nocush"], q) for q in (50, 10, 90)],
                            exp_model=wm(sum(LAM[p][c] for c in CH)), exp_income=wm(mi["exp"]), exp_race=wm(mr["exp"]))
    if p == "next":
        NAT, INCR, RACR = nat, inc, rac
    if p == "2025":
        NAT25, INC25, RAC25 = nat, inc, rac
    if p == "after":
        NAT28, INC28, RAC28 = nat, inc, rac

print("\nCheck: do the groups add back to the national figure?")
print(f"  {'':18s} {'model headline':>15s} {'two kinds of adult':>19s} {'income bands':>13s} {'race groups':>12s}   expected harms per adult: model / income / race")
for p in PER:
    c = OUT["checks"][p]
    print(f"  {LABEL[p]:18s} {100*c['model_head']:14.1f}% {100*c['one_population']:18.1f}% {100*c['income_mix']:12.1f}% {100*c['race_mix']:11.1f}%   "
          f"{c['exp_model']:.3f} / {c['exp_income']:.3f} / {c['exp_race']:.3f}")
print("  (medians. The headline treats everyone as average; letting harm concentrate on people without a cushion\n"
      "   leaves slightly fewer people hit at least once and more hit twice)")
US_ADULTS = 261.4e6     # [DATA] ACS 2024
print("\n=== National: adults hit by a serious harm who have no cash cushion to absorb it")
for p in PER:
    c = OUT["checks"][p]
    print(f"  {LABEL[p]:18s} {100*c['hit_nocush'][0]:.1f}% of adults ({100*c['hit_nocush'][1]:.0f}-{100*c['hit_nocush'][2]:.0f}) = {US_ADULTS*c['hit_nocush'][0]/1e6:.0f} million "
          f"({US_ADULTS*c['hit_nocush'][1]/1e6:.0f}-{US_ADULTS*c['hit_nocush'][2]/1e6:.0f});   hit twice or more, all adults: {100*c['two_groups']:.1f}% (if everyone were average: {100*c['two_model']:.1f}%)")


def table(title, names, cur, base, late, weights=None):
    print(f"\n=== {title}")
    print(f"  {'':24s} {'no cushion':>10s} {'any serious harm: 2025':>23s} {'year to Nov 2027':>18s} {'year to Nov 2028':>18s} {'no cushion and hit, 2027':>25s} {'harms per adult':>16s}")
    for i, n_ in enumerate(names):
        print(f"  {n_:24s} {100*wq(cur[i]['z'],50):9.0f}% {pct(base[i]['any']):>23s} {pct(cur[i]['any']):>18s} {pct(late[i]['any']):>18s} {pct(cur[i]['hit_nocush']):>25s} {wq(cur[i]['exp'],50):16.2f}")


table("By family income (national)", INC, INCR, INC25, INC28)
table("By race and ethnicity (national)", RACE, RACR, RAC25, RAC28)
print("\n=== With and without a cash cushion (national, year to Nov 2027)")
print(f"  no cushion (37% of adults):   {pct(NAT['nocush'])}    2025: {pct(NAT25['nocush'])}    year to Nov 2028: {pct(NAT28['nocush'])}")
print(f"  with a cushion (63%):         {pct(NAT['cush'])}    2025: {pct(NAT25['cush'])}    year to Nov 2028: {pct(NAT28['cush'])}")
cN = cell("next", np.full(N, Z_US), np.ones(N), np.ones(N))
print(f"  expected harms per year, no cushion vs cushion: {wq(cN['L1'],50):.2f} vs {wq(cN['L0'],50):.2f} (x{wq(cN['L1']/cN['L0'],50):.2f}); "
      f"hit twice or more: {100*wm(1-np.exp(-cN['L1'])*(1+cN['L1'])):.0f}% vs {100*wm(1-np.exp(-cN['L0'])*(1+cN['L0'])):.0f}%")
r_hi_lo = INCR[0]["any"] / INCR[3]["any"]
r_b = INCR[0]["hit_nocush"] / INCR[3]["hit_nocush"]
print(f"  lowest vs highest income band, year to Nov 2027: any harm x{wq(r_hi_lo,50):.2f} ({wq(r_hi_lo,10):.2f}-{wq(r_hi_lo,90):.2f}); "
      f"hit with no cushion x{wq(r_b,50):.1f} ({wq(r_b,10):.1f}-{wq(r_b,90):.1f})")
for i, n_ in ((1, "Black"), (2, "Hispanic"), (3, "Asian")):
    ra, rb = RACR[i]["any"] / RACR[0]["any"], RACR[i]["hit_nocush"] / RACR[0]["hit_nocush"]
    print(f"  {n_} vs White adults: any harm x{wq(ra,50):.2f} ({wq(ra,10):.2f}-{wq(ra,90):.2f}); hit with no cushion x{wq(rb,50):.1f} ({wq(rb,10):.1f}-{wq(rb,90):.1f})")
gap25 = INC25[0]["any"] - INC25[3]["any"]
gap27 = INCR[0]["any"] - INCR[3]["any"]
gap28 = INC28[0]["any"] - INC28[3]["any"]
print(f"  gap between lowest and highest income band (points): 2025 {100*wq(gap25,50):.1f}, 2027 {100*wq(gap27,50):.1f}, 2028 {100*wq(gap28,50):.1f}")
OUT["gap_points"] = {"2025": 100 * wq(gap25, 50), "next": 100 * wq(gap27, 50), "after": 100 * wq(gap28, 50)}

# where the extra harm for people without a cushion comes from (year to Nov 2027, means)
l = LAM["next"]
q_o = {n_: np.minimum(ZCH[n_] / Z_US, 1.0) for n_ in ("medicines", "pay")}
m1, m0 = supply_mult("next", np.minimum(ZCH["food"] / Z_US, 1.0), q_o, 1.0)
parts = dict(scams=(l["scam"] * RHO_S / (1 + (RHO_S - 1) * Z_US), l["scam"] / (1 + (RHO_S - 1) * Z_US)),
             outages=(l["outage"] * RHO_O / (1 + (RHO_O - 1) * Z_US), l["outage"] / (1 + (RHO_O - 1) * Z_US)),
             supply=(l["supply"] * m1, l["supply"] * m0))
print("\n=== Where the gap comes from (yearly chance, year to Nov 2027; no cushion vs cushion)")
for k, (a1, a0) in parts.items():
    print(f"  {k:10s} {100*wm(1-np.exp(-a1)):5.1f}% vs {100*wm(1-np.exp(-a0)):5.1f}%   (x{wm(a1)/wm(a0):.2f})")
print(f"  {'the rest':10s} {100*wm(1-np.exp(-(l['ato']+l['util']+l['state']+l['worm']+l['care']))):5.1f}% for both (account takeover, care, utilities, state action, worms)")
OUT["gap_parts"] = {k: [100 * wm(1 - np.exp(-a1)), 100 * wm(1 - np.exp(-a0))] for k, (a1, a0) in parts.items()}

# ---------------------------------------------------------------- Hartford County
noise = lambda pr, n: np.clip(pr + rng.normal(0, np.sqrt(max(pr * (1 - pr), 1e-4) / max(n, 20) * 1.5), N), 0.01, 0.95)
z_ct = Z_US * K_Z
RT = ("white", "black", "latino", "other")
z_nat_rt = np.stack([z_race[:, 0], z_race[:, 1], z_race[:, 2], 0.5 * z_race[:, 3] + 0.5 * z_race[:, 4]], axis=1)
S_pred = lambda z: (1 + (RHO_S - 1) * z) / (1 + (RHO_S - 1) * Z_US)
e_race5 = S_race / np.stack([S_pred(z_race[:, i]) for i in range(5)], axis=1)     # scam losses beyond what cushions explain
e_rt = np.stack([e_race5[:, 0], e_race5[:, 1], e_race5[:, 2], 0.5 * e_race5[:, 3] + 0.5 * e_race5[:, 4]], axis=1)
logit = lambda x: np.log(x / (1 - x))
expit = lambda x: 1 / (1 + np.exp(-x))
adults_tot = sum(t["adults"] for t in TOWNS)
TR = {p: [] for p in PER}                       # town results
RC = {p: {r: dict(num_any=0.0, num_b=0.0, num_z=0.0, den=0.0) for r in RT} for p in PER}
CTY = {p: dict(any=0.0, b=0.0, z=0.0, p1z=0.0, p0=0.0, exp=0.0, two=0.0) for p in PER}
ZS, ZI, rows = [], [], []
for t in TOWNS:
    pov, low = t["poverty"] / t["poverty_known"], t["low_income"] / t["poverty_known"]
    z_s = np.clip(z_ct * noise(t["q44"], t["n44"]) / CT["q44"], 0.03, 0.95)
    z_i = z_income_structure(pov, low, t["median_income"])
    z_t = V_Z * z_s + (1 - V_Z) * z_i
    ZS.append(np.median(z_s)); ZI.append(np.median(z_i))
    food_t = noise(t["q62"], t["n62"]) / CT["q62"] * K_F
    m_t = noise(t["q65"], t["n65"])
    m_us = CT["q65"] * K_M
    h_t = noise(1 - t["q19"], t["n19"])
    h_us = (1 - CT["q19"]) * K_H
    care_t = (1 + (R_HEALTH - 1) * h_t) / (1 + (R_HEALTH - 1) * h_us)
    sh = np.array([t[r] for r in RT]) / t["pop"]
    # race-by-town cushion shares: national pattern, shifted so the town's own average is matched
    lo_, hi_ = np.full(N, -6.0), np.full(N, 6.0)
    for _ in range(40):
        mid = (lo_ + hi_) / 2
        f_ = (expit(logit(z_nat_rt) + mid[:, None]) * sh).sum(1) - z_t
        lo_ = np.where(f_ < 0, mid, lo_)
        hi_ = np.where(f_ >= 0, mid, hi_)
    z_rt = np.clip(expit(logit(z_nat_rt) + ((lo_ + hi_) / 2)[:, None]), 0.02, 0.97)
    for p in PER:
        cells = []
        for j in range(4):
            rel = z_rt[:, j] / z_t
            mu = (1 + (RHO_ALT - 1) * np.clip(m_t * rel, 0, 0.9)) / (1 + (RHO_ALT - 1) * m_us)
            S = S_pred(z_rt[:, j]) * e_rt[:, j]
            c = summarise(cell(p, z_rt[:, j], np.clip(food_t * rel, 0.05, 20), S, mu, care_t))
            cells.append(c)
            RC[p][RT[j]]["num_any"] += c["any"] * t["adults"] * sh[j]
            RC[p][RT[j]]["num_b"] += c["hit_nocush"] * t["adults"] * sh[j]
            RC[p][RT[j]]["num_z"] += c["z"] * t["adults"] * sh[j]
            RC[p][RT[j]]["den"] += t["adults"] * sh[j]
        tw = mix(cells, sh)
        tw["p0w"] = sum(sh[j] * (1 - cells[j]["z"]) * cells[j]["cush"] for j in range(4))
        tw = {k: tw[k].astype(np.float32) for k in ("any", "hit_nocush", "z", "exp", "two", "p0w")}
        TR[p].append(tw)
        for k in ("any", "exp", "two"):
            CTY[p][k] += tw[k] * t["adults"] / adults_tot
        CTY[p]["b"] += tw["hit_nocush"] * t["adults"] / adults_tot
        CTY[p]["z"] += tw["z"] * t["adults"] / adults_tot
        CTY[p]["p0"] += tw["p0w"] * t["adults"] / adults_tot
    rows.append(dict(town=t["town"], adults=int(t["adults"]), median_household_income=int(t["median_income"]),
                     low_income_rate=round(low, 3), share_white=round(sh[0], 3), share_black=round(sh[1], 3),
                     share_latino=round(sh[2], 3), share_other=round(sh[3], 3),
                     no_cushion_survey=round(float(np.median(z_s)), 3), no_cushion_income=round(float(np.median(z_i)), 3),
                     transport_insecure=round(t["q65"], 3), not_very_good_health=round(1 - t["q19"], 3),
                     no_vehicle_households=round(1 - t["hh_vehicle"] / t["households"], 3),
                     water=WATER[t["town"]], mdc="member" if t["town"] in MDC_MEMBER else "part" if t["town"] in MDC_PART else "no"))

print(f"\nCheck: two independent estimates of each town's no-cushion share (survey vs income structure): "
      f"correlation {np.corrcoef(ZS, ZI)[0,1]:.2f}, mean gap {100*np.mean(np.abs(np.array(ZS)-np.array(ZI))):.1f} points")

print(f"\n=== Hartford County, Connecticut: {adults_tot:,.0f} adults in 29 towns")
print(f"  {'':22s} {'2025':>16s} {'year to Nov 2027':>18s} {'year to Nov 2028':>18s}")
print(f"  {'United States':22s} {pct(NAT25['any']):>16s} {pct(NAT['any']):>18s} {pct(NAT28['any']):>18s}")
print(f"  {'Hartford County':22s} {pct(CTY['2025']['any']):>16s} {pct(CTY['next']['any']):>18s} {pct(CTY['after']['any']):>18s}")
cn = CTY["next"]
print(f"  adults with at least one serious harm, year to Nov 2027: {adults_tot*wq(cn['any'],50):,.0f} "
      f"({adults_tot*wq(cn['any'],10):,.0f}-{adults_tot*wq(cn['any'],90):,.0f}); 2025: {adults_tot*wq(CTY['2025']['any'],50):,.0f}")
print(f"  adults without a cushion: {100*wq(cn['z'],50):.0f}% ({adults_tot*wq(cn['z'],50):,.0f}); of all adults, hit with no cushion: "
      f"{pct(cn['b'])} = {adults_tot*wq(cn['b'],50):,.0f} people (2025: {adults_tot*wq(CTY['2025']['b'],50):,.0f})")
print(f"  chance for an adult without a cushion {pct(cn['b']/cn['z'])}; with one {pct(cn['p0']/(1-cn['z']))}")
OUT["county"] = {p: dict(any=[round(100 * wq(CTY[p]["any"], q), 2) for q in (50, 10, 90)],
                         hit_nocush=[round(100 * wq(CTY[p]["b"], q), 2) for q in (50, 10, 90)],
                         no_cushion_share=round(100 * wq(CTY[p]["z"], 50), 1),
                         adults_hit=[round(adults_tot * wq(CTY[p]["any"], q)) for q in (50, 10, 90)],
                         adults_hit_nocush=[round(adults_tot * wq(CTY[p]["b"], q)) for q in (50, 10, 90)],
                         nocush_rate=round(100 * wq(CTY[p]["b"] / CTY[p]["z"], 50), 1),
                         cush_rate=round(100 * wq(CTY[p]["p0"] / (1 - CTY[p]["z"]), 50), 1)) for p in PER}
OUT["county"]["adults"] = adults_tot

print(f"\n  {'town':15s} {'adults':>7s} {'no cushion':>10s} {'any harm 2025':>14s} {'year to Nov 2027':>18s} {'2028':>7s} {'hit, no cushion':>16s} {'adults hit':>11s} {'of them no cushion':>19s}")
order = np.argsort([-wq(TR["next"][i]["any"], 50) for i in range(len(TOWNS))])
for i in order:
    t, a, b25, a28 = TOWNS[i], TR["next"][i], TR["2025"][i], TR["after"][i]
    rows[i].update(no_cushion_share=round(wq(a["z"], 50), 3), any_harm_2025=round(wq(b25["any"], 50), 3),
                   any_harm_2027=round(wq(a["any"], 50), 3), any_harm_2027_low=round(wq(a["any"], 10), 3),
                   any_harm_2027_high=round(wq(a["any"], 90), 3), any_harm_2028=round(wq(a28["any"], 50), 3),
                   hit_no_cushion_2027=round(wq(a["hit_nocush"], 50), 3), hit_no_cushion_2027_low=round(wq(a["hit_nocush"], 10), 3),
                   hit_no_cushion_2027_high=round(wq(a["hit_nocush"], 90), 3), hit_no_cushion_2025=round(wq(b25["hit_nocush"], 50), 3),
                   harms_per_adult_2027=round(wq(a["exp"], 50), 3), hit_twice_2027=round(wq(a["two"], 50), 3),
                   adults_hit_2027=int(round(t["adults"] * wq(a["any"], 50))),
                   adults_hit_no_cushion_2027=int(round(t["adults"] * wq(a["hit_nocush"], 50))))
    print(f"  {t['town']:15s} {t['adults']:7,.0f} {100*wq(a['z'],50):9.0f}% {100*wq(b25['any'],50):13.1f}% {pct(a['any']):>18s} {100*wq(a28['any'],50):6.1f}% "
          f"{pct(a['hit_nocush']):>16s} {t['adults']*wq(a['any'],50):11,.0f} {t['adults']*wq(a['hit_nocush'],50):19,.0f}")
OUT["towns"] = {rows[i]["town"]: rows[i] for i in order}
top, bot = order[0], order[-1]
r_tb = TR["next"][top]["any"] / TR["next"][bot]["any"]
r_tb_b = TR["next"][top]["hit_nocush"] / TR["next"][bot]["hit_nocush"]
print(f"\n  highest vs lowest town ({TOWNS[top]['town']} vs {TOWNS[bot]['town']}): any harm x{wq(r_tb,50):.2f} ({wq(r_tb,10):.2f}-{wq(r_tb,90):.2f}); "
      f"hit with no cushion x{wq(r_tb_b,50):.1f} ({wq(r_tb_b,10):.1f}-{wq(r_tb_b,90):.1f})")
top3 = [TOWNS[i]["town"] for i in order[:3]]
a3 = sum(TOWNS[i]["adults"] for i in order[:3])
b3 = sum(TOWNS[i]["adults"] * wq(TR["next"][i]["hit_nocush"], 50) for i in order[:3])
ball = sum(TOWNS[i]["adults"] * wq(TR["next"][i]["hit_nocush"], 50) for i in range(len(TOWNS)))
print(f"  {', '.join(top3)}: {100*a3/adults_tot:.0f}% of the county's adults, {100*b3/ball:.0f}% of adults hit with no cushion")
OUT["county"]["top3"] = dict(towns=top3, adult_share=100 * a3 / adults_tot, share_of_hit_nocush=100 * b3 / ball)

print("\n=== Hartford County by race and ethnicity (modelled from town data; year to Nov 2027)")
NAME = dict(white="White", black="Black", latino="Latino", other="Asian, other, multiracial")
print(f"  {'':28s} {'adults':>8s} {'no cushion':>10s} {'any harm 2025':>14s} {'year to Nov 2027':>18s} {'hit, no cushion':>16s} {'live in ' + ', '.join(top3):>40s}")
OUT["county_race"] = {}
for r in RT:
    d, d25 = RC["next"][r], RC["2025"][r]
    live = sum(TOWNS[i][r] for i in order[:3]) / sum(t[r] for t in TOWNS)
    OUT["county_race"][NAME[r]] = dict(adults=round(d["den"]), no_cushion=round(100 * wq(d["num_z"] / d["den"], 50), 1),
                                       any_2025=round(100 * wq(d25["num_any"] / d25["den"], 50), 1),
                                       any_2027=[round(100 * wq(d["num_any"] / d["den"], q), 1) for q in (50, 10, 90)],
                                       hit_nocush_2027=[round(100 * wq(d["num_b"] / d["den"], q), 1) for q in (50, 10, 90)],
                                       share_in_top3=round(100 * live, 1))
    print(f"  {NAME[r]:28s} {d['den']:8,.0f} {100*wq(d['num_z']/d['den'],50):9.0f}% {100*wq(d25['num_any']/d25['den'],50):13.1f}% "
          f"{pct(d['num_any']/d['den']):>18s} {pct(d['num_b']/d['den']):>16s} {100*live:39.0f}%")
for r in ("black", "latino"):
    ra = (RC["next"][r]["num_b"] / RC["next"][r]["den"]) / (RC["next"]["white"]["num_b"] / RC["next"]["white"]["den"])
    print(f"  {NAME[r]} vs White residents, hit with no cushion: x{wq(ra,50):.1f} ({wq(ra,10):.1f}-{wq(ra,90):.1f})")

mdc_adults = sum(t["adults"] for t in TOWNS if t["town"] in MDC_MEMBER)
pop_tot = sum(t["pop"] for t in TOWNS)
print(f"\n=== Shared systems")
print(f"  MDC member towns hold {100*mdc_adults/adults_tot:.0f}% of the county's adults; the MDC system serves about 390,900 people, "
      f"{100*390887/pop_tot:.0f}% of the county's {pop_tot:,.0f} residents (some customers are outside the county)")
u = LAM["next"]["util"]
print(f"  model's yearly chance an adult loses water, power or fuel to a cyber incident, year to Nov 2027: {100*wm(1-np.exp(-u)):.2f}% "
      f"(1 in {1/wm(1-np.exp(-u)):,.0f}); applied equally to every town")
OUT["shared"] = dict(mdc_member_adult_share=100 * mdc_adults / adults_tot, mdc_pop_share=100 * 390887 / pop_tot,
                     util_chance_2027=100 * wm(1 - np.exp(-u)))

fields = list(rows[order[0]].keys())
with open(os.path.join(HERE, "hartford_county_towns.csv"), "w", newline="") as fh:
    w_ = csv.DictWriter(fh, fieldnames=fields)
    w_.writeheader()
    for i in order:
        w_.writerow(rows[i])
with open(os.path.join(HERE, "who_is_hit_results.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print("\nwrote hartford_county_towns.csv and who_is_hit_results.json")
