"""
Stage 4: cascades between critical sectors.

Stage 3 treated each sector as independent. Here an upstream event carries into
the sectors that depend on it, for the same people, once the downstream buffer
(batteries, water towers, stored fuel) runs out.

Links modelled (upstream -> downstream):
  power    -> payments   immediate (card readers, ATMs)
  power    -> fuel       immediate (pumps need electricity)
  power    -> internet   after cell-site batteries run down
  power    -> water      after towers drain and plant backup is exhausted
  internet -> payments   immediate for services that sit on the failed network or cloud

Links described but not simulated (weak within the first days, or local):
  fuel -> power and everything else (generator refuelling after ~2 days; gas-fired plants)
  water -> power, internet (cooling); internet -> power, water, fuel (remote control);
  payments -> fuel and all purchases (cannot pay)

Run:  python3 sector_cascades_mc.py   (needs the stage 1-3 scripts alongside)
"""
import contextlib
import io
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import critical_infrastructure_mc as s3

s1, S, N, POP = s3.s1, s3.S, s3.N, s3.POP
rng = np.random.default_rng(s1.SEED + 3)


def U(lo, hi):
    return rng.uniform(lo, hi, N)


# ------------------------------------------------------------ LINK PARAMETERS
L = dict(
    # [DATA] Iberian blackout, Apr 2025: card payments and ATMs failed across the peninsula.
    s_pb=U(0.60, 0.95),            # share of people without power who also lose payments
    # [DATA] Florida hurricanes: most stations have no backup generation, so pumps stop.
    s_pf=U(0.50, 0.90),            # ... who cannot buy fuel
    # [DATA] typical cell-site battery reserve is 2-4 hours; the FCC once sought 8.
    b_pi=s3.lognorm(2, 8),         # hours until mobile service degrades
    # [DATA] Iberia: at the peak more than half of mobile users in large parts of Spain
    #   had no signal.
    s_pi=U(0.40, 0.80),
    # [DATA] a Minnesota tower "usually holds enough drinking water for two days";
    #   Texas 2021: 14.6M people had water disrupted after multi-day power loss.
    b_pw=s3.lognorm(12, 48),       # hours until water pressure or treatment fails
    s_pw=U(0.20, 0.60),
    # [DATA->JUDGMENT] AWS, Oct 2025: Venmo, Chime, Coinbase, Robinhood and several banks'
    #   apps went down. Kept low because some cloud-caused incidents are already in the
    #   banking sector's own rate.
    s_ib=U(0.10, 0.40),            # share of people in an internet/cloud event who lose payments
)


def events(rates, sec, amp=None):
    med, sig, cap = sec["reach"]
    dmed, dsig = sec["dur"]
    I, F, D = [], [], []
    for rate in rates:
        n = rng.poisson(np.maximum(rate, 0))
        idx = np.repeat(np.arange(N), n)
        f = rng.lognormal(np.log(med), sig, idx.size)
        if amp is not None:
            f = f * amp[idx]
        I.append(idx)
        F.append(np.minimum(f, cap))
        D.append(rng.lognormal(np.log(dmed), dsig, idx.size))
    return np.concatenate(I), np.concatenate(F), np.concatenate(D)


def rates(sec, scen):
    lam0, c, a = sec["lam0"], sec["change"], sec["attack"]
    other = np.maximum(1 - c - a, 0)
    att1 = sec.get("lam1", lam0 * a * sec["g_att"])
    if scen == "2025":
        return [lam0 * c, lam0 * a, lam0 * other], None
    if scen == "first":
        return [lam0 * c * s3.g_change, att1, lam0 * other], None
    return [lam0 * c * s3.g_change * sec["react_change"], att1 * sec["react_att"],
            lam0 * other], sec["amp"]


def miss(idx, exposure):
    """Per-draw probability an adult escapes every event, given per-event exposure."""
    return np.exp(np.bincount(idx, weights=np.log1p(-np.clip(exposure, 0, 0.999)), minlength=N))


def q(v, p):
    return float(np.percentile(v, p))


print(f"{N:,} draws per scenario. Per US adult, per year.\n")
rows = {}
for scen, label in (("2025", "2025"), ("first", "first-order"), ("react", "with reactions")):
    ev = {}
    for k, sec in S.items():
        r, amp = rates(sec, scen)
        ev[k] = events(r, sec, amp)
    own = {k: 1 - miss(ev[k][0], ev[k][1] * (ev[k][2] >= S[k]["thr"])) for k in S}

    ip, fp, dp = ev["power"]
    ii, fi, di = ev["internet"]
    jit = lambda b, idx: b[idx] * rng.lognormal(0, 0.5, idx.size)   # site-to-site variation
    bpi, bpw = jit(L["b_pi"], ip), jit(L["b_pw"], ip)

    tot = dict(own)
    tot["banking"] = 1 - (1 - own["banking"]) \
        * miss(ii, fi * L["s_ib"][ii] * (di >= 4)) * miss(ip, fp * L["s_pb"][ip] * (dp >= 4))
    tot["internet"] = 1 - (1 - own["internet"]) * miss(ip, fp * L["s_pi"][ip] * (dp - bpi >= 4))
    tot["water"] = 1 - (1 - own["water"]) * miss(ip, fp * L["s_pw"][ip] * (dp > bpw))
    tot["fuel"] = 1 - (1 - own["fuel"]) * miss(ip, fp * L["s_pf"][ip] * (dp >= 4))

    # multi-service events: a power event reaching 100,000+ people
    bigp = fp >= 1e5 / POP
    services = 3 + (dp > bpi).astype(int) + (dp > bpw).astype(int)   # power + payments + fuel pumps
    flag = lambda m: np.bincount(ip, weights=(bigp & m).astype(float), minlength=N) > 0
    multi3, multi4, multi5 = flag(services >= 3), flag(services >= 4), flag(services == 5)
    # a national internet/cloud event that also takes payments down for 2%+ of adults
    nat_ib = np.bincount(ii, weights=((fi >= 0.10) & (di >= 4) & (fi * L["s_ib"][ii] >= 0.02)).astype(float),
                         minlength=N) > 0
    rows[scen] = dict(own=own, tot=tot, multi=(multi3, multi4, multi5), nat_ib=nat_ib,
                      cond=((dp > bpi).mean() if dp.size else 0, (dp > bpw).mean() if dp.size else 0,
                            (dp >= 4).mean() if dp.size else 0))

    print(f"=== {label}")
    for k in ("banking", "internet"):
        print(f"  {k:9s} down 4h+: alone {100*q(own[k],50):.0f}%  ->  with cascades {100*q(tot[k],50):.0f}% "
              f"(80% {100*q(tot[k],10):.0f}-{100*q(tot[k],90):.0f}%)")
    for k in ("fuel", "water"):
        a_, t_ = own[k].mean(), tot[k].mean()
        print(f"  {k:9s} affected:  alone 1 in {1/a_:,.0f}  ->  with cascades 1 in {1/t_:,.0f}")
    m = np.ones(N)
    m0 = np.ones(N)
    for k in S:
        m *= 1 - tot[k]
        m0 *= 1 - own[k]
    print(f"  at least one of five: alone {100*q(1-m0,50):.0f}%  ->  with cascades {100*q(1-m,50):.0f}%")
    print(f"  P(national internet/cloud event that also cuts payments for 2%+ of adults): {100*nat_ib.mean():.0f}%")
    print(f"  P(power event, 100k+ people, taking down 3+ services): {100*multi3.mean():.0f}%   "
          f"4+: {100*multi4.mean():.0f}%   all five: {100*multi5.mean():.1f}%\n")

c = rows["first"]["cond"]
print("If a cyber- or software-caused power outage happens (forecast-year durations):")
print(f"  payments and fuel pumps fail at once for most people affected; "
      f"{100*c[2]:.0f}% of events last 4+ hours")
print(f"  mobile service is lost in {100*c[0]:.0f}% of events (outage outlasts the batteries)")
print(f"  water is affected in {100*c[1]:.0f}% of events (outage outlasts towers and plant backup)")
