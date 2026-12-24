"""
Stage 2: reaction loops on top of the stage-1 forecast (individual_impact_mc.py).

Stage 1 gave a first-order forecast for Nov 2026 - Nov 2027: what happens to an
ordinary US adult if nobody changes behaviour in response. This script feeds that
forecast into eight quarterly steps (to Nov 2028) and lets each group react:

  A  organisations  patch whiplash: outages -> freeze -> backlog -> breaches -> rush -> outages
  B  organisations  capability trap: firefighting crowds out the work that keeps change safe
  C  criminals      reinvest fraud takings; resell victim lists (repeat targeting)
  D  devices        nobody reacts: unpatchable flaws accumulate, compromised stock builds
  E  individuals    notice fatigue and distrust versus learning after being hit
  F  the public     panic amplification of physical-service events (priming vs habituation)

"First-order" = stage-1 hazards held flat for both years, no reactions.
Each loop is run alone, then all together, on the SAME random draws (paired comparison).
Inputs are tagged [DATA] / [JUDGMENT]; ranges are uniform unless noted.

Run:  python3 reaction_loops_mc.py      (needs individual_impact_mc.py alongside)
"""
import contextlib
import io
import json
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import individual_impact_mc as s1

N, Q = s1.N, 8
rng = np.random.default_rng(s1.SEED + 1)


def U(lo, hi):
    return rng.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return rng.lognormal(mu, sigma, N)


def haz(p):
    """Annual probability -> quarterly hazard."""
    return -np.log1p(-np.clip(p, 0, 0.999)) / 4


# ----------------------------------------------------------- STAGE-1 HANDOVER
h = {k: haz(s1.fc[k]) for k in ("card_fraud", "account_takeover", "scam_loss",
                                "consequential_outage", "any_major_outage", "care_disrupted")}
h25 = {k: haz(s1.base[k]) for k in ("card_fraud", "account_takeover", "scam_loss")}
e_f = s1.drv["fraud_elasticity"]
# share of forecast-period breaches that start with an exploited vulnerability
sv1 = s1.drv["vuln_share"] * s1.drv["exploit_growth"] ** s1.drv["passthrough"] / s1.breach_mult

# ------------------------------------------------------------------ PARAMETERS
P = dict(
    # ---- Loop A: patch whiplash --------------------------------------------
    # Organisations do not react as one. "Cautious" = legacy-heavy (banks, hospitals,
    # utilities, mission systems): they answer outages by freezing. "Fast" = cloud, SaaS,
    # managed fleets and anyone under a deadline mandate: they answer breaches by rushing.
    # [JUDGMENT] share of an adult's exposure that sits with cautious organisations.
    w_c=U(0.30, 0.70),
    # [DATA->JUDGMENT] quarter-level outage signal both groups are reacting to now.
    #   Downdetector logged 4x a typical week in the Nov 12-17 cluster.
    cluster_signal=U(1.2, 2.0),
    # [JUDGMENT] freeze response per unit of excess outage signal. Sophos: "the instinct
    #   when the queue grows is to slow down and add approvals".
    kf_c=U(0.15, 0.50), kf_f=U(0.05, 0.25),
    # [JUDGMENT] rush response per unit of excess breach signal.
    kb_c=U(0.05, 0.25), kb_f=U(0.15, 0.50),
    # [DATA->JUDGMENT] standing push to go faster. CISA BOD 26-04: deadlines as short as
    #   3 days; Microsoft: deferrals under 3 days; CERT-In: 12 hours.
    man_c=U(0.00, 0.05), man_f=U(0.05, 0.20),
    # [JUDGMENT] share of deferred backlog released each quarter.
    r=U(0.30, 0.80),
    # [JUDGMENT] change-failure exponent on batch size (>1: big batches fail more than
    #   proportionally). Anchor: Microsoft's Nov release had 1,094 CVEs vs 63 a year earlier.
    gamma=U(1.0, 1.8),
    # [JUDGMENT] extra failure rate when testing is cut to go faster.
    kappa=U(0.3, 1.2),
    # [JUDGMENT] exposure elasticity to backlog; deferred patches are public blueprints.
    b=U(0.5, 1.5),
    # [JUDGMENT] exposure reduction from rushing.
    beta=U(0.1, 0.5),
    # ---- Loop B: capability trap --------------------------------------------
    # Absorption capacity is a stock. Firefighting load above the 2025 level erodes it
    # (testing, automation and staff attention are diverted); investment rebuilds it late.
    # [DATA->JUDGMENT] erosion per quarter per unit of excess load. Verizon DBIR 2026:
    #   median time to fully patch got SLOWER, 32 -> 43 days, in the year urgency rose.
    eps=U(0.02, 0.08),
    # [DATA->JUDGMENT] rebuild per quarter per unit of excess load, three quarters late.
    #   Cloudflare needed ~5 months of "Code Orange" work after its late-2025 outages;
    #   Microsoft hotpatch customers hit 90% compliance in half the time.
    iota=U(0.00, 0.06),
    a_o=U(0.5, 1.5),              # [JUDGMENT] outage-rate sensitivity to lost capacity
    a_b=U(0.5, 1.5),              # [JUDGMENT] exposure sensitivity to lost capacity
    # ---- Loop C: criminal reinvestment and repeat targeting ----------------
    # [DATA->JUDGMENT] elasticity of attack capacity to fraud revenue ABOVE the first-order
    #   path, net of countermeasures. Anchor: FTC reported losses up ~430% since 2020.
    rho=U(0.10, 0.50),
    lam_c=U(0.25, 0.50),          # [JUDGMENT] share of that adjustment made per quarter
    # [DATA->JUDGMENT] hazard ratio for recent victims. Anchors: 62% of people on seized
    #   scammer lead lists were hit more than once (DeLiema/AARP); Aspen: 10.6% of adults
    #   had multiple scams in a year vs ~6% expected if scams struck at random.
    m_rev=lognorm(1.5, 4.0),
    # ---- Loop D: device stock ----------------------------------------------
    # [JUDGMENT] share of consumer/OT-adjacent devices exploitable today. Anchors: 84% never
    #   update router firmware; ASU: 1M+ online devices exploitable on latest firmware.
    E0=U(0.20, 0.50),
    # [JUDGMENT] share of not-yet-exploitable devices that become exploitable each quarter
    #   as AI-found firmware flaws accumulate with no patch path.
    delta=U(0.02, 0.10),
    repl=U(0.03, 0.08),           # [JUDGMENT] device replacement/reset per quarter
    # [DATA->JUDGMENT] takedowns: ~4 major ones in 2026 (DOJ Mar, Dutch May, XCPE,
    #   SocksEscort), each partial, and the botnets re-form.
    q_td=U(0.10, 0.30),
    omega=U(0.00, 0.40),          # [JUDGMENT] self-reinforcement (in-home spread, proxy revenue)
    # [DATA->JUDGMENT] elasticity of account takeover to compromised-device stock. Anchor:
    #   Accertify: residential-proxy-pattern share of high-risk logins rose 57.5% -> 84.1%.
    eta=U(0.10, 0.40),
    # ---- Loop E: individuals -----------------------------------------------
    P0=U(0.30, 0.60),             # [JUDGMENT] share of adults with effective protections now
    e_prot=U(0.15, 0.45),         # [JUDGMENT] fraud-risk reduction those protections give
    # [DATA->JUDGMENT] protections abandoned per quarter per unit of excess notice volume.
    #   ITRC 2025: 36% of notice recipients did nothing because they thought the notice
    #   was a scam; 46% felt nothing they did would help (2021: 16% took no action).
    kap_f=U(0.01, 0.06),
    # [DATA->JUDGMENT] share of newly harmed people who harden. Bankrate: 89% of adults
    #   took some protective step in the past year.
    lam_L=U(0.20, 0.60),
    # ---- Loop F: public reaction to physical-service events ----------------
    q_amp=U(0.30, 0.60),          # [JUDGMENT] share of events involving a hoardable good
    # [DATA->JUDGMENT] change in panic amplification per recent salient failure; negative =
    #   habituation. Colonial 2021: NC stations dry went 8.5% -> ~65% in two days on panic
    #   buying, in a public already primed by pandemic hoarding. Historical-average panic is
    #   already inside the stage-1 reach distribution; this is only the CHANGE in propensity.
    pi=U(-0.15, 0.60),
)

# Common random numbers for every scenario.
sig_o = 1 / np.sqrt(np.maximum(s1.ev1 / 4, 0.5))          # quarter-to-quarter outage noise
noise = np.exp(sig_o * rng.standard_normal((Q, N)) - sig_o ** 2 / 2)
td_hit = rng.random((Q, N)) < P["q_td"]
td_size = rng.uniform(0.10, 0.40, (Q, N))
rem_bar = P["repl"] + P["q_td"] * 0.25                    # expected removal rate

lam_ot = s1.ot_events0 * s1.drv["ot_growth"] / 4
ot_events = []
for _ in range(Q):
    n = rng.poisson(lam_ot)
    idx = np.repeat(np.arange(N), n)
    reach = np.minimum(rng.lognormal(np.log(s1.OT_REACH_MEDIAN), s1.OT_REACH_SIGMA, idx.size),
                       s1.OT_REACH_CAP)
    amp = rng.random(idx.size) < P["q_amp"][idx]
    ot_events.append((idx, reach, amp))

# Recent-victim pool consistent with 2025-26 scam rates (8-quarter memory).
hq_recent = (h25["scam_loss"] + h["scam_loss"]) / 2
V0 = np.full(N, 0.10)
for _ in range(40):
    V0 = 8 * (1 - np.exp(-hq_recent / (1 - V0 + P["m_rev"] * V0))) * (1 - V0)
    V0 = np.clip(V0, 0, 0.6)
harm0 = 1 - np.exp(-(h25["card_fraud"] + h25["account_takeover"] + h25["scam_loss"]))


# ---------------------------------------------------------------------- MODEL
def run(loops=""):
    trace, cap_trace = [], []
    A, B, C, D, E, F = (c in loops for c in "ABCDEF")
    capy = np.ones(N)                              # B: absorption capacity
    F0 = 0.5 * s1.drv["outage_growth"] + 0.5 * s1.breach_mult
    press = [F0, F0, F0]                           # B: load already in the pipeline
    one = np.ones(N)
    xs = {s: np.zeros(N) for s in 'cf'}            # A: patch stance per segment
    Ks = {s: np.zeros(N) for s in 'cf'}            # A: deferred backlog per segment
    os_prev, bs_prev = P["cluster_signal"].copy(), one.copy()
    Ex, Dst = P["E0"].copy(), one.copy()           # D: exploitable share, compromised stock
    cap, V = one.copy(), V0.copy()                 # C: criminal capacity, recent-victim pool
    cov = P["P0"].copy()                           # E: protective coverage
    salient = [np.ones(N, bool), np.zeros(N, bool)]  # F: Nov 2026 cluster counts as salient
    keys = ("card", "ato", "scam", "cons_out", "any_out", "care")
    H = {k: np.zeros((2, N)) for k in keys}
    bm_m, dev_m, om_m = np.zeros((2, N)), np.zeros((2, N)), np.zeros((2, N))
    ot_tot, ot_big = np.zeros((2, N)), np.zeros((2, N), bool)

    for t in range(Q):
        y = t // 4
        # --- A: organisations
        if A:
            om, bm = np.zeros(N), np.zeros(N)
            for s, w in (("c", P["w_c"]), ("f", 1 - P["w_c"])):
                x = np.clip(0.5 * xs[s] + P["kb_" + s] * (bs_prev - 1) + P["man_" + s]
                            - P["kf_" + s] * (os_prev - 1), -0.8, 0.8)
                freeze, rush = np.maximum(-x, 0), np.maximum(x, 0)
                batch = (1 - freeze) + P["r"] * Ks[s]
                Ks[s] = (1 - P["r"]) * Ks[s] + freeze
                xs[s] = x
                om += w * batch ** P["gamma"] * np.exp(P["kappa"] * rush)
                bm += w * (1 + sv1 * ((1 + Ks[s]) ** P["b"] * np.exp(-P["beta"] * rush) - 1))
            trace.append((float(np.median(xs["c"])), float(np.median(xs["f"])),
                          float(np.median(om)), float(np.median(bm))))
        else:
            om, bm = one, one
        # --- B: capability trap
        if B:
            om = om * capy ** -P["a_o"]
            bm = bm * (1 + sv1 * (capy ** -P["a_b"] - 1))
            load = 0.5 * s1.drv["outage_growth"] * om + 0.5 * s1.breach_mult * bm
            capy = capy * (1 - P["eps"] * np.maximum(load - 1, 0)) \
                        * (1 + P["iota"] * np.maximum(press[-3] - 1, 0))
            capy = np.clip(capy, 0.3, 1.5)
            press.append(load)
            cap_trace.append(float(np.median(capy)))
        os_t = om * noise[t]
        # --- D: devices
        if D:
            Ex = np.clip(Ex + P["delta"] * (1 - Ex) - P["repl"] * Ex, 0.01, 0.99)
            inflow = rem_bar * (Ex / P["E0"]) * Dst ** P["omega"]
            Dst = np.maximum(Dst + inflow - (P["repl"] + td_hit[t] * td_size[t]) * Dst, 0.05)
        dev = Dst if D else one
        # --- hazards this quarter
        prot = (1 - P["e_prot"] * cov) / (1 - P["e_prot"] * P["P0"]) if E else one
        poolf = (1 - V + P["m_rev"] * V) / (1 - V0 + P["m_rev"] * V0) if C else one
        capf = cap if C else one
        m_card = bm ** e_f * prot * capf ** 0.5
        m_ato = bm ** e_f * dev ** P["eta"] * prot * capf
        m_scam = bm ** (0.5 * e_f) * prot * capf * poolf
        H["card"][y] += h["card_fraud"] * m_card
        H["ato"][y] += h["account_takeover"] * m_ato
        H["scam"][y] += h["scam_loss"] * m_scam
        H["cons_out"][y] += h["consequential_outage"] * om
        H["any_out"][y] += h["any_major_outage"] * om
        H["care"][y] += h["care_disrupted"]
        bm_m[y] += bm / 4
        dev_m[y] += dev / 4
        om_m[y] += om / 4
        # --- C: criminals respond to takings above the first-order path
        if C:
            revenue = 0.6 * m_scam + 0.4 * m_ato
            cap = cap + P["lam_c"] * (revenue ** P["rho"] - cap)
            q_new = 1 - np.exp(-h["scam_loss"] * m_scam / (1 - V + P["m_rev"] * V))
            V = np.clip(V * (1 - 1 / 8) + (1 - V) * q_new, 0, 0.9)
        # --- E: individuals
        if E:
            notices = s1.breach_mult * bm
            fatigue = P["kap_f"] * np.maximum(notices - 1, 0) * cov
            harm = 1 - np.exp(-(h["card_fraud"] * m_card + h["account_takeover"] * m_ato
                                + h["scam_loss"] * m_scam))
            learn = P["lam_L"] * np.maximum(harm - harm0, 0) * (1 - cov)
            cov = np.clip(cov + learn - fatigue, 0.02, 0.98)
        # --- F: physical-service events and public reaction
        idx, reach, amp = ot_events[t]
        if F:
            S = salient[0].astype(float) + salient[1].astype(float)
            reach = np.where(amp, reach * np.maximum(1 + P["pi"][idx] * S[idx], 0.2), reach)
            reach = np.minimum(reach, s1.OT_REACH_CAP)
        ot_tot[y] += np.bincount(idx, weights=reach, minlength=N) / s1.US_POP
        ot_big[y] |= np.bincount(idx, weights=(reach >= 1e6).astype(float), minlength=N) > 0
        salient = [os_t > 1.5, salient[0]]
        os_prev, bs_prev = os_t, bm

    out = {k: 1 - np.exp(-H[k]) for k in keys}
    out["ot"] = np.minimum(ot_tot, 1.0)
    out["ot_big"] = ot_big
    out["breach_vol"] = bm_m
    out["outage_rate"] = om_m
    out["device"] = np.clip(s1.fc["home_device_compromised"] * dev_m, 0, 0.99)
    out["notice"] = 1 - (1 - s1.fc["breach_notice"]) ** bm_m
    p = np.ones((2, N))
    for k in ("scam", "ato", "cons_out", "care", "ot"):
        p *= 1 - out[k]
    out["composite"] = 1 - p
    out["scam_usd"] = s1.loss1 * H["scam"] / (4 * h["scam_loss"])
    out["trace"] = trace
    out["cap_trace"] = cap_trace
    out["capacity_end"] = capy
    return out


# --------------------------------------------------------------------- REPORT
def q(v, pct):
    return float(np.percentile(v, pct))


fo = run("")
LABEL = {"breach_vol": "Organisations breached (x first-order)",
         "outage_rate": "Major-outage rate (x first-order)",
         "cons_out": "Serious outage", "card": "Fraudulent card charge",
         "ato": "Account taken over", "scam": "Loses money to a scam",
         "scam_usd": "Avg scam loss per adult ($)", "device": "Home device compromised",
         "ot": "Utility/physical service disrupted (mean)",
         "ot_big": "P(event reaching 1M+ people)", "composite": "At least one serious harm"}
BASE25 = {"cons_out": s1.base["consequential_outage"], "card": s1.base["card_fraud"],
          "ato": s1.base["account_takeover"], "scam": s1.base["scam_loss"],
          "device": s1.base["home_device_compromised"],
          "composite": s1.base["any_consequential_harm"]}
SCEN = [("A", "Patch whiplash (organisations)", ["breach_vol", "outage_rate", "cons_out", "composite"]),
        ("B", "Capability trap (organisations)", ["outage_rate", "breach_vol", "cons_out", "composite"]),
        ("C", "Reinvestment + repeat targeting (criminals)", ["scam", "ato", "scam_usd"]),
        ("D", "Device stock ratchet (nobody reacts)", ["device", "ato"]),
        ("E", "Fatigue vs learning (individuals)", ["card", "ato", "scam"]),
        ("F", "Panic priming (the public)", ["ot", "ot_big"]),
        ("ABCDEF", "ALL LOOPS TOGETHER", ["breach_vol", "outage_rate", "cons_out", "card", "ato", "scam",
                                         "scam_usd", "device", "ot_big", "composite"])]
MEAN_STAT = {"ot", "ot_big"}
RATIO_UNITS = {"breach_vol", "outage_rate"}


def stat(v, k):
    return float(v.mean()) if k in MEAN_STAT else q(v, 50)


def fmt(v, k):
    if k in RATIO_UNITS:
        return f"{v:.2f}x"
    if k == "scam_usd":
        return f"${v:,.0f}"
    return f"{100 * v:.1f}%"


results, runs = [], {}
print(f"{N:,} paired draws. First-order = stage-1 forecast held flat, no reactions.\n")
for code, name, metrics in SCEN:
    r = runs[code] = run(code)
    print(f"=== Loop {code}: {name}")
    print(f"  {'metric':40s} {'2025':>7s} {'1st-order':>10s} {'Year 1':>8s} {'Year 2':>8s} "
          f"{'Y2 80% interval':>18s} {'Y2 chg':>7s} {'P(worse)':>9s}")
    for k in metrics:
        f0 = stat(fo[k][0], k)
        y1, y2 = stat(r[k][0], k), stat(r[k][1], k)
        if k in MEAN_STAT:
            lo = hi = float("nan")
            worse = float("nan")
            chg = y2 / stat(fo[k][1], k)
        else:
            lo, hi = q(r[k][1], 10), q(r[k][1], 90)
            worse = float((r[k][1] > fo[k][1] * 1.0001).mean())
            chg = q(r[k][1] / np.maximum(fo[k][1], 1e-12), 50)
        b25 = fmt(q(BASE25[k], 50), k) if k in BASE25 else ("1.00x" if k in RATIO_UNITS else "-")
        if k == "scam_usd":
            b25 = fmt(float(s1.loss0[0]), k)
        iv = "-" if np.isnan(lo) else f"{fmt(lo, k)}-{fmt(hi, k)}"
        pw = "-" if np.isnan(worse) else f"{worse:.0%}"
        print(f"  {LABEL[k]:40s} {b25:>7s} {fmt(f0, k):>10s} {fmt(y1, k):>8s} {fmt(y2, k):>8s} "
              f"{iv:>18s} {chg:6.2f}x {pw:>9s}")
        results.append(dict(loop=code, metric=k, base2025=b25, first_order=f0, year1=y1,
                            year2=y2, y2_p10=lo, y2_p90=hi, y2_change=chg, p_worse=worse))
    print()

# Do the loops compound each other? Compare combined uplift with the sum of solo uplifts.
print("Compounding test, Year 2, mean added probability over first-order (points):")
for k in ("composite", "ato", "scam"):
    solo = sum(float((runs[c][k][1] - fo[k][1]).mean()) for c in "ABCDEF")
    comb = float((runs["ABCDEF"][k][1] - fo[k][1]).mean())
    print(f"  {LABEL[k]:28s} sum of solo loops {100*solo:+.2f}   all together {100*comb:+.2f}"
          f"   ratio {comb/solo if abs(solo) > 1e-9 else float('nan'):.2f}")

allr = runs["ABCDEF"]
tail = lambda r_: float((r_["composite"][1] > 0.5).mean())
print(f"\nP(more than half of adults suffer a serious harm in Year 2): "
      f"first-order {tail(fo):.0%}, with reactions {tail(allr):.0%}")
print("\nLoop A quarter by quarter (medians): stance of cautious / fast organisations "
      "(negative = freezing, positive = rushing), outage rate and breach volume vs first-order")
for i, (xc, xf, om_, bm_) in enumerate(runs["A"]["trace"], 1):
    print(f"  Q{i}: cautious {xc:+.2f}  fast {xf:+.2f}  outages {om_:.2f}x  breaches {bm_:.2f}x")

up = 100 * (allr["composite"] - fo["composite"])
print("\nAdded chance of a serious harm from reactions (points over first-order):")
for y in (0, 1):
    print(f"  Year {y+1}: median {q(up[y],50):+.1f}, 80% interval {q(up[y],10):+.1f} to {q(up[y],90):+.1f}, "
          f"99th percentile {q(up[y],99):+.1f}")

b_ = runs["B"]
print("\nLoop B absorption capacity (median, 1.00 = today): "
      + "  ".join(f"Q{i}: {c:.2f}" for i, c in enumerate(b_["cap_trace"], 1)))
ce = b_["capacity_end"]
print(f"  after 8 quarters: median {q(ce,50):.2f}, 80% interval {q(ce,10):.2f}-{q(ce,90):.2f}; "
      f"P(capacity ends lower) {float((ce < 1).mean()):.0%}; P(falls by a quarter or more) {float((ce < 0.75).mean()):.0%}")

ex_star = P["delta"] / (P["delta"] + P["repl"])
lr = (ex_star / P["E0"]) ** (1 / (1 - P["omega"]))
print(f"\nLoop D long run: if nothing changes, the compromised-device stock settles at "
      f"{q(lr,50):.2f}x the first-order level (80% interval {q(lr,10):.2f}-{q(lr,90):.2f}x); "
      f"by end of Year 2 it has reached {q(runs['D']['device'][1]/fo['device'][1],50):.2f}x")
json.dump(results, open("loop_results.json", "w"), indent=1)
