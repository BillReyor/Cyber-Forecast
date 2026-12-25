"""
Stage 7: the flaw stock. Replaces stage 5's attack and discovery indices with a
stock-and-flow model, so that finding and fixing flaws can drain what attackers draw on.

Three pools of software, because they behave differently:
  T  top-tier vendor code      scanned hardest, large fix capacity    -> can be drained
  O  other maintained code     scanned, but maintainers are the limit -> backlog builds
  L  legacy / unpatchable      found flaws are rarely fixed           -> known flaws pile up

For T and O, each month:
  latent --(defenders find)--> found, unfixed --(fix, capacity-limited)--> patched upstream
         --(deploy, absorption-limited)--> closed
  New code adds latent flaws; AI-written code changes how many; pre-ship scanning removes some.
For L:
  latent --(anyone finds)--> known and unfixed, removed only when the device or app is retired.

Exploitation draws on the stocks:
  zero-days            attacker capability x everything not yet fixed (latent + found-unfixed)
  known-flaw attacks   attacker capability x (patched-but-undeployed + leaked backlog + legacy known)
Patches shipped are the load organisations must absorb, which drives change-failure outages.

Calibrated by importance weighting on 12 observations from 2026 (data to 23 Dec 2026). Time is months since mid-2025.
Run:  python3 flaw_stock_mc.py     (needs the stage 1-5 scripts alongside; QUICK=1 skips scenarios)
"""
import contextlib
import io
import json
import os
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import ai_timeline_mc as s5

s1, s3 = s5.s1, s5.s3
N, POP, S, P5, AI = s1.N, s1.US_POP, s3.S, s5.P, s5.AI
rng = np.random.default_rng(s1.SEED + 6)
T_NOW, DT, T_END = 17.0, 0.25, 41
WIN = {"cal": (6, 14), "cal9": (6, 15), "q1": (6, 9), "q2": (9, 12), "ja": (12, 14),
       "aut": (14, 17), "ytd": (6, 17), "next": (17, 29), "after": (29, 41)}
YEARS = {"2025": 0, "ytd": 1, "next": 2, "after": 3}
LABEL = {"2025": "2025", "ytd": "2026 YTD", "next": "Year to Nov 2027", "after": "Year to Nov 2028"}
PER = ("2025", "ytd", "next", "after")
CVE_2025 = 48_000   # [DATA, approximate] CVEs published in 2025, used only to express backlog as a count


def U(lo, hi):
    return rng.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return rng.lognormal(mu, sigma, N)


def logistic(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------ INPUTS
# Stocks are measured in years of that pool's own 2025 discovery rate.
F = dict(
    # [JUDGMENT, then calibrated] depth of each latent pool. Nobody knows these. Anchors:
    #   Firefox security fixes went from ~21.5 a month in 2025 to 423 in Apr 2026 and Mozilla
    #   says there "appears to be a finish line"; Glasswing's ledger lists ~38,000 findings.
    U_T0=lognorm(2, 25), U_O0=lognorm(4, 60), U_L0=lognorm(5, 80),
    # [JUDGMENT, then calibrated] top-tier vendors' share of 2025 patch volume.
    s_T=U(0.04, 0.15),
    # [JUDGMENT, then calibrated] scanning intensity relative to the average defender.
    x_T=lognorm(1, 5), x_O=U(0.3, 1.0),
    # [DATA->JUDGMENT] fix capacity as a multiple of 2025 patch flow. Top-tier: Microsoft
    #   shipped 1,413 CVE fixes in Oct 2026 and 1,094 in Nov, vs 63 in Nov 2025. Other: of
    #   ~38,000 findings on Glasswing's ledger in Nov 2026, 217 were marked fixed (VulnCheck).
    cap_T=lognorm(8, 60), cap_O=np.maximum(lognorm(1.2, 5), 1.05),
    # [DATA->JUDGMENT] growth of fix capacity from AI-assisted patching. Mozilla: every fix
    #   is still one engineer writing and one reviewing.
    g_fix=U(0.0, 2.0),
    tfix_T=lognorm(0.5, 2), tfix_O=lognorm(1, 4),     # months to fix once capacity allows
    i_T=lognorm(0.5, 1.5), i_O=lognorm(0.5, 1.5), i_L=lognorm(0.5, 2.0),  # new flaws per year
    # [DATA->JUDGMENT] growth in code volume from AI per two years. Surveys put AI at 27-47%
    #   of committed code in 2026 (Sonar expects 65% by 2027).
    g_code=lognorm(0.4, 2.5),
    # [DATA->JUDGMENT] flaw density of AI-written code relative to human code. Veracode:
    #   ~44% of AI coding tasks introduce a vulnerability, flat for two years, 38% lately;
    #   the share of developers who always check AI code fell from 48% to 39% (Sonar).
    d_ai=lognorm(0.7, 2.0),
    ps_T=U(0.4, 0.9), ps_O=U(0.1, 0.6),  # [JUDGMENT] share of new flaws caught before shipping
    unmaint=U(0.5, 1.5),             # [JUDGMENT] AI-built code that nobody maintains
    # [DATA] Verizon DBIR 2026: median 43 days to fully patch (32 the year before).
    tdep=lognorm(1, 3),
    e_abs=U(0.0, 0.5),               # [DATA->JUDGMENT] deployment slows as patch load rises
    s_max=U(0.0, 1.0),               # [JUDGMENT] faster rollout from hotpatching, mandates
    eps_L=U(0.05, 0.30), a_sh=U(0.2, 0.6),
    repl=U(0.01, 0.03),              # [JUDGMENT] legacy devices/apps retired per month
    retire=np.ones(N),               # scenario lever: retirement speed-up
    # [DATA->JUDGMENT] where exploitation comes from at baseline. Google: 48% of 2025
    #   zero-days hit enterprise technology, the rest end-user platforms.
    a_T=U(0.4, 0.7), a_L=U(0.05, 0.25), b_T=U(0.10, 0.40), b_L=U(0.20, 0.50),
    lk=U(0.0, 0.15),                 # [JUDGMENT] leakage from the found-but-unfixed backlog
    dn=U(0, 6), dz=U(0, 6),          # known-flaw attacks automate earlier, zero-days later
    u_n=lognorm(1, 30), u_z=lognorm(0.5, 15),
    omega=U(0.5, 0.9),               # [JUDGMENT] weight of known-flaw attacks in breaches
    lam_T=U(0.3, 0.7),               # [JUDGMENT] top-tier share of the patch load people absorb
    # [JUDGMENT] patch load -> change-failure outages. Stage 5 used 0.3-0.8 on disclosure
    #   counts; the load here weights top-tier vendors more heavily, so the range is lower.
    e_load=U(0.2, 0.6),
    # --- from break-in to published count
    # [DATA->JUDGMENT] months from break-in to the notice being logged. ITRC files a breach under the
    #   date it was entered, "rather than the date the event occurred"; notices commonly take months.
    lag_n=U(1, 7),
    # [JUDGMENT] growth in the count that is not growth in break-ins (new state notice laws, vaguer
    #   and more widely shared notices), complete by Sep 2026. Centred on none, 80% range 0.67-1.5x.
    #   [DATA] why it is allowed: notices naming a cyberattack were flat (628 a quarter in H1 2026,
    #   621 in Q3) while those giving no cause went from about 200 a quarter to 549.
    rep_n=lognorm(1 / 1.5, 1.5),
)
LEVERS = ("x_T", "x_O", "cap_T", "cap_O", "g_fix", "ps_T", "ps_O", "d_ai", "unmaint", "retire", "s_max")
TRACE = ("UT", "UO", "UL", "KO_yr", "KL", "fixT", "patch", "load", "Ez", "Ek", "A")
KEYS = ("Ez", "Ek", "A", "found", "patch", "fixT", "load", "Eleg", "EkT", "EkO", "EkL")


def simulate(f=F, f2=None, ai=AI, trace=False):
    """Monthly stock-and-flow run. f2 (optional) replaces the lever inputs from now on."""
    f2 = f if f2 is None else f2

    def tau(x):
        return np.where(x <= T_NOW, x, T_NOW + ai["pace"] * (x - T_NOW))

    def caps(t):
        cost = (ai["eff"] / ai["hw"]) ** (t / 12)
        s_d = logistic((tau(t - ai["d_adopt"]) - ai["m50d"]) / ai["wd"])
        lag_t = ai["lag"] * (1 - (1 - ai["lag_shrink"]) * np.clip((t - T_NOW) / 12, 0, 1))
        xa = tau(t - lag_t - ai["adopt"])
        s_n = logistic((xa - (ai["m50"] - f["dn"])) / ai["w"])
        s_z = logistic((xa - (ai["m50"] + f["dz"])) / ai["w"])
        return cost, s_d, s_n, s_z

    _, sd0, sn0, sz0 = caps(0.0)
    one = np.ones(N)
    UT, UO, UL = f["U_T0"].copy(), f["U_O0"].copy(), f["U_L0"].copy()
    KT0, KO0 = f["tfix_T"] / 12, f["tfix_O"] / 12          # found, unfixed (steady state)
    KT, KO = KT0.copy(), KO0.copy()
    P0 = f["tdep"] / 12                                    # patched upstream, not yet deployed
    PT, PO = P0.copy(), P0.copy()
    KL = one.copy()
    a_O = np.maximum(1 - f["a_T"] - f["a_L"], 0.05)
    b_O = np.maximum(1 - f["b_T"] - f["b_L"], 0.05)
    patch_prev = one.copy()
    acc = {w: {k: np.zeros(N) for k in KEYS} for w in WIN}
    cnt = {w: 0 for w in WIN}
    xm = np.zeros((18, N)) if trace else None      # attack pressure on breaches, month by month to Dec 2026
    snap, tr = {}, {k: [] for k in TRACE}
    best, t_peak, tbest, tT_peak = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    aug, late, n_aug, n_late = np.zeros(N), np.zeros(N), 0, 0
    steps = int(round(T_END / DT))
    for step in range(steps):
        t = step * DT
        q = f if t < T_NOW else f2
        cost, s_d, s_n, s_z = caps(t)
        dcap = np.maximum(1 + ai["uplift_d"] * (s_d * cost ** ai["b_def"] * ai["ration"] ** (t / 12) - sd0), 0.2)
        an = np.maximum(1 + f["u_n"] * (s_n * cost ** ai["b_att"] - sn0), 0.2)
        az = np.maximum(1 + f["u_z"] * (s_z * cost ** ai["b_att"] - sz0), 0.2)
        code = 1 + f["g_code"] * min(t, T_NOW) / 24 + q["g_code"] * max(t - T_NOW, 0) / 24
        # --- top-tier and other maintained pools (flows per month)
        discT = np.maximum(1 + q["x_T"] * (dcap - 1), 0.2) * (UT / f["U_T0"]) / 12
        discO = np.maximum(1 + q["x_O"] * (dcap - 1), 0.2) * (UO / f["U_O0"]) / 12
        inT = f["i_T"] * (1 + (code - 1) * q["d_ai"] * (1 - q["ps_T"] * s_d)) / 12
        inO = f["i_O"] * (1 + (code - 1) * q["d_ai"] * (1 - q["ps_O"] * s_d)) / 12
        grow = 1 + q["g_fix"] * s_d
        fixT = np.minimum(KT / f["tfix_T"], q["cap_T"] * grow / 12)
        fixO = np.minimum(KO / f["tfix_O"], q["cap_O"] * grow / 12)
        tdep = f["tdep"] * patch_prev ** f["e_abs"] / (1 + q["s_max"] * np.clip((t - T_NOW) / 12, 0, 1))
        tdep = np.maximum(tdep, 0.25)
        # --- legacy pool
        gL = (1 - f["a_sh"]) * (1 + f["eps_L"] * (dcap - 1)) + f["a_sh"] * az
        inL = f["i_L"] * (1 + (code - 1) * q["d_ai"] * q["unmaint"]) / 12
        # --- indices for this month (2025 = 1)
        fT, fO = fixT * 12, fixO * 12
        patch = f["s_T"] * fT + (1 - f["s_T"]) * fO
        load = f["lam_T"] * fT + (1 - f["lam_T"]) * fO
        poolT = (UT + KT) / (f["U_T0"] + KT0)
        poolO = (UO + KO) / (f["U_O0"] + KO0)
        Ez = az * (f["a_T"] * poolT + a_O * poolO + f["a_L"] * UL / f["U_L0"])
        EkT = an * f["b_T"] * PT / P0
        EkO = an * b_O * (PO / P0 + f["lk"] * np.maximum(KO / KO0 - 1, 0))
        EkL = an * f["b_L"] * KL
        Ek = EkT + EkO + EkL
        vals = dict(Ez=Ez, Ek=Ek, A=0.76 * Ez + 0.24 * Ek, patch=patch,
                    found=(f["s_T"] * discT + (1 - f["s_T"]) * discO) * 12, fixT=fT, load=load,
                    Eleg=an * KL, EkT=EkT, EkO=EkO, EkL=EkL)
        if trace and t < 18:
            xm[int(t + 1e-9)] += (f["omega"] * vals["Ek"] + (1 - f["omega"]) * vals["Ez"]) * DT
        for w, (lo, hi) in WIN.items():
            if lo <= t < hi:
                for k in KEYS:
                    acc[w][k] += vals[k]
                cnt[w] += 1
        if 13 <= t < 14:
            aug += patch
            n_aug += 1
        if 13 <= t < 17:
            late += fT
            n_late += 1
        up = load > best
        best, t_peak = np.where(up, load, best), np.where(up, t, t_peak)
        upT = fT > tbest
        tbest, tT_peak = np.where(upT, fT, tbest), np.where(upT, t, tT_peak)
        if trace and step % 12 == 0:                       # every three months
            rec = dict(UT=UT / f["U_T0"], UO=UO / f["U_O0"], UL=UL / f["U_L0"],
                       KO_yr=KO * (1 - f["s_T"]), KL=KL, fixT=fT, patch=patch, load=load,
                       Ez=Ez, Ek=Ek, A=vals["A"])
            for k in TRACE:
                tr[k].append(rec[k].astype(np.float32))
        # --- update stocks
        UT = np.maximum(UT + (inT - discT) * DT, 0)
        UO = np.maximum(UO + (inO - discO) * DT, 0)
        KT = np.maximum(KT + (discT - fixT) * DT, 0)
        KO = np.maximum(KO + (discO - fixO) * DT, 0)
        PT = np.maximum(PT + (fixT - PT / tdep) * DT, 0)
        PO = np.maximum(PO + (fixO - PO / tdep) * DT, 0)
        KL = KL + f["repl"] * (gL * UL / f["U_L0"] - q["retire"] * KL) * DT
        UL = np.maximum(UL + (inL - gL * (UL / f["U_L0"]) / 12) * DT, 0)
        patch_prev = np.maximum(patch, 0.2)
        for name, end in (("ytd", 17), ("next", 29), ("after", 41)):
            if abs(t + DT - end) < 1e-9:
                snap[name] = dict(UT=UT / f["U_T0"], UO=UO / f["U_O0"], UL=UL / f["U_L0"],
                                  KO=KO / KO0, KO_yr=KO * (1 - f["s_T"]), KL=KL.copy())
    out = {w: {k: acc[w][k] / cnt[w] for k in KEYS} for w in WIN}
    out["2025"] = dict({k: one for k in KEYS}, EkT=f["b_T"], EkO=b_O, EkL=f["b_L"])
    snap["2025"] = dict(UT=one, UO=one, UL=one, KO=one, KO_yr=KO0 * (1 - f["s_T"]), KL=one)
    return dict(per=out, snap=snap, aug=aug / n_aug, late=late / n_late, t_peak=t_peak,
                tT_peak=tT_peak, trace=tr, xm=xm)


R = simulate(trace=True)

# ------------------------------------------------- CALIBRATION TO 2026 SO FAR
# [DATA] Google GTIG, Jan-Aug 2026 vs 2025: zero-days exploited 8 -> 11 a month; all exploited
#   flaws 10.5 -> 18, so known-flaw exploitation ~2.5 -> 7. GTIG has published nothing later.
# [DATA] CVEs published (NVD, rejected excluded), 2026 by month: 4,302 4,616 6,235 5,812 6,933
#   7,941 9,769 12,254 (Aug) 14,923 17,042 17,228 (Nov), against 48,149 / 12 = 4,012 a month in
#   2025: Jan-Mar 1.26x, Apr-Jun 1.72x, Jul-Aug 2.74x, Sep-Nov 4.09x. Fitted in four stretches so
#   the model learns the shape of the rise. A flaw is published when it is found, whether or not a
#   fix has shipped, so these are matched to flaws found, not to patches shipped. The Linux kernel's share is about 10% in both
#   years, so no adjustment is made for it.
# [DATA->JUDGMENT] exploitation, Sep-Nov: CISA's exploited list grew by 43, 36 and 44 = 41 a month,
#   2.0x its 2025 pace (245 / 12) and 1.62x its own Jan-Aug pace (203 / 8). Chaining 1.62 to
#   Google's 1.71x gives 2.8x. Target 2.35x, the middle of the two, with a wide error. December's
#   57 are left out: two batches were 32 of them, and 14 were CVEs more than a year old.
# [DATA->JUDGMENT] top-tier fix volume late 2026 ~8x: Microsoft above 12x (Sep 963, Oct 1,407,
#   Nov 1,090, Dec 1,322), Mozilla "more than seven times" since February (20x in April),
#   Oracle ~4-5x.
# [DATA] US data compromises by quarter: 774, 1,029 (ITRC H1 2026 report) and 1,266 (Q3, through
#   secondary coverage), against 3,321 / 4 = 830 in 2025. Fitted quarter by quarter, after the
#   notice delay and any growth in reporting. Error 0.13: quarters scattered by 0.11 in 2024-25,
#   when there was no trend to speak of, plus a little for the 2025 base.
# [DATA->JUDGMENT] a second, independent count: health breaches of 500+ people reported to HHS were
#   699 in Jan-Oct 2026 against 690 a year before (HIPAA Journal), 1.03x the 2025 monthly average.
#   One sector with its own notice rules, so it gets a wide error, 0.20.
go_y, go_step, theta, sv = P5["go_y"], P5["go_step"], P5["theta"], P5["sv"]


def breach(per, go, f=F):
    x = f["omega"] * per["Ek"] + (1 - f["omega"]) * per["Ez"]
    return sv * x ** theta + (1 - sv) * go


def notices(months, reporting=True, f=F):
    """Breach notices logged per month, 2025 = 1, averaged over the given months since mid-2025."""
    xm, ix, tot = R["xm"], np.arange(N), 0.0
    for m in months:
        u = m + 0.5 - f["lag_n"]                       # when the break-in happened
        k = np.clip(u - 0.5, 0, 16.999)
        i = k.astype(int)
        x = (1 - (k - i)) * xm[i, ix] + (k - i) * xm[i + 1, ix]
        y = u / 11.5
        go = go_y ** np.clip(y, 0, 1) * go_step ** np.maximum(y - 1, 0)
        n = sv * x ** theta + (1 - sv) * go
        tot = tot + n * (f["rep_n"] ** np.clip((m + 0.5 - 6) / 9, 0, 1) if reporting else 1)
    return tot / len(months)


OBS = [("zero-day exploitation, Jan-Aug", R["per"]["cal"]["Ez"], 1.375, 0.15),
       ("known-flaw exploitation, Jan-Aug", R["per"]["cal"]["Ek"], 2.80, 0.25),
       ("flaws found, Jan-Mar", R["per"]["q1"]["found"], 1.26, 0.20),
       ("flaws found, Apr-Jun", R["per"]["q2"]["found"], 1.72, 0.20),
       ("flaws found, Jul-Aug", R["per"]["ja"]["found"], 2.74, 0.20),
       ("flaws found, Sep-Nov", R["per"]["aut"]["found"], 4.09, 0.20),
       ("top-tier patches, Aug-Nov", R["late"], 8.0, 0.60),
       ("all exploitation, Sep-Nov", R["per"]["aut"]["A"], 2.35, 0.30),
       ("breach notices, Jan-Mar", notices(range(6, 9)), 774 / 830.25, 0.13),
       ("breach notices, Apr-Jun", notices(range(9, 12)), 1029 / 830.25, 0.13),
       ("breach notices, Jul-Sep", notices(range(12, 15)), 1266 / 830.25, 0.13),
       ("health breaches, Jan-Oct", notices(range(6, 16), reporting=False), 1.03, 0.20)]
logw = np.zeros(N)
for _, model, obs, sd in OBS:
    logw += -0.5 * ((np.log(np.maximum(model, 1e-9)) - np.log(obs)) / sd) ** 2
W = np.exp(logw - logw.max())
W /= W.sum()
ESS = 1 / np.sum(W ** 2)


def wq(x, q, w=None):
    w = W if w is None else w
    x = np.asarray(x, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), N - 1)])


def wm(x):
    return float(np.sum(W * x))


# ----------------------------------------------------------------- OUTCOMES
def drivers(res, f=F):
    per, d = res["per"], {}
    for p in PER:
        x = per[p]
        if p == "2025":
            one = np.ones(N)
            d[p] = dict(A=one, B=one, gs=one, gout=one, care=one, dev=one, ot=one, Eleg=one, Ek=one)
            continue
        prev = PER[PER.index(p) - 1]
        go = go_y * go_step ** (YEARS[p] - 1)
        gs = P5["gs_y"] if p == "ytd" else d[prev]["gs"] * P5["gs_step"] * (x["A"] / per[prev]["A"]) ** P5["eps_s"]
        d[p] = dict(A=x["A"], B=breach(x, go, f), gs=gs,
                    gout=x["load"] ** f["e_load"] * P5["absorb"] ** YEARS[p],
                    care=x["A"] ** P5["k_care"], dev=x["Eleg"] ** P5["k_dev"],
                    ot=x["Eleg"] ** P5["k_ot"], Eleg=x["Eleg"], Ek=x["Ek"])
    return d


def individual(d):
    b, fc = s1.base, {}
    fc["breach_notice"] = 1 - (1 - b["breach_notice"]) ** d["B"]
    fc["card_fraud"] = np.clip(b["card_fraud"] * d["B"] ** P5["e_f"], 0, .99)
    fc["account_takeover"] = np.clip(b["account_takeover"] * d["B"] ** P5["e_f"] * d["gs"] ** 0.5, 0, .99)
    fc["scam_loss"] = np.clip(b["scam_loss"] * d["gs"] * d["B"] ** (0.5 * P5["e_f"]), 0, .99)
    fc["serious_outage"] = 1 - (1 - s1.outage_hit * s1.outage_conseq_share) ** (s1.outage_events0 * d["gout"])
    fc["care_disrupted"] = np.clip(b["care_disrupted"] * d["care"], 0, .99)
    fc["home_device"] = np.clip(b["home_device_compromised"] * d["dev"], 0, .99)
    miss = np.ones(N)
    for k in ("scam_loss", "account_takeover", "serious_outage", "care_disrupted"):
        miss *= 1 - fc[k]
    fc["harm_ex_utilities"] = 1 - miss
    return fc


def sectors(p, D):
    d, out = D[p], {}
    for k in ("internet", "banking"):
        c, a = S[k]["change"], S[k]["attack"]
        other = np.maximum(1 - c - a, 0)
        out[k] = s3.simulate([S[k]["lam0"] * c * d["gout"], S[k]["lam0"] * a * d["Ek"] ** theta,
                              S[k]["lam0"] * other], S[k])
    wmult = 1.0 if p == "2025" else P5["water_y"] * (
        1 if p == "ytd" else P5["water_geo"] * (d["Eleg"] / D["ytd"]["Eleg"]) ** P5["k_water"])
    out["water"] = s3.simulate([S["water"]["lam0"] * wmult], S["water"])
    lam_p = np.zeros(N) if p == "2025" else S["power"]["lam1"] * (d["Eleg"] / D["next"]["Eleg"]) ** P5["k_power"]
    out["power"] = s3.simulate([lam_p], S["power"])
    out["fuel"] = s3.simulate([S["fuel"]["lam0"] * d["ot"]], S["fuel"])
    out["banking_total"] = 1 - (1 - out["banking"]["p"]) * (1 - out["internet"]["p"]) ** P5["s_ib"]
    return out


D = drivers(R)
IND = {p: individual(D[p]) for p in PER}
SEC = {p: sectors(p, D) for p in PER}
for p in PER:
    miss = 1 - IND[p]["harm_ex_utilities"]
    for k in ("water", "power", "fuel"):
        miss = miss * (1 - SEC[p][k]["p"])
    IND[p]["any_serious_harm"] = 1 - miss

# ------------------------------------------------------------------- REPORT
print(f"{N:,} draws, calibrated on {len(OBS)} 2026 observations. Effective sample size {ESS:,.0f}.\n")
print("Calibration fit (weighted median of the model vs observed):")
for name, model, obs, sd in OBS:
    print(f"  {name:34s} observed {obs:5.2f}x   model {wq(model,50):5.2f}x  ({wq(model,10):.2f}-{wq(model,90):.2f})")

print("\nWhat the 2026 data did to the uncertain inputs (median and 80% range, before -> after):")
flat = np.full(N, 1 / N)
for k, name in (("U_T0", "pool depth, top-tier (years)"), ("U_O0", "pool depth, other (years)"),
                ("U_L0", "pool depth, legacy (years)"), ("x_T", "scan intensity, top-tier"),
                ("x_O", "scan intensity, other"), ("cap_O", "fix capacity, other (x 2025)"),
                ("s_T", "top-tier share of patches"), ("u_n", "attacker uplift, known flaws"),
                ("u_z", "attacker uplift, zero-days")):
    print(f"  {name:32s} {wq(F[k],50,flat):6.2f} ({wq(F[k],10,flat):.2f}-{wq(F[k],90,flat):.2f})  ->  "
          f"{wq(F[k],50):6.2f} ({wq(F[k],10):.2f}-{wq(F[k],90):.2f})")

hdr = f"  {'':42s}" + "".join(f"{LABEL[p]:>21s}" for p in PER)
rng_s = lambda x: f"{wq(x,50):.2f} ({wq(x,10):.2f}-{wq(x,90):.2f})"
pct_s = lambda x: f"{100*wq(x,50):.1f}% ({100*wq(x,10):.0f}-{100*wq(x,90):.0f})"


def row(label, f_):
    print(f"  {label:42s}" + "".join(f"{f_(p):>21s}" for p in PER))


print("\n=== Stocks at the end of each period (share of the 2025 level)\n" + hdr)
row("Latent flaws left, top-tier code", lambda p: rng_s(R["snap"][p]["UT"]))
row("Latent flaws left, other maintained", lambda p: rng_s(R["snap"][p]["UO"]))
row("Latent flaws left, legacy", lambda p: rng_s(R["snap"][p]["UL"]))
row("Found-but-unfixed backlog, other maint.", lambda p: rng_s(R["snap"][p]["KO"]))
row("  same, in thousands of findings", lambda p: f"{wq(R['snap'][p]['KO_yr'],50)*CVE_2025/1e3:.0f} "
    f"({wq(R['snap'][p]['KO_yr'],10)*CVE_2025/1e3:.0f}-{wq(R['snap'][p]['KO_yr'],90)*CVE_2025/1e3:.0f})")
row("Known unfixed flaws, legacy", lambda p: rng_s(R["snap"][p]["KL"]))
print("  Check, not used in calibration: Glasswing's public ledger alone listed ~38 thousand findings in"
      "\n  Nov 2026 with 217 marked fixed. Findings are not CVEs, so this is an order-of-magnitude check.")

print("\n=== Flows and exploitation (2025 = 1), period averages\n" + hdr)
for k, name in (("found", "Flaws found (CVE-like)"), ("fixT", "Patches shipped, top-tier"), ("patch", "Patches shipped, all"),
                ("load", "Patch load people must absorb"), ("Ez", "Zero-day exploitation"),
                ("Ek", "Known-flaw exploitation"), ("Eleg", "  legacy exploitation alone"),
                ("A", "Attack index")):
    row(name, lambda p, k=k: rng_s(R["per"][p][k]))
print(f"  {'Attack index in stage 5 (no flaw stock)':42s}{'1.00':>21s}"
      f"{s5.wq(s5.DRV['ytd']['A'],50):>21.2f}{s5.wq(s5.DRV['next']['A'],50):>21.2f}{'-':>21s}")
row("Organisations breached", lambda p: rng_s(D[p]["B"]))
row("Major-outage rate", lambda p: rng_s(D[p]["gout"]))
print("  Where known-flaw exploitation comes from (share of the total):")
for k, name in (("EkT", "    top-tier patches not yet deployed"), ("EkO", "    other code: undeployed + leaked backlog"),
                ("EkL", "    legacy, never fixed")):
    row(name, lambda p, k=k: f"{100*wm(R['per'][p][k])/sum(wm(R['per'][p][j]) for j in ('EkT','EkO','EkL')):.0f}%")

print("\n=== Per US adult, per year\n" + hdr)
for k, name in (("any_serious_harm", "At least one serious harm"), ("serious_outage", "Serious outage"),
                ("card_fraud", "Fraudulent card charge"), ("account_takeover", "Account taken over"),
                ("scam_loss", "Loses money to a scam"), ("home_device", "Home device compromised"),
                ("care_disrupted", "Care disrupted")):
    row(name, lambda p, k=k: pct_s(IND[p][k]))
row("Internet down 4h+", lambda p: pct_s(SEC[p]["internet"]["p"]))
row("Banking down 4h+ (with cascade)", lambda p: pct_s(SEC[p]["banking_total"]))
for k in ("fuel", "water", "power"):
    row(f"{k.capitalize()} affected: 1 in", lambda p, k=k: "-" if wm(SEC[p][k]["p"]) == 0 else f"{1/wm(SEC[p][k]['p']):,.0f}")
print(f"  {'Stage 5 serious harm, year to Nov 2027':42s}{'':>21s}{'':>21s}"
      f"{100*s5.wq(s5.IND['next']['any_serious_harm'],50):>20.1f}%")

print("\n=== Has the patch wave peaked?")
for label, tp in (("Patch load people absorb", R["t_peak"]), ("Top-tier patches shipped", R["tT_peak"])):
    print(f"  {label:26s} peaked before Dec 2026: {100*wm(tp < 17):.0f}%   before Dec 2027: {100*wm(tp < 29):.0f}%"
          f"   still rising at Nov 2028: {100*wm(tp >= 40):.0f}%")

print("\n=== Does pool depth matter? Calibrated draws split into the shallowest and deepest third")
print(f"  {'':34s} {'attack 27':>10s} {'attack 28':>10s} {'zero-day 28':>12s} {'load 28':>8s} {'harm 27':>8s} {'harm 28':>8s}")
depth = np.log(F["U_T0"]) + np.log(F["U_O0"]) + np.log(F["U_L0"])
lo3, hi3 = wq(depth, 33.3), wq(depth, 66.7)
for name, m in (("shallowest third", depth <= lo3), ("deepest third", depth >= hi3)):
    w_ = np.where(m, W, 0)
    g = lambda x: wq(x, 50, w_)
    print(f"  {name:34s} {g(R['per']['next']['A']):9.2f}x {g(R['per']['after']['A']):9.2f}x "
          f"{g(R['per']['after']['Ez']):11.2f}x {g(R['per']['after']['load']):7.2f}x "
          f"{100*g(IND['next']['any_serious_harm']):7.1f}% {100*g(IND['after']['any_serious_harm']):7.1f}%")

# quarterly trace for charts
months = [3 * i for i in range(len(R["trace"]["A"]))]
TR = {k: dict(p10=[wq(v, 10) for v in R["trace"][k]], p50=[wq(v, 50) for v in R["trace"][k]],
              p90=[wq(v, 90) for v in R["trace"][k]]) for k in TRACE}
print("\n=== Quarterly path, weighted medians (month 0 = mid-2025, 17 = now)")
print("  month " + "".join(f"{m:7d}" for m in months))
for k in TRACE:
    print(f"  {k:6s}" + "".join(f"{v:7.2f}" for v in TR[k]["p50"]))


# ---- scenarios: rerun the dynamics with a lever changed from now on, same calibration weights
def alt(label, e_load=None, **change):
    f2 = dict(F)
    f2.update(change)
    r = simulate(F, f2)
    fd = dict(F, e_load=e_load) if e_load is not None else F
    d = drivers(r, fd)
    i2, i3 = individual(d["next"]), individual(d["after"])
    print(f"  {label:46s} {wq(r['per']['next']['A'],50):6.2f}x {wq(r['per']['after']['A'],50):6.2f}x "
          f"{wq(r['per']['after']['Ez'],50):6.2f}x {wq(r['per']['after']['Ek'],50):6.2f}x "
          f"{wq(d['next']['gout'],50):6.2f}x {wq(d['after']['gout'],50):6.2f}x "
          f"{100*wq(i2['harm_ex_utilities'],50):6.1f}% {100*wq(i3['harm_ex_utilities'],50):6.1f}%")
    return r


if not os.environ.get("QUICK"):
    print("\n=== What changes the path from here (medians; levers change from Dec 2026)")
    print(f"  {'scenario':46s} {'attack':>7s} {'attack':>7s} {'0-day':>7s} {'known':>7s} {'outage':>7s} {'outage':>7s} {'harm':>7s} {'harm':>7s}")
    print(f"  {'':46s} {'2027':>7s} {'2028':>7s} {'2028':>7s} {'2028':>7s} {'2027':>7s} {'2028':>7s} {'2027':>7s} {'2028':>7s}")
    alt("central case")
    alt("AI code volume stops growing now", g_code=np.zeros(N))
    alt("AI-written code twice as flawed", d_ai=F["d_ai"] * 2)
    alt("strong pre-ship scanning everywhere", ps_T=np.full(N, 0.9), ps_O=np.full(N, 0.9))
    alt("long tail scanned as hard as top tier", x_O=np.maximum(F["x_T"], F["x_O"]))
    alt("long-tail fix capacity tripled", cap_O=F["cap_O"] * 3)
    alt("  both of the above", x_O=np.maximum(F["x_T"], F["x_O"]), cap_O=F["cap_O"] * 3)
    alt("patches deployed four times faster", s_max=np.full(N, 3.0))
    alt("  all three: scan, fix, deploy", x_O=np.maximum(F["x_T"], F["x_O"]), cap_O=F["cap_O"] * 3,
        s_max=np.full(N, 3.0))
    alt("legacy retired twice as fast", retire=np.full(N, 2.0))
    alt("outage sensitivity as in stage 5 (0.3-0.8)", e_load=P5["e_load"])

json.dump(dict(
    ess=ESS, months=months, trace=TR,
    attack={p: [wq(R["per"][p]["A"], q) for q in (10, 50, 90)] for p in PER},
    harm={p: [wq(IND[p]["any_serious_harm"], q) for q in (10, 50, 90)] for p in PER},
), open("flaw_stock_results.json", "w"), indent=1)
