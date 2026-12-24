"""
Stage 9: one coupled model.

Stages 1-8 run in sequence and pass results forward. Here the stocks feed each other month
by month from today (Nov 2026) to Nov 2028. History up to today is stage 7's calibrated
flaw-stock model, unchanged, so every switch below acts on the forecast only.

Stocks that now interact
  flaws          latent / found / patched-but-undeployed / legacy (stage 7)
  capacity       defenders' capacity to absorb change; worn down by patches and incidents
  criminal       criminal capital; revenue buys tooling that loosens the cash-out limit
  access         footholds banked by break-ins; raise the odds and size of state events
  data           stolen personal data not yet used; AI makes it cheap to mine
  buffers        stock, responders and alternatives; drawn down by incidents
  agents         AI agents holding credentials; a way in that has no patch
  maintainers    share of open-source code abandoned as reports outrun maintainers

Event classes added
  worm           a self-spreading attack that hits every sector at once
  precaution     services switched off because a critical flaw was announced
  state          flare-up or crisis (stage 6), now fed by banked access and by "use it or lose it"

Other additions: AI lift on break-ins that use no software flaw, third-party breaches,
attacker motive mix, a regime in which defence automates absorption, harm net of
reimbursement, non-money harm, and a separate line for children.

Each addition has a switch. With every switch off the model reproduces stages 7 + 8 + 6.
Run:  python3 coupled_mc.py     (needs the stage 1-8 scripts alongside; takes ~6 minutes)
      FAST=1 skips the one-at-a-time tests.
"""
import contextlib
import io
import json
import os
import numpy as np

os.environ.setdefault("QUICK", "1")
with contextlib.redirect_stdout(io.StringIO()):
    import goods_stock_mc as s8

s7 = s8.s7
s1, P5, F, AI = s7.s1, s7.P5, s7.F, s7.AI
N, PER, LABEL, WIN, YEARS = s7.N, s7.PER, s7.LABEL, s7.WIN, s7.YEARS
W = s8.W
T_NOW, DT, T_END = 17.0, 0.25, 41
# [JUDGMENT] average capacity cannot fall by more than half in two years (stage 2 allowed 0.3)
CAP_FLOOR = 0.5
# test switch: hold AI capability at today's level (2026 as a one-off step, not an acceleration)
FREEZE = False
# recorder for scorecard.py: set to a dict to collect monthly averages; it never feeds back into the run
MONTHLY = None
prm = np.random.default_rng(s1.SEED + 9)
one, zero = np.ones(N), np.zeros(N)


def U(lo, hi):
    return prm.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return prm.lognormal(mu, sigma, N)


def logistic(x):
    return 1 / (1 + np.exp(-x))


# ------------------------------------------------------------------ INPUTS
K = dict(
    # --- capacity (stage 2, loop B: same ranges, per quarter)
    eps=U(0.02, 0.08), iota=U(0.00, 0.06), a_o=U(0.5, 1.5), a_b=U(0.5, 1.5),
    a_d=U(0.5, 1.5),                 # [JUDGMENT] deployment slows as capacity is lost
    # --- whiplash (stage 2, loop A, simplified): outage clusters trigger rushed patching
    k_w=U(0.0, 1.0), rush_out=U(0.2, 0.6), rush_dep=U(0.1, 0.4),
    # --- criminal capital (stage 2, loop C ranges)
    rho=U(0.10, 0.50), lam_c=U(0.25, 0.50),
    k_th=U(0.0, 2.0),                # [JUDGMENT] capital loosens the cash-out limit on break-ins
    k_e=U(0.0, 1.0),                 # [JUDGMENT] ... and on the use of stolen data
    k_gs=U(0.0, 1.0),                # [JUDGMENT] ... and scales scams
    # --- stored access
    d_a=U(0.03, 0.12),               # [DATA->JUDGMENT] share of footholds found and evicted per month
    k_acc=U(0.0, 0.5), k_sev=U(0.0, 0.5),   # [JUDGMENT] effect on odds and size of state events
    # [JUDGMENT] use it or lose it: odds rise as top-tier flaws drain. Kept small: disruptive
    #   use follows politics more than the shelf life of an exploit.
    u_l=U(0.0, 0.6),
    # --- state layer (stage 6 priors and results)
    w_deesc=U(0.10, 0.30), w_flare=U(0.15, 0.45), w_crisis=lognorm(0.005, 0.05),
    h_flare=U(0.005, 0.025), h_crisis=U(0.15, 0.40),
    # --- stolen data
    data0=lognorm(3, 12),            # [JUDGMENT] usable stolen data today, in years of 2025 breach flow
    d_d=U(0.10, 0.30),               # [JUDGMENT] share going stale per year
    # [JUDGMENT] how far automation raises the rate at which it is mined. Kept moderate: the
    #   tools have existed since 2023 and reported fraud has grown ~15% a year, not exploded.
    xi=lognorm(0.2, 3.0),
    w_d=U(0.2, 0.6),                 # [JUDGMENT] share of fraud that draws on old data
    # --- AI agents. [DATA] prompt injection went operational in 2026; no CVEs, no clean patch;
    #     one payload compromised three vendors at once.
    a_now=U(0.15, 0.40), a_max=U(0.60, 0.90), tau_ag=U(8, 30),
    g_ag=lognorm(0.1, 1.5),          # [JUDGMENT] lift on break-ins per unit of agent adoption
    g_acc=U(0.0, 0.5),               # [JUDGMENT] agent mistakes add to change failures
    # --- break-ins that use no software flaw. [DATA] DBIR 2026: 69% of breaches; voice and
    #     SMS lures succeed 40% more often than email. The pipeline held these at 1.11x.
    #     [JUDGMENT] lift kept moderate: US breach counts were up ~20% in Jan-Sep 2026.
    g_se=lognorm(0.05, 0.8),
    k3=U(0.0, 0.25),                 # [DATA->JUDGMENT] third-party share rose from 30% to 48% in a year
    # --- worms. [DATA] roughly one global outbreak per 5-10 years; an AI-driven adaptive worm
    #     running on an open-weight model was demonstrated in June 2026.
    lam_w=lognorm(0.03, 0.30), k_wm=U(0.3, 1.0), c_ag=U(0.0, 1.0),
    # [JUDGMENT] share of adults seriously harmed by one. Anchor: the July 2024 faulty-update
    #   outage (not an attack) grounded flights and hospitals for perhaps 1-2% of adults.
    p_w=np.minimum(lognorm(0.005, 0.08), 0.5),
    sh_c=U(0.05, 0.20), sh_b=U(0.20, 0.50),     # [JUDGMENT] shock to capacity and buffers
    # --- precautionary shutdowns. [DATA] 21 Oct 2026: platforms and government portals in
    #     several countries switched off for hours over one pair of flaws.
    rho_p=U(0.0, 0.10), fear=U(0.1, 0.5),
    # --- maintainers. [DATA] 2026: curl, HackerOne's Internet Bug Bounty, Node.js and Google's
    #     open-source programme ended or paused intake.
    q_m=U(0.0, 0.08), leak_ab=U(0.1, 0.5),
    # --- buffers
    r_b=U(0.10, 0.30), d_b=U(0.02, 0.10), k_buf=U(1.0, 3.0), k_bo=U(0.0, 1.0),
    # --- motive mix: cheaper tools bring in actors who ignore the usual restraint
    b_entry=U(0.05, 0.25), mu=U(0.0, 0.5),
    # --- defence automation regime [JUDGMENT throughout]
    p_win=U(0.10, 0.40), m_w=U(3, 24),
    # --- harm accounting
    r_scam=U(0.05, 0.25), r_ato=U(0.5, 0.9),    # [DATA->JUDGMENT] share of victims made whole
    base_x=lognorm(0.003, 0.02),     # [JUDGMENT, placeholder] extortion or harassment using stolen or faked material
    base_ch=lognorm(0.002, 0.015),   # [JUDGMENT, placeholder] the same, per child
    e_x=U(0.3, 0.8),
)
SWITCHES = dict(cap="Absorption spiral (capacity, rushed patching)", crim="Money spiral (criminal capital)",
                buf="Buffer spiral", access="Stored access, use it or lose it", data="Stolen-data stock",
                agents="AI agents as a way in", se="AI on non-flaw break-ins, third parties",
                worm="Self-spreading attacks", prec="Precautionary shutdowns", maint="Maintainers quitting",
                motive="Attacker motive mix", defence="Defence automates absorption")
# random numbers fixed across runs, so switching something off changes only that thing
R_ = dict(worm=prm.random((24, N), dtype=np.float32), reg=prm.random((2, N)), off=prm.integers(0, 12, (2, N)),
          win=prm.random(N) < K["p_win"])

util7 = {p: 1 - (1 - s7.SEC[p]["water"]["p"]) * (1 - s7.SEC[p]["power"]["p"]) * (1 - s7.SEC[p]["fuel"]["p"]) for p in PER}
supply8 = {p: 1 - (1 - s8.HEAD[p]["new"]) / (1 - s8.HEAD[p]["old"]) for p in PER}
S7KEYS = ("Ez", "Ek", "A", "load", "Eleg")
MKEYS = ("mBv", "mBo", "m3", "theta", "ef", "mgout", "mmot", "mgs", "use", "bufs", "bufo", "rdef")


def simulate(sw):
    """One run from mid-2025 to Nov 2028. sw: dict of switches (missing = on)."""
    on = lambda k: sw.get(k, True)
    f, ai = F, AI
    theta0, sv, ef0 = P5["theta"], P5["sv"], P5["e_f"]

    def tau(x):
        return np.where(x <= T_NOW, x, T_NOW + ai["pace"] * (x - T_NOW))

    def caps(t):
        cost = (ai["eff"] / ai["hw"]) ** (t / 12)
        s_d = logistic((tau(t - ai["d_adopt"]) - ai["m50d"]) / ai["wd"])
        lag_t = ai["lag"] * (1 - (1 - ai["lag_shrink"]) * np.clip((t - T_NOW) / 12, 0, 1))
        xa = tau(t - lag_t - ai["adopt"])
        return cost, s_d, logistic((xa - (ai["m50"] - f["dn"])) / ai["w"]), logistic((xa - (ai["m50"] + f["dz"])) / ai["w"])

    _, sd0, sn0, sz0 = caps(0.0)
    UT, UO, UL = f["U_T0"].copy(), f["U_O0"].copy(), f["U_L0"].copy()
    KT0, KO0 = f["tfix_T"] / 12, f["tfix_O"] / 12
    KT, KO = KT0.copy(), KO0.copy()
    P0 = f["tdep"] / 12
    PT, PO = P0.copy(), P0.copy()
    KL = one.copy()
    a_O = np.maximum(1 - f["a_T"] - f["a_L"], 0.05)
    b_O = np.maximum(1 - f["b_T"] - f["b_L"], 0.05)
    patch_prev = one.copy()
    # coupled stocks (all 1 today)
    CAP, CRIM, ACC, BUF, DAT = one.copy(), one.copy(), one.copy(), one.copy(), one.copy()
    AB, fear = zero.copy(), zero.copy()
    now, gout_prev = None, None
    hist_UT, hist_load = {}, {}
    acc = {w: {k: np.zeros(N) for k in S7KEYS + MKEYS} for w in ("ytd", "next", "after")}
    cnt = {w: 0 for w in acc}
    worms = {"next": np.zeros(N), "after": np.zeros(N)}
    regime = {"next": np.zeros(N, int), "after": np.zeros(N, int)}
    crisis_h = {"next": zero.copy(), "after": zero.copy()}
    snap = {}
    win = R_["win"] if on("defence") else np.zeros(N, bool)
    for step in range(int(round(T_END / DT))):
        t = step * DT
        m = t - T_NOW
        fwd = m >= 0
        month = int(round(t)) if abs(t - round(t)) < 1e-9 else None
        tc = min(t, T_NOW) if FREEZE else t
        cost, s_d, s_n, s_z = caps(tc)
        dcap = np.maximum(1 + ai["uplift_d"] * (s_d * cost ** ai["b_def"] * ai["ration"] ** (tc / 12) - sd0), 0.2)
        an = np.maximum(1 + f["u_n"] * (s_n * cost ** ai["b_att"] - sn0), 0.2)
        az = np.maximum(1 + f["u_z"] * (s_z * cost ** ai["b_att"] - sz0), 0.2)
        rdef = win * np.clip((m - K["m_w"]) / 12, 0, 1) if fwd else zero
        whip = (K["k_w"] * np.clip(gout_prev / now["gout"] - 1, 0, 1)) if (fwd and now and on("cap")) else zero
        # ---- flaw stocks (stage 7), with the couplings that act on them
        code = 1 + f["g_code"] * min(t, T_NOW) / 24 + f["g_code"] * max(t - T_NOW, 0) / 24   # as written in stage 7
        discT = np.maximum(1 + f["x_T"] * (dcap - 1), 0.2) * (UT / f["U_T0"]) / 12
        discO = np.maximum(1 + f["x_O"] * (dcap - 1), 0.2) * (UO / f["U_O0"]) / 12
        psT, psO = np.maximum(f["ps_T"] * s_d, 0.9 * rdef), np.maximum(f["ps_O"] * s_d, 0.9 * rdef)
        inT = f["i_T"] * (1 + (code - 1) * f["d_ai"] * (1 - psT)) / 12
        inO = f["i_O"] * (1 + (code - 1) * f["d_ai"] * (1 - psO)) / 12
        grow = 1 + f["g_fix"] * s_d
        fixT = np.minimum(KT / f["tfix_T"], f["cap_T"] * grow / 12)
        fixO = np.minimum(KO / f["tfix_O"], f["cap_O"] * (1 - AB) * grow / 12)
        tdep = f["tdep"] * patch_prev ** f["e_abs"] / (1 + f["s_max"] * np.clip(m / 12, 0, 1))
        if fwd:
            tdep = tdep * (CAP ** -K["a_d"] if on("cap") else 1.0) * (1 - K["rush_dep"] * whip) / (1 + 3 * rdef)
        tdep = np.maximum(tdep, 0.25)
        gL = (1 - f["a_sh"]) * (1 + f["eps_L"] * (dcap - 1)) + f["a_sh"] * az
        inL = f["i_L"] * (1 + (code - 1) * f["d_ai"] * f["unmaint"]) / 12
        fT, fO = fixT * 12, fixO * 12
        patch = f["s_T"] * fT + (1 - f["s_T"]) * fO
        load = f["lam_T"] * fT + (1 - f["lam_T"]) * fO
        poolT = (UT + KT) / (f["U_T0"] + KT0)
        poolO = (UO + KO) / (f["U_O0"] + KO0)
        Ez = az * (f["a_T"] * poolT + a_O * poolO + f["a_L"] * UL / f["U_L0"])
        Ek = an * (f["b_T"] * PT / P0 + b_O * (PO / P0 + f["lk"] * np.maximum(KO / KO0 - 1, 0)
                                               + AB * K["leak_ab"] * KO / KO0) + f["b_L"] * KL)
        A = 0.76 * Ez + 0.24 * Ek
        Eleg = an * KL
        # ---- drivers this month, relative to 2025
        yrs = t / 11.5
        go_t = s7.go_y ** min(yrs, 1.0) * s7.go_step ** max(yrs - 1, 0.0)
        x = f["omega"] * Ek + (1 - f["omega"]) * Ez
        if fwd and now is None:
            now = dict(A=A.copy(), Ek=Ek.copy(), KO=KO.copy(), patch=patch.copy(), cost=cost.copy(), s_n=s_n.copy(),
                       B=sv * x ** theta0 + (1 - sv) * go_t, gout=load ** f["e_load"] * P5["absorb"] ** yrs)
            gout_prev = now["gout"].copy()
        if fwd:
            a_t = K["a_now"] + (K["a_max"] - K["a_now"]) * (1 - np.exp(-m / K["tau_ag"]))
            da = (a_t - K["a_now"]) if on("agents") else zero
            dsn = np.maximum(s_n - now["s_n"], 0)
            theta = 1 - (1 - theta0) * np.exp(-K["k_th"] * np.maximum(CRIM - 1, 0)) if on("crim") else theta0
            ef = 1 - (1 - ef0) * np.exp(-K["k_e"] * np.maximum(CRIM - 1, 0)) if on("crim") else ef0
            mBv = CAP ** -K["a_b"] if on("cap") else one
            mBo = (1 + K["g_se"] * dsn if on("se") else one) * (1 + K["g_ag"] * da) * (1 - 0.5 * rdef)
            m3 = 1 + K["k3"] * m / 12 if on("se") else one
            B_t = sv * x ** theta * mBv + (1 - sv) * go_t * mBo
            prec = (K["rho_p"] * np.maximum(patch - now["patch"], 0) + fear) if on("prec") else zero
            mgout = ((CAP ** -K["a_o"] if on("cap") else one) * (1 + K["rush_out"] * whip) * (1 + prec)
                     * (1 + K["g_acc"] * da) * (1 - 0.5 * rdef))
            gout_t = load ** f["e_load"] * P5["absorb"] ** yrs * mgout
            mmot = 1 + K["mu"] * ((cost / now["cost"]) ** K["b_entry"] - 1) if on("motive") else one   # cost = efficiency gain
            mgs = (CRIM ** K["k_gs"] if on("crim") else one) * (1 - 0.4 * rdef)
            use = (1 + K["xi"] * dsn) * DAT if on("data") else one
            gs_rel = P5["gs_step"] ** (m / 11.5) * (A / now["A"]) ** P5["eps_s"] * mgs
            q_rel = B_t * m3 / now["B"] * use ** K["w_d"]
            bufs = BUF ** -K["k_buf"] if on("buf") else one
            bufo = BUF ** -K["k_bo"] if on("buf") else one
            # ---- coupled stocks
            load_idx = 0.5 * gout_t + 0.5 * B_t
            if month is not None:
                hist_load[month] = load_idx.astype(np.float32)
            lag = hist_load.get(int(np.floor(t)) - 9, hist_load[int(T_NOW)])
            if on("cap"):
                CAP = CAP * (1 - K["eps"] / 3 * np.maximum(load_idx - 1, 0) * DT) \
                          * (1 + K["iota"] / 3 * np.maximum(lag - 1, 0) * DT) + 0.02 * rdef * DT
                CAP = np.clip(CAP, CAP_FLOOR, 1.5)
            if on("crim"):
                rev = 0.5 * gs_rel + 0.5 * q_rel ** ef0
                CRIM = CRIM + K["lam_c"] / 3 * DT * (rev ** K["rho"] - CRIM)
            if on("access"):
                ACC = ACC + DT * K["d_a"] * (B_t / now["B"] - CAP * ACC)
            if on("data"):
                DAT = DAT + DT / 12 * (B_t * m3 / K["data0"] - K["d_d"] * DAT)
            if on("maint"):
                AB = AB + DT / 12 * K["q_m"] * np.clip(KO / now["KO"] - 1, 0, 3) * (1 - AB)
            if on("buf"):
                inc = np.maximum(0.5 * gout_t / now["gout"] + 0.5 * B_t / now["B"] - 1, 0)
                BUF = np.clip(BUF + DT * (K["r_b"] * (1 - BUF) - K["d_b"] * inc * BUF), 0.2, 1.0)
            fear = fear * np.exp(-DT / 6)
            gout_prev = gout_t
            # ---- discrete events, once a month
            if month is not None and month < T_END:
                yr = 0 if m < 12 else 1
                pname = ("next", "after")[yr]
                mi = int(round(m))
                if mi in (0, 12):                                   # this year's state regime
                    drained = np.maximum(hist_UT.get(month - 12, UT) - UT, 0) / f["U_T0"]
                    mod = ACC ** K["k_acc"] * (1 + K["u_l"] * drained) if on("access") else one
                    wc, wf = K["w_crisis"] * mod, K["w_flare"] * mod
                    scale = np.minimum(0.9 / (wc + wf), 1.0)
                    wc, wf = wc * scale, wf * scale
                    u = R_["reg"][yr]
                    regime[pname] = np.where(u < wc, 2, np.where(u < wc + wf, 1, 0))
                hit_c = (regime[pname] == 2) & (R_["off"][yr] == mi - 12 * yr)
                if hit_c.any():
                    crisis_h[pname] = np.where(hit_c, np.minimum(K["h_crisis"] * (ACC ** K["k_sev"] if on("access") else 1.0), 0.8),
                                               crisis_h[pname])
                    if on("cap"):
                        CAP = np.where(hit_c, CAP * (1 - K["sh_c"]), CAP)
                    if on("buf"):
                        BUF = np.where(hit_c, BUF * (1 - K["sh_b"]), BUF)
                    fear = np.where(hit_c, fear + K["fear"], fear)
                if on("worm") and mi < 24:
                    lam = K["lam_w"] * (Ek / now["Ek"]) ** K["k_wm"] * (1 + K["c_ag"] * da)
                    hit_w = R_["worm"][mi] < lam / 12
                    worms[pname] = worms[pname] + hit_w
                    if on("cap"):
                        CAP = np.where(hit_w, CAP * (1 - K["sh_c"]), CAP)
                    if on("buf"):
                        BUF = np.where(hit_w, BUF * (1 - K["sh_b"]), BUF)
                    fear = np.where(hit_w, fear + K["fear"], fear)
        if month is not None and month >= 5:
            hist_UT[month] = UT.astype(np.float32)
        for w_, (lo, hi) in WIN.items():
            if w_ in acc and lo <= t < hi:
                for k, v in (("Ez", Ez), ("Ek", Ek), ("A", A), ("load", load), ("Eleg", Eleg)):
                    acc[w_][k] += v
                if fwd:
                    for k, v in (("mBv", mBv), ("mBo", mBo), ("m3", m3), ("theta", theta), ("ef", ef), ("mgout", mgout),
                                 ("mmot", mmot), ("mgs", mgs), ("use", use), ("bufs", bufs), ("bufo", bufo), ("rdef", rdef)):
                        acc[w_][k] += v
                cnt[w_] += 1
        if MONTHLY is not None and t < 29:
            rec = dict(found=(f["s_T"] * discT + (1 - f["s_T"]) * discO) * 12, A=A, B=B_t * m3 if fwd else sv * x ** theta0 + (1 - sv) * go_t,
                       gout=gout_t if fwd else load ** f["e_load"] * P5["absorb"] ** yrs)
            mrec = MONTHLY.setdefault(int(t), {k: np.zeros(N) for k in rec})
            for k, v in rec.items():
                mrec[k] += v * DT
        # ---- update flaw stocks
        UT = np.maximum(UT + (inT - discT) * DT, 0)
        UO = np.maximum(UO + (inO - discO) * DT, 0)
        KT = np.maximum(KT + (discT - fixT) * DT, 0)
        KO = np.maximum(KO + (discO - fixO) * DT, 0)
        PT = np.maximum(PT + (fixT - PT / tdep) * DT, 0)
        PO = np.maximum(PO + (fixO - PO / tdep) * DT, 0)
        KL = KL + f["repl"] * (gL * UL / f["U_L0"] - KL) * DT
        UL = np.maximum(UL + (inL - gL * (UL / f["U_L0"]) / 12) * DT, 0)
        patch_prev = np.maximum(patch, 0.2)
        for name, end in (("next", 29), ("after", 41)):
            if abs(t + DT - end) < 1e-9:
                snap[name] = dict(CAP=CAP.copy(), CRIM=CRIM.copy(), ACC=ACC.copy(), BUF=BUF.copy(), AB=AB.copy(),
                                  DAT=DAT.copy(), UT=UT / f["U_T0"], PT=PT / P0)
    per = {w_: {k: acc[w_][k] / cnt[w_] for k in acc[w_]} for w_ in acc}
    return outcomes(per, worms, regime, crisis_h, snap)


def outcomes(per, worms, regime, crisis_h, snap):
    """Turn period averages into per-adult outcomes, using the same formulas as stage 7."""
    b, out, gs_prev, A_prev = s1.base, {}, None, None
    for p in ("ytd", "next", "after"):
        x, fw = per[p], p != "ytd"
        g = lambda k, d=1.0: x[k] if fw else d
        theta = g("theta", P5["theta"])
        ef = g("ef", P5["e_f"])
        go = s7.go_y * s7.go_step ** (YEARS[p] - 1)
        B = P5["sv"] * (F["omega"] * x["Ek"] + (1 - F["omega"]) * x["Ez"]) ** theta * g("mBv") + (1 - P5["sv"]) * go * g("mBo")
        Bx = B * g("m3")
        Q = Bx * g("use") ** K["w_d"]
        gs = P5["gs_y"] if p == "ytd" else gs_prev * P5["gs_step"] * (x["A"] / A_prev) ** P5["eps_s"]
        gs_prev, A_prev = gs, x["A"]
        gsc = gs * g("mgs")
        gout = x["load"] ** F["e_load"] * P5["absorb"] ** YEARS[p] * g("mgout")
        o = dict(B=B, Q=Q, gs=gsc, gout=gout, A=x["A"], Ek=x["Ek"], Bx=Bx, load=x["load"])
        o["scam"] = np.clip(b["scam_loss"] * gsc * Q ** (0.5 * ef), 0, .99)
        o["ato"] = np.clip(b["account_takeover"] * Q ** ef * gsc ** 0.5, 0, .99)
        o["card"] = np.clip(b["card_fraud"] * Q ** ef, 0, .99)
        o["notice"] = 1 - (1 - b["breach_notice"]) ** Bx
        conseq = np.minimum(s1.outage_hit * s1.outage_conseq_share * g("bufo"), 0.9)
        o["outage"] = 1 - (1 - conseq) ** (s1.outage_events0 * gout)
        o["care"] = np.clip(b["care_disrupted"] * x["A"] ** P5["k_care"] * g("mmot"), 0, .99)
        o["device"] = np.clip(b["home_device_compromised"] * x["Eleg"] ** P5["k_dev"], 0, .99)
        ratio = (x["Eleg"] / s7.R["per"][p]["Eleg"]) ** P5["k_ot"] * g("mmot")
        o["util"] = 1 - (1 - util7[p]) ** ratio
        o["supply"] = 1 - (1 - supply8[p]) ** g("bufs")
        if fw:
            o["state"] = np.where(regime[p] == 2, crisis_h[p], np.where(regime[p] == 1, K["h_flare"], 0.0))
            o["worm"] = 1 - (1 - K["p_w"] * (1 - 0.5 * x["rdef"])) ** worms[p]
            o["regime"], o["worms"] = regime[p], worms[p]
            o.update({k: v for k, v in snap[p].items()})
        else:
            o["state"] = o["worm"] = zero
        chans = ("scam", "ato", "outage", "care", "util", "supply", "state", "worm")
        miss = one.copy()
        for c in chans:
            miss = miss * (1 - o[c])
        o["head"] = 1 - miss
        net = one.copy()
        for c in chans:
            r = K["r_scam"] if c == "scam" else K["r_ato"] if c == "ato" else 0.0
            net = net * (1 - o[c] * (1 - r))
        o["net"] = 1 - net
        o["nonmoney"] = np.clip(K["base_x"] * Q ** K["e_x"] * gsc ** 0.5, 0, .99)
        o["child"] = np.clip(K["base_ch"] * Q ** K["e_x"] * gsc ** 0.5, 0, .99)
        o["ext"] = 1 - (1 - o["head"]) * (1 - o["nonmoney"])
        out[p] = o
    return out


def wm(x):
    return float(np.sum(W * x))


def wq(x, q):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x)
    c = np.cumsum(W[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), N - 1)])


fmt = lambda x: f"{100 * wq(x, 50):.1f}% ({100 * wq(x, 10):.0f}-{100 * wq(x, 90):.0f})"

if __name__ == "__main__":
    OFF = simulate({k: False for k in SWITCHES})
    ON = simulate({})
    h25 = s8.HEAD["2025"]["new"]

    print(f"{N:,} draws, weights from stages 7 and 8.\n")
    print("Check: with every switch off the model should match stages 7 + 8 (before the state layer).")
    for p in ("ytd", "next", "after"):
        ref = s8.HEAD[p]["new"]
        mine = 1 - (1 - OFF[p]["head"]) / (1 - OFF[p]["state"])
        print(f"  {LABEL[p]:18s} stages 7+8 {100*wq(ref,50):.2f}%   coupled model, switches off {100*wq(mine,50):.2f}%"
              f"   largest gap in any draw {100*float(np.max(np.abs(ref-mine))):.3f} pts")

    hdr = f"  {'':44s}" + "".join(f"{LABEL[p]:>20s}" for p in ("ytd", "next", "after"))
    row = lambda label, f_: print(f"  {label:44s}" + "".join(f"{f_(p):>20s}" for p in ("ytd", "next", "after")))
    print("\n=== Headline: at least one serious harm per adult, per year\n" + hdr)
    row("Stages in sequence (7 + 8 + state layer)", lambda p: fmt(OFF[p]["head"]))
    row("Coupled model, everything on", lambda p: fmt(ON[p]["head"]))
    row("  after reimbursement", lambda p: fmt(ON[p]["net"]))
    row("  including non-money harm", lambda p: fmt(ON[p]["ext"]))
    row("Per child: extortion or harassment", lambda p: f"{100*wm(ON[p]['child']):.2f}%")
    print(f"  (2025 on the same basis: {fmt(h25)})")

    print("\n=== Where the harm comes from (per adult, per year, means)\n" + hdr)
    for c, name in (("scam", "Loses money to a scam"), ("ato", "Account taken over"), ("outage", "Serious outage"),
                    ("care", "Care disrupted"), ("util", "Water, power or fuel"), ("supply", "Supply chains and the rest"),
                    ("state", "State flare-up or crisis"), ("worm", "Self-spreading attack")):
        row(name, lambda p, c=c: f"{100*wm(OFF[p][c]):.1f}% -> {100*wm(ON[p][c]):.1f}%")
    print("  (left: stages in sequence; right: coupled)")

    print("\n=== Drivers (medians; left: stages in sequence, right: coupled)\n" + hdr)
    for k, name in (("B", "Organisations breached, x 2025"), ("gout", "Major-outage rate, x 2025"), ("gs", "Scam growth, x 2025"),
                    ("Ek", "Known-flaw exploitation, x 2025"), ("A", "Attack index, x 2025")):
        row(name, lambda p, k=k: f"{wq(OFF[p][k],50):.2f} -> {wq(ON[p][k],50):.2f}")

    print("\n=== The coupled stocks (today = 1), medians and 80% ranges")
    for k, name in (("CAP", "Defender capacity"), ("CRIM", "Criminal capital"), ("ACC", "Stored access"),
                    ("BUF", "Buffers"), ("DAT", "Stolen data in stock"), ("AB", "Open-source code abandoned (share)"),
                    ("UT", "Top-tier latent flaws (share of 2025)"), ("PT", "Top-tier exposure window, x 2025")):
        print(f"  {name:40s} Nov 2027 {wq(ON['next'][k],50):5.2f} ({wq(ON['next'][k],10):.2f}-{wq(ON['next'][k],90):.2f})"
              f"    Nov 2028 {wq(ON['after'][k],50):5.2f} ({wq(ON['after'][k],10):.2f}-{wq(ON['after'][k],90):.2f})")
    print(f"  Draws where capacity hits its floor ({CAP_FLOOR}) by Nov 2028: {100*wm(ON['after']['CAP'] <= CAP_FLOOR + 0.001):.0f}%")
    print("\n=== Events (chance in each year)")
    for p in ("next", "after"):
        print(f"  {LABEL[p]:18s} self-spreading attack {100*wm(ON[p]['worms']>0):.0f}% (in sequence: 0, not modelled)   "
              f"flare-up {100*wm(ON[p]['regime']==1):.0f}% (was {100*wm(OFF[p]['regime']==1):.0f}%)   "
              f"crisis {100*wm(ON[p]['regime']==2):.1f}% (was {100*wm(OFF[p]['regime']==2):.1f}%)")

    def tails(o):
        n, a = o["next"]["head"], o["after"]["head"]
        return (wm(n >= 0.40), wm(n >= 0.50), wm(n - h25 >= 0.20), wm(a >= 0.50), wm(a - n >= 0.10), wm(a < n - 0.02))

    print("\n=== How often does it run away?")
    print(f"  {'':34s} {'next yr >=40%':>14s} {'next yr >=50%':>14s} {'+20 pts on 2025':>16s} {'2028 >=50%':>11s} {'2028 +10 on 2027':>17s} {'2028 falls':>11s}")
    for label, o in (("Stages in sequence", OFF), ("Coupled model", ON)):
        t_ = tails(o)
        print(f"  {label:34s} {100*t_[0]:13.0f}% {100*t_[1]:13.0f}% {100*t_[2]:15.0f}% {100*t_[3]:10.0f}% {100*t_[4]:16.0f}% {100*t_[5]:10.0f}%")
    winm = R_["win"]
    for label, mk in (("  defence automates absorption", winm), ("  it does not", ~winm)):
        w_ = np.where(mk, W, 0); w_ = w_ / w_.sum()
        md = lambda v: float(np.sort(v)[np.searchsorted(np.cumsum(w_[np.argsort(v)]), 0.5)])
        print(f"  {label:34s} share of draws {100*wm(mk):.0f}%   2027 median {100*md(ON['next']['head']):.1f}%   2028 median {100*md(ON['after']['head']):.1f}%")

    res = dict(off={p: [wq(OFF[p]["head"], q) for q in (10, 50, 90)] for p in OFF},
               on={p: [wq(ON[p]["head"], q) for q in (10, 50, 90)] for p in ON}, tails_off=tails(OFF), tails_on=tails(ON))
    if not os.environ.get("FAST"):
        print("\n=== What each addition does: switch it off, leave the rest on (change in median, points)")
        print(f"  {'switched off':46s} {'2027':>8s} {'2028':>8s} {'2028 >=50%':>11s}")
        t_on = tails(ON)
        print(f"  {'nothing (coupled model)':46s} {100*wq(ON['next']['head'],50):7.1f}% {100*wq(ON['after']['head'],50):7.1f}% {100*t_on[3]:10.0f}%")
        res["ablation"] = {}
        for k, name in SWITCHES.items():
            o = simulate({k: False})
            d1 = 100 * (wq(o["next"]["head"], 50) - wq(ON["next"]["head"], 50))
            d2 = 100 * (wq(o["after"]["head"], 50) - wq(ON["after"]["head"], 50))
            t_ = tails(o)
            res["ablation"][k] = (d1, d2, t_[3])
            print(f"  {name:46s} {d1:+8.1f} {d2:+8.1f} {100*t_[3]:10.0f}%")
        print("  Structural tests (everything on):")
        CAP_FLOOR = 0.3
        o = simulate({})
        CAP_FLOOR = 0.5
        print(f"  {'capacity allowed to fall to 0.3 (as in stage 2)':46s} {100*(wq(o['next']['head'],50)-wq(ON['next']['head'],50)):+8.1f} "
              f"{100*(wq(o['after']['head'],50)-wq(ON['after']['head'],50)):+8.1f} {100*tails(o)[3]:10.0f}%")
        o = simulate({k: (k in ("cap",)) for k in SWITCHES})
        print(f"  {'only the absorption spiral on':46s} {100*(wq(o['next']['head'],50)-wq(OFF['next']['head'],50)):+8.1f} "
              f"{100*(wq(o['after']['head'],50)-wq(OFF['after']['head'],50)):+8.1f} {100*tails(o)[3]:10.0f}%   (vs stages in sequence)")
    json.dump(res, open("coupled_results.json", "w"), indent=1)
