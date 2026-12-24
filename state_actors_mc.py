"""
Stage 6: state actors, layered on the stage-5 forecast for the year to Nov 2027.

State actors differ from criminals in three ways that matter for the model:
  1. Capability is already there. It does not wait for open models to improve.
  2. The limit on what they do is restraint (deterrence, escalation risk), not cashing out.
  3. What they do depends on the geopolitical situation, so it is modelled as REGIMES.

Behaviours:
  espionage and data theft   continuous; raises exposure, little direct harm (not simulated)
  revenue theft              mostly crypto platforms; a few dollars per adult (not simulated)
  harassment                 low-sophistication attacks on exposed control systems while a
                             confrontation is live (the 2026 water and energy wave)
  crisis disruption          pre-positioned access used across several sectors at once

Regimes for the forecast year (weights are MY ASSUMPTIONS, sampled as ranges; results are
also shown conditional on each regime so the weights can be replaced):
  de-escalation   harassment falls well below the 2026 level
  simmer          harassment continues near the 2026 level
  flare-up        renewed hostilities with a mid-tier cyber power: more and bigger targets,
                  plus disruption aimed at banks and fuel
  crisis          a major-power crisis in which pre-positioned access is used

"Without state-linked activity" means criminals and hacktivists only. Following the US
agencies' advisory, the 2026 control-system wave is treated as state-linked.

Run:  python3 state_actors_mc.py   (needs the stage 1-5 scripts alongside)
"""
import contextlib
import io
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import ai_timeline_mc as s5

s1, s3 = s5.s1, s5.s3
N, POP, S = s1.N, s1.US_POP, s3.S
rng = np.random.default_rng(s1.SEED + 5)
W, wq, wm = s5.W, s5.wq, s5.wm
d = s5.DRV["next"]
ratio = s5.DRV["next"]["A"] / s5.DRV["ytd"]["A"]     # AI-driven growth in attack capacity


def U(lo, hi):
    return rng.uniform(lo, hi, N)


def lognorm(p10, p90):
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * s1.Z90)
    return rng.lognormal(mu, sigma, N)


# ------------------------------------------------------------------ INPUTS
ST = dict(
    # ---- regime weights [JUDGMENT]
    w_deesc=U(0.10, 0.30), w_flare=U(0.15, 0.45),
    # [JUDGMENT] major-power crisis with disruptive use against US infrastructure.
    #   Anchors: CISA/NSA/FBI assess pre-positioning is for "a major crisis or conflict";
    #   it has never been used; NSA said in Feb 2026 the group had not managed to persist.
    w_crisis=lognorm(0.005, 0.05),
    # ---- harassment intensity relative to 2026 [DATA->JUDGMENT]
    #   US agencies: Iranian-affiliated actors disrupted water, energy and local-government
    #   control systems from March 2026, "likely in response to hostilities"; it continued
    #   after the April ceasefire. EPA: 100+ water systems targeted in 12 states this year.
    #   2026 itself contained open hostilities (Feb-Apr), so a flare-up is 1-3x 2026, not more.
    h=dict(deesc=U(0.2, 0.5), simmer=lognorm(0.5, 1.2), flare=lognorm(1.0, 3.0), crisis=lognorm(1.0, 3.0)),
    # [DATA->JUDGMENT] how much cheaper automation scales a state campaign. TeamT5: Chinese
    #   state-affiliated groups more than doubled attack volume after adopting open models.
    k_state=U(0.2, 0.6),
    # [JUDGMENT] in a flare-up, targets are larger utilities, not only small towns.
    shift=U(1.5, 3),
    # [DATA->JUDGMENT] energy-sector control-system disruptions with a customer outage, at
    #   2026 intensity. The advisory reports disruption "in some cases"; no outage reported.
    lam_power_h=lognorm(0.05, 0.40),
    lam_power_ns=lognorm(0.02, 0.15),      # [JUDGMENT] non-state (ransomware spill-over)
    # [JUDGMENT] flare-up: disruptive events aimed at banks and at fuel logistics per year.
    lam_bank=lognorm(1, 6), lam_fuel=lognorm(0.05, 0.30),
    # ---- crisis campaign [JUDGMENT throughout; no precedent]
    f_c=np.minimum(lognorm(0.03, 0.30), 0.6),   # share of US population in affected regions
)
ST["w_simmer"] = np.maximum(1 - ST["w_deesc"] - ST["w_flare"] - ST["w_crisis"], 0.05)
CRISIS = {  # sector: (chance it is hit, coverage of the affected regions, median hours)
    "power": (0.7, U(0.3, 0.8), 48), "water": (0.6, U(0.2, 0.6), 72),
    "internet": (0.7, U(0.3, 0.8), 24), "fuel": (0.6, U(0.3, 0.8), 96),
    "banking": (0.5, U(0.3, 0.8), 24)}
crisis_on = {k: rng.random(N) < v[0] for k, v in CRISIS.items()}
crisis_dur = {k: rng.lognormal(np.log(v[2]), 0.8, N) for k, v in CRISIS.items()}


def sec(k, reach=None, dur=None):
    out = dict(S[k])
    if reach is not None:
        out["reach"] = reach
    if dur is not None:
        out["dur"] = dur
    return out


def combine(parts):
    miss, hours = np.ones(N), np.zeros(N)
    big, any_ = np.zeros(N, bool), np.zeros(N, bool)
    for r in parts:
        miss *= 1 - r["p"]
        hours += r["hours"]
        big |= r["big"]
        any_ |= r["any"]
    return dict(p=1 - miss, hours=hours, big=big, any=any_)


def lift(reach, mult):
    med, sig, cap = reach
    return (med * mult, sig, cap)


def world(regime):
    """Sector outcomes for the forecast year under one regime (None = no state activity)."""
    out = {}
    state = regime is not None
    h = ST["h"][regime] * ratio ** ST["k_state"] if state else 0
    hot = regime in ("flare", "crisis")
    mult = float(np.median(ST["shift"])) if hot else 1.0
    # water
    parts = [s3.simulate([S["water"]["lam0"] * d["ot"]], S["water"])]
    if state:
        parts.append(s3.simulate([S["water"]["lam0"] * s5.P["water_y"] * h],
                                 sec("water", reach=lift(S["water"]["reach"], mult))))
    out["water"] = combine(parts)
    # power
    parts = [s3.simulate([ST["lam_power_ns"]], sec("power", reach=(5e4 / POP, 1.5, 3e7 / POP)))]
    if state:
        parts.append(s3.simulate([ST["lam_power_h"] * h],
                                 sec("power", reach=(2e4 * mult / POP, 1.5, 3e7 / POP))))
    out["power"] = combine(parts)
    # fuel
    parts = [s3.simulate([S["fuel"]["lam0"] * d["ot"]], S["fuel"])]
    if hot:
        parts.append(s3.simulate([ST["lam_fuel"]], S["fuel"]))
    out["fuel"] = combine(parts)
    # internet and banking (stage-5 rates; state adds bank disruption in a flare-up)
    for k in ("internet", "banking"):
        c, a = S[k]["change"], S[k]["attack"]
        other = np.maximum(1 - c - a, 0)
        parts = [s3.simulate([S[k]["lam0"] * c * d["gout"], S[k]["lam0"] * a * d["A"] ** s5.P["theta"],
                              S[k]["lam0"] * other], S[k])]
        if k == "banking" and hot:
            parts.append(s3.simulate([ST["lam_bank"]], sec("banking", dur=(6, 0.8))))
        out[k] = combine(parts)
    # crisis campaign: several sectors in the same regions at once
    crisis_any, crisis_hours = np.zeros(N), np.zeros(N)
    multi = np.zeros(N, bool)
    if regime == "crisis":
        n_hit = np.zeros(N)
        miss = np.ones(N)
        for k, (_, cov, _) in CRISIS.items():
            f = ST["f_c"] * cov * crisis_on[k]
            out[k]["p"] = 1 - (1 - out[k]["p"]) * (1 - f)
            out[k]["hours"] = out[k]["hours"] + f * crisis_dur[k]
            out[k]["big"] = out[k]["big"] | (f >= S[k]["big"])
            out[k]["any"] = out[k]["any"] | crisis_on[k]
            miss *= 1 - f
            crisis_hours += f * crisis_dur[k]
            n_hit += crisis_on[k]
        crisis_any = 1 - miss
        multi = (n_hit >= 3) & (ST["f_c"] >= 0.01)
    out["banking_total"] = 1 - (1 - out["banking"]["p"]) * (1 - out["internet"]["p"]) ** s5.P["s_ib"]
    util = 1 - (1 - out["water"]["p"]) * (1 - out["power"]["p"]) * (1 - out["fuel"]["p"])
    out["utility"] = util
    out["utility_hours"] = out["water"]["hours"] + out["power"]["hours"] + out["fuel"]["hours"]
    out["large_physical"] = out["water"]["big"] | out["power"]["big"] | out["fuel"]["big"]
    out["multi_sector"] = multi
    out["harm"] = 1 - (1 - s5.IND["next"]["harm_ex_utilities"]) * (1 - util) * (1 - crisis_any)
    return out


REG = ("deesc", "simmer", "flare", "crisis")
WORLD = {None: world(None)}
WORLD.update({r: world(r) for r in REG})

# weighted mixture: each draw lands in one regime according to its sampled weights
u = rng.random(N)
edges = np.cumsum(np.stack([ST["w_deesc"], ST["w_simmer"], ST["w_flare"], ST["w_crisis"]]), axis=0)
edges /= edges[-1]
pick = (u[None, :] > edges).sum(axis=0).clip(0, 3)


def mix(getter):
    arrs = [getter(WORLD[r]).astype(float) for r in REG]
    return np.choose(pick, arrs)


# ------------------------------------------------------------------- REPORT
COLS = [("No state activity", None), ("De-escalation", "deesc"), ("Simmer", "simmer"),
        ("Flare-up", "flare"), ("Crisis", "crisis"), ("Weighted", "mix")]


def val(getter, key):
    return mix(getter) if key == "mix" else getter(WORLD[key]).astype(float)


def odds(x):
    m = wm(x)
    return "-" if m <= 0 else (f"{100*m:.1f}%" if m >= 0.01 else f"1 in {1/m:,.0f}")


print(f"{N:,} draws, stage-5 calibration weights. Year to Nov 2027, per US adult.\n")
print("Regime weights assumed (weighted mean): " + ", ".join(
    f"{n} {100*wm(ST[k]):.0f}%" for n, k in (("de-escalation", "w_deesc"), ("simmer", "w_simmer"),
                                           ("flare-up", "w_flare"))) + f", crisis {100*wm(ST['w_crisis']):.1f}%\n")
print(f"  {'':44s}" + "".join(f"{c:>18s}" for c, _ in COLS))
ROWS = [("Water notice or supply loss", lambda w: w["water"]["p"], odds),
        ("Cyber-caused power outage", lambda w: w["power"]["p"], odds),
        ("Fuel shortage", lambda w: w["fuel"]["p"], odds),
        ("Any of water, power, fuel", lambda w: w["utility"], odds),
        ("Banking down 4h+ (with cascade)", lambda w: w["banking_total"], lambda x: f"{100*wq(x,50):.0f}%"),
        ("Internet down 4h+", lambda w: w["internet"]["p"], lambda x: f"{100*wq(x,50):.0f}%"),
        ("Hours without water/power/fuel (mean)", lambda w: w["utility_hours"], lambda x: f"{wm(x):.2f}"),
        ("P(large water, power or fuel event)", lambda w: w["large_physical"], lambda x: f"{100*wm(x):.0f}%"),
        ("P(power event reaching 100k+ people)", lambda w: w["power"]["big"], lambda x: f"{100*wm(x):.0f}%"),
        ("P(multi-sector event, 1%+ of population)", lambda w: w["multi_sector"], lambda x: f"{100*wm(x):.1f}%"),
        ("At least one serious harm", lambda w: w["harm"], lambda x: f"{100*wq(x,50):.1f}%")]
for name, g, f in ROWS:
    print(f"  {name:44s}" + "".join(f"{f(val(g, key)):>18s}" for _, key in COLS))

c = WORLD["crisis"]
fc_ = ST["f_c"]
print("\nIf the crisis regime occurs:")
print(f"  share of US population in affected regions: median {100*wq(fc_,50):.0f}% "
      f"(80% interval {100*wq(fc_,10):.0f}-{100*wq(fc_,90):.0f}%)")
print(f"  chance an adult loses water, power or fuel: {100*wm(c['utility']):.1f}%; "
      f"hours without them per adult, averaged over everyone: {wm(c['utility_hours']):.1f}")
share = wm(mix(lambda w: w["utility_hours"])) - wm(WORLD[None]["utility_hours"])
print(f"\nState-linked share of expected hours without water, power or fuel: "
      f"{100*share/wm(mix(lambda w: w['utility_hours'])):.0f}%")
tail = wm(mix(lambda w: w["large_physical"]))
print(f"Chance of a large water, power or fuel event: {100*wm(WORLD[None]['large_physical']):.0f}% "
      f"without state activity, {100*tail:.0f}% with it")
