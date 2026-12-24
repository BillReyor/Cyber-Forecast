"""
Monte Carlo: impact of AI-accelerated exploitation and patch churn on an
ordinary US adult, Nov 2026 - Nov 2027, versus a 2025 baseline.

Every input is tagged [DATA] (anchored on a published figure) or [JUDGMENT]
(my estimate; the range is the 10th-90th percentile unless stated).
The simulation propagates PARAMETER uncertainty: each draw is one plausible
"state of the world", and each output is a per-person annual probability.

Run:  python3 individual_impact_mc.py
"""
import json
import os
import numpy as np

SEED = int(os.environ.get("SEED", 20261122))
N = 400_000
rng = np.random.default_rng(SEED)
Z90 = 1.2815515655


def lognorm(p10, p90, size=N):
    """Lognormal specified by its 10th and 90th percentiles."""
    mu = (np.log(p10) + np.log(p90)) / 2
    sigma = (np.log(p90) - np.log(p10)) / (2 * Z90)
    return rng.lognormal(mu, sigma, size)


def beta(mean, n, size=N):
    """Beta with a given mean and pseudo-sample-size n (smaller n = wider)."""
    return rng.beta(mean * n, (1 - mean) * n, size)


def uniform(lo, hi, size=N):
    return rng.uniform(lo, hi, size)


# ---------------------------------------------------------------- BASELINES
# Per US adult, probability over 12 months, 2025 conditions.
base = {}
# [DATA] Pew 2019: 21% had fraudulent card charges in past year;
#        Security.org 2026: 61.3M Americans (~23% of adults).
base["card_fraud"] = beta(0.22, 150)
# [DATA] Pew, Apr 2025 (n=9,397): 8% had an online account taken over in past 12 months.
base["account_takeover"] = beta(0.08, 600)
# [DATA] Stop Scams Alliance / Gallup (n=5,173): 6% of adults personally scammed in 2025.
base["scam_loss"] = beta(0.06, 600)
# [DATA] ITRC consumer poll (n=1,000): 80% received a breach notice in the past year.
base["breach_notice"] = beta(0.80, 100)
# [JUDGMENT] care, pharmacy or claims disrupted by a cyber incident. Anchors: HMA counts
#        12-21 publicly reported care-disrupting hospital attacks a year; vendor events
#        (Change Healthcare 2024) reach far more people than hospital events.
base["care_disrupted"] = lognorm(0.005, 0.04)
# [JUDGMENT] household has a router/TV box/camera conscripted or compromised. Anchors:
#        DOJ Mar 2026 (4 botnets, 3M+ devices, "hundreds of thousands" in US), plus
#        Kimwolf 2M+, XCPE 1.3M worldwide, against ~132M US households.
base["home_device_compromised"] = lognorm(0.01, 0.05)

# Outages are modelled as events.
# [JUDGMENT] major consumer-facing outage events per year at baseline. Anchor: NBC
#        called 3 in ~1 month (late 2025) unprecedented; 2025-26 ran roughly 5-13.
outage_events0 = lognorm(5, 13)
# [JUDGMENT] share of adults materially affected by a given major outage. Events range
#        from ~1% (one airline) to ~25% (Microsoft 365, a large bank, AWS).
outage_hit = beta(0.10, 15)
# [JUDGMENT] share of affected people for whom it is consequential (missed flight,
#        no access to money, missed pay or a deadline) rather than a nuisance.
outage_conseq_share = uniform(0.05, 0.15)

# OT / physical-service events (water, power, fuel, food, transport), event-based.
# [DATA->JUDGMENT] Waterfall: 57 attacks with physical consequences worldwide in 2025
#        (76 in 2024, 68 in 2023). Assume ~25-30% US and ~25% felt by the public.
ot_events0 = lognorm(2.5, 8.0)
OT_REACH_MEDIAN = 20_000     # [JUDGMENT] people affected by a typical public-facing event
OT_REACH_SIGMA = 2.3         # [JUDGMENT] fat tail: ~4-5% of events reach >= 1M people
OT_REACH_CAP = 40e6          # [JUDGMENT] Colonial-Pipeline-scale ceiling
US_POP = 340e6
US_ADULTS = 255e6

# ------------------------------------------------------------------ DRIVERS
# All growth factors are for the forecast window relative to 2025.
drv = {}
# [DATA->JUDGMENT] exploited-vulnerability activity. GTIG: 10.5/month in 2025 -> 18/month
#        Jan-Aug 2026 (1.7x already), 22 zero-days in August, first fully autonomous
#        find-and-exploit framework seen Nov 2026.
drv["exploit_growth"] = lognorm(1.7, 6.0)
# [JUDGMENT] pass-through from exploit activity to completed breaches. <1 because
#        attackers are limited by monetisation, not flaw supply (~18 exploited/month
#        out of ~10,000 disclosed).
drv["passthrough"] = uniform(0.4, 1.0)
# [DATA] Verizon DBIR 2026: 31% of breaches began with vulnerability exploitation.
drv["vuln_share"] = beta(0.31, 200)
# [JUDGMENT] breaches via other vectors (phishing, credentials).
drv["other_vector_growth"] = lognorm(0.95, 1.35)
# [JUDGMENT] elasticity of consumer fraud to breach volume. Low because exposure is
#        saturated (80% already get a notice each year) and cash-out is the limit.
drv["fraud_elasticity"] = uniform(0.2, 0.6)
# [DATA->JUDGMENT] scam incidence growth. FTC fraud reports +15% (2.6M -> 3.0M) and
#        losses +25% in 2025; two years of that trend to the forecast window.
drv["scam_growth"] = lognorm(1.05, 1.65)
# [DATA->JUDGMENT] loss per scam victim. FTC losses grew ~9 points faster than reports.
drv["loss_per_victim_growth"] = lognorm(1.0, 1.4)
# [DATA->JUDGMENT] major-outage event growth. Downdetector: 6.4M US reports in the
#        cluster week = 4x typical; patch volume up 2x (disclosures) to ~8x (Microsoft's
#        ~1,000-fix September); one repeat of the Nov cluster roughly doubles a year.
drv["outage_growth"] = lognorm(1.3, 3.5)
# [DATA->JUDGMENT] care disruption growth. Comparitech H1 2026: provider attacks +3%,
#        attacks on healthcare vendors more than doubled.
drv["care_growth"] = lognorm(1.1, 3.0)
# [JUDGMENT] consumer-device compromise growth. 84% never update router firmware
#        (Broadband Genie 2025); ASU finds 1M+ devices exploitable on latest firmware.
drv["device_growth"] = lognorm(1.2, 3.5)
# [JUDGMENT] OT event growth. Deliberately allows a fall: Waterfall's count DROPPED 25%
#        in 2025 even as IT exploitation rose.
drv["ot_growth"] = lognorm(0.9, 3.2)

# -------------------------------------------------------------------- MODEL
breach_mult = (drv["vuln_share"] * drv["exploit_growth"] ** drv["passthrough"]
               + (1 - drv["vuln_share"]) * drv["other_vector_growth"])

mult = {
    "card_fraud": breach_mult ** drv["fraud_elasticity"],
    "account_takeover": breach_mult ** drv["fraud_elasticity"] * drv["scam_growth"] ** 0.5,
    "scam_loss": drv["scam_growth"] * breach_mult ** (0.5 * drv["fraud_elasticity"]),
    "care_disrupted": drv["care_growth"],
    "home_device_compromised": drv["device_growth"],
}

fc = {k: np.clip(base[k] * m, 0, 0.99) for k, m in mult.items()}
# Breach notices saturate: more breaches mostly means more notices to the same people.
fc["breach_notice"] = 1 - (1 - base["breach_notice"]) ** breach_mult

# Outages
ev0, ev1 = outage_events0, outage_events0 * drv["outage_growth"]
base["any_major_outage"] = 1 - (1 - outage_hit) ** ev0
fc["any_major_outage"] = 1 - (1 - outage_hit) ** ev1
pc = outage_hit * outage_conseq_share
base["consequential_outage"] = 1 - (1 - pc) ** ev0
fc["consequential_outage"] = 1 - (1 - pc) ** ev1


def ot_sim(lam):
    """Simulate a year of public-facing OT events per draw."""
    n = rng.poisson(lam)
    idx = np.repeat(np.arange(N), n)
    reach = np.minimum(rng.lognormal(np.log(OT_REACH_MEDIAN), OT_REACH_SIGMA, idx.size),
                       OT_REACH_CAP)
    total = np.bincount(idx, weights=reach, minlength=N)
    big = np.bincount(idx, weights=(reach >= 1e6).astype(float), minlength=N) > 0
    return np.minimum(total / US_POP, 1.0), big


base["ot_service_disrupted"], ot_big0 = ot_sim(ot_events0)
fc["ot_service_disrupted"], ot_big1 = ot_sim(ot_events0 * drv["ot_growth"])


def union(d, keys):
    p = np.ones(N)
    for k in keys:
        p *= 1 - d[k]
    return 1 - p


CONSEQ = ["scam_loss", "account_takeover", "consequential_outage",
          "care_disrupted", "ot_service_disrupted"]
base["any_consequential_harm"] = union(base, CONSEQ)
fc["any_consequential_harm"] = union(fc, CONSEQ)

# Dollars. [DATA] Gallup: $68B lost to scams in 2025.
loss0 = np.full(N, 68e9 / US_ADULTS)
loss1 = loss0 * mult["scam_loss"] * drv["loss_per_victim_growth"]

# ------------------------------------------------------------------- REPORT
ORDER = ["breach_notice", "any_major_outage", "card_fraud", "consequential_outage",
         "account_takeover", "scam_loss", "home_device_compromised", "care_disrupted",
         "ot_service_disrupted", "any_consequential_harm"]


def q(x, p):
    return float(np.percentile(x, p))


rows = []
print(f"{N:,} draws, seed {SEED}. Per US adult, 12 months. Percentages.\n")
print(f"{'outcome':27s} {'2025 base':>10s} {'forecast':>9s} {'80% interval':>16s} {'change':>8s}")
for k in ORDER:
    ratio = fc[k] / np.maximum(base[k], 1e-12)
    use_mean = k == "ot_service_disrupted"   # fat-tailed: the mean is the per-person probability
    b = float(base[k].mean()) if use_mean else q(base[k], 50)
    f = float(fc[k].mean()) if use_mean else q(fc[k], 50)
    lo, hi = q(fc[k], 10), q(fc[k], 90)
    chg = f / b if use_mean else q(ratio, 50)
    rows.append(dict(outcome=k, baseline=b, forecast=f, p10=lo, p90=hi, change=chg,
                     stat="mean" if use_mean else "median"))
    print(f"{k:27s} {100*b:9.2f}% {100*f:8.2f}% {100*lo:7.2f}-{100*hi:5.2f}% {chg:7.2f}x")

print("\nBreach-volume multiplier (orgs breached vs 2025): "
      f"median {q(breach_mult,50):.2f}x, 80% interval {q(breach_mult,10):.2f}-{q(breach_mult,90):.2f}x")
print(f"P(at least one OT event reaching >=1M people in the year): "
      f"baseline {ot_big0.mean():.0%}, forecast {ot_big1.mean():.0%}")
print(f"Average scam loss per adult (the median person loses $0): "
      f"${loss0[0]:.0f} -> median ${q(loss1,50):.0f}, 80% interval ${q(loss1,10):.0f}-${q(loss1,90):.0f}")
delta = fc["any_consequential_harm"] - base["any_consequential_harm"]
print(f"Added chance of at least one consequential harm: median {100*q(delta,50):.1f} points, "
      f"80% interval {100*q(delta,10):.1f} to {100*q(delta,90):.1f}; "
      f"P(it rises at all) = {(delta>0).mean():.1%}")

# Scenario check on the softest input: what if outages do not grow at all?
fc_flat = dict(fc)
fc_flat["consequential_outage"] = base["consequential_outage"]
alt = union(fc_flat, CONSEQ)
print(f"Scenario, outages flat at 2025 level: composite median {q(alt,50):.1%} "
      f"(80% interval {q(alt,10):.1%}-{q(alt,90):.1%})")


# Sensitivity: Spearman rank correlation of the composite with each uncertain input.
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


inputs = dict(drv)
inputs.update(outage_events0=outage_events0, outage_hit=outage_hit,
              outage_conseq_share=outage_conseq_share)
sens = sorted(((k, spearman(v, delta)) for k, v in inputs.items()),
              key=lambda t: -abs(t[1]))
print("\nWhat drives the added risk (rank correlation with the change in composite):")
for k, r in sens[:8]:
    print(f"  {k:24s} {r:+.2f}")

json.dump(dict(rows=rows, breach_mult=[q(breach_mult, p) for p in (10, 50, 90)],
               ot_big=[float(ot_big0.mean()), float(ot_big1.mean())],
               sensitivity=sens), open("mc_results.json", "w"), indent=1)
