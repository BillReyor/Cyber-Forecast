"""
Stage 10 helper: run the recency-corrected coupled model once and save, per draw, the
per-adult chance of each kind of harm, plus the stage-8 pieces that depend on a person's
own cushion. who_is_hit_mc.py reads this file so the split by group runs in seconds.

Run:  python3 stage10_cache.py     (needs recency_check.py and stages 1-9 alongside; ~10-15 minutes)
"""
import contextlib, io, json, sys, numpy as np

PATH = "stage10_cache.npz"
CH = ("scam", "ato", "outage", "care", "util", "supply", "state", "worm", "head", "net")
DRV = ("B", "Bx", "Q", "gs", "gout", "A", "Ek", "load", "card", "nonmoney")
FWD = ("worms", "regime", "CAP", "BUF", "CRIM", "ACC", "DAT")


def build(path=PATH):
    with contextlib.redirect_stdout(io.StringIO()):
        import recency_check as rc
    c, s8 = rc.c, rc.s8
    s1, N = c.s1, c.N
    full = lambda x: (np.zeros(N) + np.asarray(x, dtype=float)).astype(np.float32)
    out = {"W": np.asarray(c.W, dtype=np.float64), "seed": np.array(s1.SEED)}

    # recency-corrected channels: mix of the continuing-trend world and the one-off-step world
    for p in ("next", "after"):
        for k in CH:
            out[f"{p}_{k}"] = full(np.where(rc.blip, full(rc.onF[p][k]), full(rc.on2[p][k])))
    for k in CH:
        out[f"ytd_{k}"] = full(rc.on2["ytd"][k])
    # drivers for the cost layer (stage 11): indices relative to 2025, plus tail events and stocks
    for k in DRV:
        out[f"ytd_{k}"] = full(rc.on2["ytd"][k])
    for p in ("next", "after"):
        for k in DRV + FWD:
            out[f"{p}_{k}"] = full(np.where(rc.blip, full(rc.onF[p][k]), full(rc.on2[p][k])))

    # 2025 on the same footing (no state layer, no worms)
    b = s1.base
    conseq = np.minimum(s1.outage_hit * s1.outage_conseq_share, 0.9)
    ch25 = dict(scam=b["scam_loss"], ato=b["account_takeover"], outage=1 - (1 - conseq) ** s1.outage_events0,
                care=b["care_disrupted"], util=rc.keep["util"]["2025"], supply=c.supply8["2025"],
                state=np.zeros(N), worm=np.zeros(N))
    miss = np.ones(N)
    for k, v in ch25.items():
        out[f"2025_{k}"] = full(v)
        miss = miss * (1 - v)
    out["2025_head"] = full(1 - miss)
    old = np.ones(N)
    for k, v in dict(ch25, supply=rc.keep["sup"]["2025"]).items():
        old = old * (1 - v)
    out["2025_head_asdelivered"] = full(1 - old)

    # stage-8 pieces under the corrected rates (same steps as recency_check.stage8)
    for k in rc.LONG:
        s8.C[k]["lam"] = np.where(rc.recent, rc.keep[k], rc.LONG[k])
    s8.CC["lnext"] = np.where(rc.recent, rc.keep["lnext"], s8.CC["lytd"])
    gaps = {}
    for p in c.PER:
        s8.G["dev_geo"] = rc.keep["geo"] * (rc.FADE if p in ("next", "after") else 1.0)
        o = s8.run(p)
        lis = s8.total(o, "ser")
        sup = 1 - (1 - lis) * (1 - s8.other(lis))
        gaps[p] = float(np.max(np.abs(sup - c.supply8[p])))
        for n_ in ("medicines", "food", "cold", "pay"):
            for key in ("ser", "ser_nobuf", "ser_buf"):
                out[f"{p}_{n_}_{key}"] = full(o[n_][key])
        for n_ in ("blood", "devices"):
            out[f"{p}_{n_}_ser"] = full(o[n_]["ser"])
    s8.G["dev_geo"] = rc.keep["geo"]
    for k in rc.LONG:
        s8.C[k]["lam"] = rc.keep[k]
    s8.CC["lnext"] = rc.keep["lnext"]
    for n_ in ("medicines", "food", "pay"):
        out[f"z_{n_}"] = full(s8.C[n_]["z"])
    np.savez_compressed(path, **out)

    wq = lambda x, q: float(np.sort(x)[0]) if False else c.wq(x, q)
    q3 = lambda x: [c.wq(x.astype(float), q) for q in (10, 50, 90)]
    json.dump({p: dict(headline=q3(out[f"{p}_head"]), harms={k: c.wm(out[f"{p}_{k}"].astype(float)) for k in CH[:8] if f"{p}_{k}" in out})
               for p in ("2025", "ytd", "next", "after")}, open("headline_results.json", "w"), indent=1)
    print("saved", path)
    print("supply check (largest gap vs the recency run, per period):", gaps)
    for p in ("2025", "ytd", "next", "after"):
        print(p, "headline median %.1f%%" % (100 * wq(out[f"{p}_head"].astype(float), 50)))
    print("2025 with as-delivered supply rates: %.1f%%" % (100 * wq(out["2025_head_asdelivered"].astype(float), 50)))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else PATH)
