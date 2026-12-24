import contextlib, io, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import goods_stock_mc as s8
s7 = s8.s7; P5 = s7.P5; N = s7.N; W = s8.W; wm, wq = s8.wm, s8.wq
ones = np.ones(N)
util = {p: 1 - (1 - s7.SEC[p]["water"]["p"]) * (1 - s7.SEC[p]["power"]["p"]) * (1 - s7.SEC[p]["fuel"]["p"]) for p in s7.PER}

def head(theta=None, e_f=None, gs_mult=1.0, outage=False):
    saved = (s7.theta, P5["e_f"], P5["gs_step"], P5["absorb"])
    if theta is not None: s7.theta = theta
    if e_f is not None: P5["e_f"] = e_f
    P5["gs_step"] = saved[2] * gs_mult
    f = s7.F
    if outage:
        P5["absorb"] = ones; f = dict(s7.F, e_load=ones)
    D = s7.drivers(s7.R, f)
    out = {}
    for p in ("next", "after"):
        ind = s7.individual(D[p])
        out[p] = dict(h=1 - (1 - ind["harm_ex_utilities"]) * (1 - util[p]), ind=ind, B=D[p]["B"], gout=D[p]["gout"], gs=D[p]["gs"])
    s7.theta, P5["e_f"], P5["gs_step"], P5["absorb"] = saved
    return out

def show(label, o):
    n, a = o["next"], o["after"]
    print(f"  {label:52s} {100*wq(n['h'],50):5.1f}% ({100*wq(n['h'],10):.0f}-{100*wq(n['h'],90):.0f}) {100*wq(a['h'],50):6.1f}%   "
          f"breach {wq(n['B'],50):4.2f}x  outage {wq(n['gout'],50):4.2f}x  scam {100*wq(n['ind']['scam_loss'],50):4.1f}%  "
          f"ATO {100*wq(n['ind']['account_takeover'],50):4.1f}%  s.outage {100*wq(n['ind']['serious_outage'],50):4.1f}%  card {100*wq(n['ind']['card_fraud'],50):4.1f}%")

print("Headline harm (stage 7 basis), year to Nov 2027 and Nov 2028")
base = head(); show("central", base)
show("cash-out limit breaks (pass-through = 1)", head(theta=ones))
show("  and stolen data is fully used (fraud elasticity 1)", head(theta=ones, e_f=ones))
show("scams triple in a year", head(gs_mult=3.0))
show("every extra patch breaks as much as the last", head(outage=True))
show("all three: cash-out, scams x3, outages", head(theta=ones, gs_mult=3.0, outage=True))
show("all four: + stolen data fully used", head(theta=ones, e_f=ones, gs_mult=3.0, outage=True))

h = s7.IND["next"]["any_serious_harm"]; h0 = s7.IND["2025"]["any_serious_harm"]
print("\nChance the model already gives to a rapid rise (year to Nov 2027):")
for t in (0.40, 0.50, 0.60):
    print(f"  harm >= {int(100*t)}%: {100*wm(h >= t):.0f}%")
rise = h - h0
print(f"  rise in points: median {100*wq(rise,50):.1f}, 90th pct {100*wq(rise,90):.1f}, 95th {100*wq(rise,95):.1f}; chance rise >= 20 points: {100*wm(rise >= 0.20):.0f}%")
# what drives the rise: weighted rank correlation on a resample
r = np.random.default_rng(1); idx = r.choice(N, 40000, p=W)
def rk(x): 
    x = np.asarray(x)[idx]; o = np.argsort(x); z = np.empty(len(x)); z[o] = np.arange(len(x)); return z
rr = rk(rise)
print("\nWhat separates the draws where harm rises most (rank correlation with the rise):")
D = s7.D["next"]
for name, x in (("outage growth", D["gout"]), ("  patch load", s7.R["per"]["next"]["load"]), ("  load sensitivity", s7.F["e_load"]),
                ("baseline outage exposure", s7.IND["2025"]["serious_outage"]), ("scam growth", D["gs"]), ("breach growth", D["B"]),
                ("  pass-through", s7.theta), ("  fraud elasticity", P5["e_f"]), ("attack index", D["A"]), ("care growth", D["care"])):
    print(f"  {name:28s} {np.corrcoef(rr, rk(x))[0,1]:+.2f}")

# stage 8: common-mode failure
old = h
def s8head(o): 
    lis = s8.total(o, "ser"); return 1 - (1 - old) * (1 - lis) * (1 - s8.other(lis)), lis, s8.total(o, "dis")
b = s8head(s8.RES["next"])
print(f"\nStage 8, year to Nov 2027: central headline {100*wq(b[0],50):.1f}%, supply-chain serious {100*wm(b[1]):.2f}%, disrupted {100*wm(b[2]):.1f}%")
o = s8.run("next", sub_gain=-1e9); x = s8head(o)
print(f"  no alternative supplier for anyone:        headline {100*wq(x[0],50):.1f}%, serious {100*wm(x[1]):.2f}%, disrupted {100*wm(x[2]):.1f}%")
sv = {k: s8.C[k]["dur"] for k in s8.C}
for k in s8.C: s8.C[k]["dur"] = (sv[k][0] * 3, sv[k][1])
o = s8.run("next"); x = s8head(o)
print(f"  outages three times as long:               headline {100*wq(x[0],50):.1f}%, serious {100*wm(x[1]):.2f}%, disrupted {100*wm(x[2]):.1f}%")
o = s8.run("next", sub_gain=-1e9); x = s8head(o)
print(f"  both (everyone short at once, for longer): headline {100*wq(x[0],50):.1f}%, serious {100*wm(x[1]):.2f}%, disrupted {100*wm(x[2]):.1f}%")
for k in s8.C: s8.C[k]["dur"] = sv[k]
