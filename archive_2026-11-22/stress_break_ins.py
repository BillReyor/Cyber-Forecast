import contextlib, io, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import goods_stock_mc as s8
s7 = s8.s7; N = s7.N; wq, wm = s8.wq, s8.wm
util = {p: 1 - (1 - s7.SEC[p]["water"]["p"]) * (1 - s7.SEC[p]["power"]["p"]) * (1 - s7.SEC[p]["fuel"]["p"]) for p in s7.PER}
print("share of breaches that start from a software flaw (weighted mean):", round(wm(s7.sv), 2))
print("other-vector growth to next year, central (median):", round(wq(s7.go_y * s7.go_step, 50), 2))
def run(label, mult):
    saved = s7.go_step
    s7.go_step = saved * mult
    D = s7.drivers(s7.R, s7.F)
    ind = s7.individual(D["next"]); h = 1 - (1 - ind["harm_ex_utilities"]) * (1 - util["next"])
    print(f"  {label:44s} breaches {wq(D['next']['B'],50):.2f}x  harm {100*wq(h,50):.1f}%  ATO {100*wq(ind['account_takeover'],50):.1f}%  card {100*wq(ind['card_fraud'],50):.1f}%  notice {100*wq(ind['breach_notice'],50):.0f}%")
    s7.go_step = saved
run("central", 1.0)
run("non-flaw break-ins grow 1.5x faster", 1.5)
run("non-flaw break-ins double", 2.0)
run("non-flaw break-ins triple", 3.0)
