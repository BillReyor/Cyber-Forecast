"""
Rebuilds stage10/hartford_county_inputs.csv from DataHaven's public repository.
The file is already included, so this is only needed to check it or to refresh it.

  git clone https://github.com/CT-Data-Haven/2024acs
  python3 -I extract_hartford_inputs.py /path/to/2024acs

Source: DataHaven, 2024 ACS 5-year town profiles and Community Wellbeing Survey town
estimates (2015-2024), commit 9d30ed4 (2026-01-29). Survey columns:
  q44  just getting by, or finding it difficult or very difficult, financially
  q62  not enough money for food at some point in the past 12 months
  q65  stayed home for lack of transport when needing to go somewhere
  q19  health rated excellent or very good        q9  (kept for reference, not used)
"""
import csv, os, sys

D = sys.argv[1] if len(sys.argv) > 1 else "2024acs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage10", "hartford_county_inputs.csv")
TOWNS = ("Avon,Berlin,Bloomfield,Bristol,Burlington,Canton,East Granby,East Hartford,East Windsor,Enfield,"
         "Farmington,Glastonbury,Granby,Hartford,Hartland,Manchester,Marlborough,New Britain,Newington,"
         "Plainville,Rocky Hill,Simsbury,South Windsor,Southington,Suffield,West Hartford,Wethersfield,"
         "Windsor,Windsor Locks").split(",")
acs = {x["name"]: x for x in csv.DictReader(open(os.path.join(D, "to_distro", "town_acs_basic_distro_2024.csv"), encoding="utf-8-sig"))
       if x["level"] in ("6_town", "2_state")}
mrp = {}
for x in csv.DictReader(open(os.path.join(D, "fetch_data", "mrp_estimates_2015_2024_town_profiles.csv"), encoding="utf-8-sig")):
    if x["level"] in ("town", "state"):
        mrp.setdefault(x["name"], {})[x["var"]] = (float(x["mrp_estimate"]), x["n"])
f = lambda v: float(v) if v not in ("", "NA") else None
rows = []
for t in TOWNS + ["Connecticut"]:
    a, m = acs[t], mrp[t]
    rows.append(dict(town=t, pop=int(a["Total population"]), adults=int(a["Population ages 18+"]), age65=int(a["Population ages 65+"]),
                     white=int(a["White population"]), black=int(a["Black population"]), latino=int(a["Latino population"]),
                     other=int(a["Other race population"]), households=int(a["Total households"]),
                     hh_vehicle=int(a["Households with 1+ vehicles"]), median_income=f(a["Median household income"]),
                     poverty=int(a["Population in poverty"]), poverty_known=int(a["Poverty status known"]),
                     low_income=int(a["Low-income population"]),
                     q44=m["q44"][0], q62=m["q62"][0], q65=m["q65"][0], q9=m["q9"][0], q19=m["q19"][0],
                     n44=int(float(m["q44"][1])), n62=int(float(m["q62"][1])), n65=int(float(m["q65"][1])), n19=int(float(m["q19"][1]))))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT}: {len(rows) - 1} towns plus the state row")
