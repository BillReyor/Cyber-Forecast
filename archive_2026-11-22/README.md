# Cyber outage and harm forecast: Monte Carlo files

Everything needed to reproduce the forecast: 17 Python scripts, one input table, a run script,
and the outputs of a clean run to compare against.

## Requirements

- Python 3 with numpy. Tested with Python 3.13.18 and numpy 2.5.3 on a 2-core, 7 GB machine.
- No other packages and no network access.

## Run it

```
sh run_all.sh          # every stage, about 15 minutes
sh run_all.sh final    # headline, town table and cost table only, about 3 minutes
```

Reports are written to `out/`, one text file per stage, with timings in `out/timings.txt`.
Result files (`*.json`, `hartford_county_towns.csv`) are written next to the scripts.

Any script can also be run on its own (`python3 coupled_mc.py`). Each stage imports the stages
before it, and those run when imported, so nothing has to be run first. The one exception is
stage 10 and 11: run `python3 stage10_cache.py` once before `who_is_hit_mc.py` or
`national_cost_mc.py`.

## What should come out

A clean run of these exact files gave the contents of `expected/`. The results are deterministic
for a given seed, so your files should match byte for byte on the same numpy version; on another
version the last digit may differ.

| Check | Value |
| --- | --- |
| Adults with at least one serious harm (stage10_cache.py) | 21.4% in 2025, 26.8% in 2026, 36.4% year to Nov 2027, 42.9% year to Nov 2028 |
| Major-outage rate, 2025 = 1 (national_cost_mc.py, Checks) | 1.47, 1.75, 1.65 |
| Hartford County, year to Nov 2027 (who_is_hit_mc.py) | 35.9% (26 to 55) |
| National cost, defence plus failure (national_cost_mc.py) | $443B, $547B, $726B, $877B |

## The stages

| Stage | Script | What it adds | Seconds |
| --- | --- | --- | --- |
| 1 | individual_impact_mc.py | Harm to one US adult, 2025 against the year to Nov 2027 | 1 |
| 2 | reaction_loops_mc.py | Six reaction loops (patch whiplash, capability trap and others) | 3 |
| 3 | critical_infrastructure_mc.py | Internet, banking, water, power and fuel, event by event | 6 |
| 4 | sector_cascades_mc.py | Cascades between those sectors | 9 |
| 5 | ai_timeline_mc.py | AI drivers on a timeline, calibrated to 2026 | 12 |
| 6 | state_actors_mc.py | State actors as regimes | 23 |
| 7 | flaw_stock_mc.py | Stock of software flaws: found, fixed, deployed; scenario table | 114 |
| 8 | goods_stock_mc.py | Supply chains: blood, devices, medicines, food, cold chain, pay | 38 |
| 8 | drill_large.py | Detail on large supply incidents | 37 |
| 9 | coupled_mc.py | All stocks coupled month by month; leave-one-out tests | 222 |
| 9 | recency_check.py | Recency correction and the "2026 was a one-off" world | 130 |
| | stress_rapid_rise.py, stress_break_ins.py | Stress tests | 41, 34 |
| 10 | stage10_cache.py | Saves per-draw results for stages 10 and 11 (`stage10_cache.npz`, 80 MB) | 138 |
| 10 | who_is_hit_mc.py | Split by income, race and Hartford County town | 30 |
| 11 | national_cost_mc.py | National cost of defence plus failure | 3 |

## Settings

Set these as environment variables.

| Variable | Default | Effect |
| --- | --- | --- |
| SEED | 20261122 | Random seed for every stage. Use the same value for all commands in a run. |
| S10, S11 | 11, 12 | Extra seed offsets for the inputs that stages 10 and 11 draw themselves. |
| FAST | unset | `FAST=1 python3 coupled_mc.py` skips the leave-one-out tests. |
| QUICK | unset | `QUICK=1 python3 flaw_stock_mc.py` skips the scenario table. |

All runs use 200,000 draws.

## Inputs

- Every model input is written in the script that uses it and tagged `[DATA]`,
  `[DATA->JUDGMENT]` or `[JUDGMENT]`, with its source or reasoning in the comment beside it.
- `stage10/hartford_county_inputs.csv` holds the 29 Hartford County towns and the state row.
  It comes from DataHaven's public repository (github.com/CT-Data-Haven/2024acs, commit 9d30ed4,
  29 Jan 2026): 2024 ACS 5-year town profiles and Community Wellbeing Survey town estimates.
  `extract_hartford_inputs.py` rebuilds it from a clone of that repository.

## Notes

- `stage10_cache.npz` is not included because of its size. `stage10_cache.py` rebuilds it.
- Running a script rewrites the result files in this folder. `expected/` is never touched.
- `expected/reports/` holds the printed report of each stage from the clean run.
