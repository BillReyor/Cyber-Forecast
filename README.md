# Cyber outage and harm forecast: Monte Carlo files

Everything needed to reproduce the forecast: 18 Python scripts, two input tables, a run script,
and the outputs of a clean run to compare against.

## Update of 24 December 2026

The windows are unchanged. The model is now fitted to data published up to 23 December 2026.
The previous version, with its outputs, is in `archive_2026-11-22/`.

| At least one serious harm, per US adult | November version | This version |
| --- | --- | --- |
| Year to Nov 2027 | 36.4% (26-56) | 37.5% (27-58) |
| Year to Nov 2028 | 42.9% (28-73) | 44.3% (28-78) |

| What changed | Before | Now | Effect alone on 2027 / 2028, points |
| --- | --- | --- | --- |
| US breaches, against the 2025 pace | 1.10x | 1.21x (ITRC, Jan-Sep) | +1.1 / +1.8 |
| Disclosures, against the 2025 pace | Aug 2.70x | Aug 3.05x, Sep-Nov 4.09x (NVD) | +1.1 / +0.7 |
| Exploitation, Sep-Nov | not used | 2.35x (judgment, from CISA's list) | -0.8 / -1.0 |

- Every observation, with its arithmetic, is beside `OBS` in `flaw_stock_mc.py`.
- Other seeds move the medians by up to 0.4 points. The November files rerun on this machine gave
  36.3% and 42.8%.
- The model still falls short of autumn disclosures (3.41x against 4.09x) and runs above autumn
  exploitation (2.78x against 2.35x).
- The November and December hospital, refrigeration and water reports gave no new rate to fit.
  Those inputs are unchanged.
- `drill_large.py` no longer prints a leftover placeholder line.

## Scorecard

`python3 scorecard.py` (about 2 minutes) tests the model against things that get counted. It fits
the model to January-August 2026 only, predicts the months after, and compares it with two simple
guesses: "same as August" and "the January-August trend continues".

| September-November 2026, typical miss | Model | Same as August | Trend continues |
| --- | --- | --- | --- |
| New software flaws (NVD) | 31%, too low every month | 36% | **13%** |
| Additions to CISA's exploited list | **13%** | 35% | 38% |

- The model beats both guesses on exploitation and loses to a plain trend on new flaws, where every
  month fell outside its 80% range.
- US data compromises, Q3 2026: 1,256 observed, 1,019 (856-1,226) predicted. Too low.
- December so far (23 days, scaled up) shows the same pattern for the two monthly series.
- This is not a blind test. The input ranges were written in November 2026, with the autumn in
  view. It is also a small sample.
- The headline, "at least one serious harm", is not tested here, because nobody counts it.

To score later months, add rows to `observations.csv` and run it again. `forecast_log/` holds saved
predictions; `python3 scorecard.py log YYYY-MM-DD` adds one and never overwrites.

## Requirements

- Python 3 with numpy. Tested with Python 3.12 and numpy 2.5.5 on an Apple silicon Mac
  (the November version: Python 3.13.18 and numpy 2.5.3 on a 2-core, 7 GB machine).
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
version or processor the medians can move by about 0.2 points. `timings.txt` and the times below are
from the November machine.

| Check | Value |
| --- | --- |
| Adults with at least one serious harm (stage10_cache.py) | 21.3% in 2025, 26.9% in 2026, 37.5% year to Nov 2027, 44.3% year to Nov 2028 |
| Major-outage rate, 2025 = 1 (national_cost_mc.py, Checks) | 1.50, 1.84, 1.78 |
| Hartford County, year to Nov 2027 (who_is_hit_mc.py) | 37.1% (26 to 57) |
| National cost, defence plus failure (national_cost_mc.py) | $443B, $557B, $754B, $920B |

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
| | scorecard.py | Backtest, saved forecasts and their scores | about 105 (Mac) |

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
