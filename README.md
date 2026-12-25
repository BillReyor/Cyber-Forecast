# Cyber Forecast

How likely is it that a cyberattack or a software failure will seriously disrupt an ordinary
American's life over the next two years? This project estimates that with a simulation, and keeps
score of its own predictions.

**In the year to November 2027, about 40% of US adults are expected to face at least one serious cyber
harm, up from about 21% in 2025.** The plausible range is wide: 28% to 65%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/headline-dark.svg">
  <img alt="Chance of at least one serious cyber harm per US adult: 21% in 2025, 27% in January to November 2026, 40% in the year to November 2027 and 50% in the year to November 2028, each with a wide range" src="charts/headline-light.svg">
</picture>

A "serious harm" is any of these: losing money to a scam, having an account taken over, an outage
with real consequences (a missed flight, no access to money), disrupted medical care, a shortage of
something you need, or losing water, power or fuel.

## What the model finds

### Outages, account takeovers and scams do most of the harm

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/harms-dark.svg">
  <img alt="Average yearly chance of each kind of harm, 2025 against the year to November 2027. Serious outages, account takeovers and scams are the largest and all grow" src="charts/harms-light.svg">
</picture>

Dramatic events, such as attacks on the power grid, add little to the average person's risk. Everyday
failures add most of it.

### The cost of failure outgrows spending on defence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/cost-dark.svg">
  <img alt="Average yearly US cost, split into defence spending and the cost of failure. The cost of failure grows much faster" src="charts/cost-light.svg">
</picture>

The chart shows averages, which a few very bad outcomes pull up. The middle estimate of the total is
$441 billion for 2025, $809 billion for the year to November 2027 (range $607 billion to $1.3
trillion) and about $1.0 trillion for the year after.

### People without savings are least able to absorb it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/income-dark.svg">
  <img alt="Share of adults who are hit by a serious harm and could not cover a 400 dollar emergency from cash: 36% under 25,000 dollars of family income, falling to 5% at 100,000 dollars or more" src="charts/income-light.svg">
</picture>

The chance of being hit differs only modestly by income. The chance of being hit *with nothing to fall
back on* differs about sevenfold.

## How it works

The model simulates the next two years 400,000 times. Each run draws a different plausible set of
assumptions, such as how fast AI finds software flaws or how quickly organisations install fixes.
Runs that match what really happened in 2026 count for more. The spread of the results gives the
ranges.

```mermaid
flowchart TD
    AI["AI gets better at finding<br>and exploiting software flaws"] --> F["More flaws found"]
    AI --> A["More attacks"]
    F --> P["More fixes to install"]
    F --> A
    P --> O["Outages from<br>rushed or failed changes"]
    A --> B["Break-ins and stolen data"]
    B --> S["Scams and account takeovers"]
    B --> D["Disrupted care, supplies<br>and utilities"]
    O --> H["Serious harm to people,<br>and the national cost"]
    S --> H
    D --> H
    O -. wears down defenders .-> P
    B -. wears down defenders .-> P
```

1. **Start from measured facts.** Surveys and official counts set the 2025 starting point: how many
   people lose money to scams, have accounts taken over, and so on.
2. **Follow the flaws.** Software flaws are found, fixed, and finally patched by the people who use
   the software. Attackers exploit whatever is still open.
3. **Follow the consequences.** Break-ins feed fraud and disrupt hospitals and suppliers. The rush of
   fixes causes outages of its own.
4. **Let things feed back.** Worn-out defenders patch more slowly, stolen data piles up, and criminals
   reinvest what they take.
5. **Match 2026.** Runs are weighted by how well they fit twelve observations from 2026, including new
   flaws, exploited flaws and data breaches. Breach counts get special care: a notice is often logged
   months after the break-in, and counts can rise because reporting changed. The model allows for both.
6. **Allow for being wrong about the trend.** In a share of runs, 2026 was a one-off jump and AI stops
   getting better at this.

## Does it work?

The model was fitted to January-August 2026 only, then asked to predict the following months.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/backtest-dark.svg">
  <img alt="Two charts of monthly counts in 2026 with the model's predictions for September to December. The outcomes fall inside the predicted ranges" src="charts/backtest-light.svg">
</picture>

| Typical miss, September-November | Model | "Same as August" | "The trend continues" |
| --- | --- | --- | --- |
| New software flaws | 13% | 36% | 13% |
| Flaws added to CISA's exploited list | **18%** | 35% | 38% |

It clearly beats both simple guesses on exploited flaws, and ties with a plain trend line on new
flaws. It leaned low on US data breaches in the third quarter: 1,256 against a prediction of 1,073, though
within its range of 873 to 1,322.

Real predictions for 2027 are saved in [`forecast_log/`](forecast_log/) and will be scored as the
numbers come in.

## Read this before quoting it

- **It is a set of reasoned assumptions, not a measurement.** Many inputs are judgments, because nobody
  measures the thing in question. Every input in the code is marked `[DATA]`, `[DATA->JUDGMENT]` or
  `[JUDGMENT]`, with its source or reasoning.
- **The test above is not a blind one.** The model was designed by people who had already seen the
  autumn of 2026.
- **The headline cannot be checked directly.** No one counts how many adults suffer "at least one
  serious cyber harm".
- **Nobody knows how much of the rise in breaches is real.** In the third quarter of 2026, more than 40%
  of the counted breaches came with no stated cause, and health breaches reported to the government
  barely rose. The model treats part of the increase as reporting, which is a judgment.
- **The second year is much less certain than the first.** Quote the range, not just the middle.
- **Group differences are not causes.** Results by income, race and town come from differences in
  savings and past losses.
- It is not advice about any person, company or town.

## Run it yourself

You need Python 3, [numpy](https://numpy.org) and about 10 GB of free memory. Nothing else, and no
network access.

```bash
pip install numpy
sh run_all.sh          # everything, roughly 30 minutes
sh run_all.sh final    # the headline, town and cost results only, roughly 5 minutes
```

Reports are written to `out/`. Compare them with [`expected/`](expected/), which holds the results
shown here. Small differences between computers are normal. Different random seeds move the 2027
and 2028 headlines by about 1 point.

To try your own assumptions, change the numbers in a script and run it again. `SEED=1 sh run_all.sh`
uses a different random seed.

<details>
<summary><b>What each file does</b></summary>

| File | Purpose |
| --- | --- |
| `individual_impact_mc.py` | Starting point: yearly harm to one US adult |
| `reaction_loops_mc.py` | How organisations, criminals and the public react |
| `critical_infrastructure_mc.py` | Internet, banking, water, power and fuel failures |
| `sector_cascades_mc.py` | How a failure in one sector spreads to others |
| `ai_timeline_mc.py` | How fast AI capability grows for attackers and defenders |
| `state_actors_mc.py` | State-backed attacks, from calm to crisis |
| `flaw_stock_mc.py` | Software flaws found, fixed and exploited; the fit to 2026 |
| `goods_stock_mc.py`, `drill_large.py` | Blood, devices, medicines, food, refrigeration and pay |
| `coupled_mc.py` | Joins everything, month by month, with feedback |
| `recency_check.py` | Corrects for leaning too hard on recent years |
| `stage10_cache.py` | Produces the headline figures and saves every run |
| `who_is_hit_mc.py` | Results by income, race and Hartford County, Connecticut, town |
| `national_cost_mc.py` | National cost |
| `scorecard.py`, `observations.csv` | Tests predictions against real counts |
| `stress_rapid_rise.py`, `stress_break_ins.py` | What happens under harsher assumptions |
| `charts.py` | Draws the charts on this page from `expected/` |
| `extract_hartford_inputs.py` | Rebuilds the town input table |
| `archive_2026-11-22/` | An earlier edition, kept for reference |

</details>

<details>
<summary><b>Scoring new months</b></summary>

Add the new counts to `observations.csv`, then run `python3 scorecard.py`. It repeats the test above
and scores every saved forecast. `python3 scorecard.py log 2027-01-31` saves a new forecast under that
name, and never overwrites an old one.

</details>

## Data sources

- **Flaws and attacks:** [NVD](https://nvd.nist.gov), [CISA's exploited-flaw
  list](https://www.cisa.gov/known-exploited-vulnerabilities-catalog), Google Threat Intelligence, the
  [Identity Theft Resource Center](https://www.idtheftcenter.org/wp-content/uploads/2026/07/ITRC-H1-2026-Data-Breach-Report.pdf),
  health breaches reported to HHS (via [HIPAA
  Journal](https://www.hipaajournal.com/october-2026-healthcare-data-breach-report/)) and Verizon's
  breach report.
- **People and money:** Pew Research Center, Gallup, the Federal Reserve's household survey, FBI, FTC
  and Gartner.
- **Hartford County towns:** [DataHaven](https://github.com/CT-Data-Haven/2024acs), from the American
  Community Survey and the DataHaven Community Wellbeing Survey.

Each figure's source is given beside it in the code.
