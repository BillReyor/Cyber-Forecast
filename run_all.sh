#!/bin/sh
# Runs the stages in order and writes each printed report to out/.
#   sh run_all.sh          every stage (about 15 minutes on a 2-core machine)
#   sh run_all.sh final    only the headline, town table and cost table (about 3 minutes)
set -e
cd "$(dirname "$0")"
mkdir -p out
: > out/timings.txt
step() {
  label="$1"; shift
  start=$(date +%s)
  "$@" > "out/$label.txt" 2>&1
  echo "$label  $(( $(date +%s) - start ))s" | tee -a out/timings.txt
}
if [ "$1" != "final" ]; then
  step stage01_individual       python3 individual_impact_mc.py
  step stage02_reaction_loops   python3 reaction_loops_mc.py
  step stage03_infrastructure   python3 critical_infrastructure_mc.py
  step stage04_sector_cascades  python3 sector_cascades_mc.py
  step stage05_ai_timeline      python3 ai_timeline_mc.py
  step stage06_state_actors     python3 state_actors_mc.py
  step stage07_flaw_stock       python3 flaw_stock_mc.py
  step stage08_goods_stock      python3 goods_stock_mc.py
  step stage08_large_incidents  python3 drill_large.py
  step stage09_coupled          python3 coupled_mc.py
  step stage09_recency_check    python3 recency_check.py
  step stress_rapid_rise        python3 stress_rapid_rise.py
  step stress_break_ins         python3 stress_break_ins.py
  step scorecard                python3 scorecard.py
fi
step stage10_cache              python3 stage10_cache.py
step stage10_who_is_hit         python3 who_is_hit_mc.py
step stage11_national_cost      python3 national_cost_mc.py
echo "done; reports are in out/"
