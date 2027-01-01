#!/bin/bash
# Re-run every experiment of the paper from scratch, then regenerate tables, macros, figures and the PDF.
#   bash run_all.sh [N_PARALLEL]          (default 4 worker processes; about 2 hours on a 4-core CPU for the SynLedger
#                                          experiments, plus several hours for the real-data ones of Section VI-I, see README)
# Results go to ../results (pickles + logs), the dataset/detector cache to ../cache, the paper to ../paper.
# The real-data experiments read 37 days of public Ethereum traces once (about 11 GB of transfer, 1.1 GB on disk; anonymous
# S3, HTTPS_PROXY is honoured).  R1 needs about 9 GB of memory per job, R2 to R5 about 2.5 GB.  BETA_SKIP_REAL=1 skips them
# and keeps the shipped results/real_*.pkl.
# The LLM experiments (exp_llm.py) re-score the shipped answer cache (results/llm_cache/*.jsonl) without any model;
# answers missing from the cache need Ollama (https://ollama.com) with the three models pulled, about 11 h on a laptop
# CPU, and for gpt-oss-20b a llama.cpp server (BETA_LLAMACPP=http://127.0.0.1:8099, see README).  BETA_SKIP_LLM=1 skips them and keeps the shipped results/llm_*_seed0.pkl.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
NPAR="${1:-4}"
PY="${PYTHON:-python3}"
export BETA_OUT="${BETA_OUT:-$ROOT/results}" BETA_CACHE="${BETA_CACHE:-$ROOT/cache}"
export BETA_LOGS="${BETA_LOGS:-$BETA_OUT/logs}" BETA_PAPER="${BETA_PAPER:-$ROOT/paper}" BETA_FIG="${BETA_FIG:-$ROOT/paper/figures}"
export OMP_NUM_THREADS=1 PYTHONWARNINGS="ignore::FutureWarning"
cd "$HERE"
SEEDS=$("$PY" -c "import common as C; print(' '.join(map(str, C.EVAL_SEEDS)))")
ASEEDS=$("$PY" -c "import common as C; print(' '.join(map(str, C.ATTACK_SEEDS)))")

jobs=("exp_dev.py" "exp_dev_guard.py" "exp_dev_dedup.py")                # development seeds only
for s in $SEEDS; do jobs+=("exp_main.py $s"); done                 # RQ1, RQ2, RQ4-RQ6 (builds the per-seed caches)
for k in omega n_decoys p_lowrisk ev_per_acct undecoded_swap_rate; do jobs+=("exp_sweeps.py $k"); done   # longest jobs early
for s in $ASEEDS; do jobs+=("exp_attacks.py $s"); done             # RQ3: mimicry, dust, slow laundering
for s in $ASEEDS; do jobs+=("exp_slow.py $s"); done                # RQ3: slow laundering with re-fitted weights
jobs+=("exp_typology.py")
for s in $SEEDS; do jobs+=("check_invariants.py $s"); done         # Definition 1, Proposition 1, Theorem 2 checks
"$PY" run_jobs.py "$NPAR" "${jobs[@]}"
"$PY" run_jobs.py 1 "exp_release.py" "exp_dev_release.py"          # need main_seed*.pkl
vjobs=(); for s in $SEEDS; do vjobs+=("exp_vr.py $s"); done        # RQ2, RQ3: Value Reconciliation (after exp_attacks.py)
"$PY" run_jobs.py "$NPAR" "${vjobs[@]}"
if [ "${BETA_SKIP_LLM:-0}" != 1 ]; then                            # RQ6 with real LLMs (needs the seed-0 cache)
  mkdir -p "$BETA_LOGS"
  for m in llama3.2:3b gemma3:4b qwen3:8b; do
    "$PY" exp_llm.py "$m" 0 30 clean,inject > "$BETA_LOGS/llm_${m//[:\/]/_}.log" 2>&1
  done
fi
if [ "${BETA_SKIP_REAL:-0}" != 1 ]; then                           # RQ7: nine days of Ethereum mainnet
  "$PY" real_data.py                                               # fetch traces + 28-day prior inflow (cached)
  "$PY" run_jobs.py 1 "exp_real.py inject 0" "exp_real.py inject 1" "exp_real.py inject 2" "exp_real.py ronin" \
                     "exp_real.py trailcheck" "exp_real.py diag 0"
  "$PY" run_jobs.py 1 "exp_real_thefts.py"                         # R2: three thefts (writes the flat arrays of real_lean.py)
  rjobs=(); for s in 0 1 2; do for p in mimicry dust slow; do rjobs+=("exp_real_attacks.py $s $p"); done; rjobs+=("exp_real_budget.py $s" "exp_real_checks.py $s"); done
  "$PY" run_jobs.py "${BETA_REAL_NPAR:-2}" "${rjobs[@]}"           # R3, R4 and the checks of Section VI-B
  "$PY" run_jobs.py 1 "exp_real_llm.py prompts"                    # R5: language models on real evidence (cached answers)
  if [ "${BETA_SKIP_LLM:-0}" != 1 ]; then
    for m in llama3.2:3b gemma3:4b qwen3:8b gpt-oss:20b; do "$PY" run_jobs.py 1 "exp_real_llm.py answer $m"; done
  fi
  "$PY" run_jobs.py 1 "exp_real_llm.py score"
  "$PY" exp_dev_vr.py fetch                                        # development window of VR (24 May to 1 June 2022)
  "$PY" run_jobs.py "${BETA_REAL_NPAR:-2}" "exp_dev_vr.py 100" "exp_dev_vr.py 101" "exp_dev_vr.py 102"
  "$PY" run_jobs.py "${BETA_REAL_NPAR:-2}" "exp_real_vr.py 0" "exp_real_vr.py 1" "exp_real_vr.py 2"      # R6
  for k in upbit cream lcx harmony deribit ronin arthur revest; do "$PY" exp_real_cases.py fetch "$k"; "$PY" run_jobs.py 1 "exp_real_cases.py run $k"; done   # R2
  for k in bzx wazirx bingx unibtc radiant bybit zkswap truebit; do "$PY" exp_real_labels.py fetch "$k"; "$PY" run_jobs.py 1 "exp_real_labels.py run $k"; done   # R8
  for k in upbit cream lcx harmony deribit window; do              # R7: the agent (answers are cached in results/llm_cache)
    "$PY" run_jobs.py 1 "exp_agent.py prepare $k" "exp_agent.py score gpt-oss-20b $k"
  done                                                             # new answers: exp_agent.py answer gpt-oss-20b http://127.0.0.1:8099
fi
"$PY" run_jobs.py 1 "exp_scale.py"                                 # timed alone, so latencies are not inflated
grep -l "Traceback" "$BETA_LOGS"/*.log && { echo "some experiment failed (see logs above)"; exit 1; } || true

"$PY" tables.py                                                    # tables/*.tex and tables/macros.tex
"$PY" llm_tables.py                                                # tables/tab_llm*.tex, macros_llm.tex, llm_prompt.tex
"$PY" vr_tables.py; "$PY" agent_tables.py; "$PY" label_tables.py                          # tables of VR, the thefts and the agent
"$PY" make_figures.py                                              # paper/figures/fig_*.pdf
"$PY" build_tex.py                                                 # main_src.tex, supplement_src.tex -> *.tex
bash compile.sh
