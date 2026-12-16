#!/usr/bin/env bash
# Overnight round-2 run: same protocol as the qwen2.5-coder-3b study, on new models.
#
# Every model call goes through the SQLite cache, so the run is resumable: re-running
# this script skips everything already computed. Phases are ordered so that the most
# useful results exist first even if the night is cut short.
#
#   Phase 1 (all models): S1 balanced random (100), S2 first 400 paired functions,
#                         Study A verbalized + logprob (k=0) on S3/S4.
#   Phase 2 (all models): S2 complete (866 functions; first 400 come from cache).
#   Phase 3 (all models): Study A with self-consistency k=5.
#
# Checkpoints: each finished step writes data/results/logs/done/<step>; a rerun skips it
# (and skips loading a model whose steps are all done). Model calls are also cached.
#
# Usage (start or resume):
#   nohup caffeinate -ims bash scripts/overnight.sh >> data/results/logs/overnight.log 2>&1 &
# Stop:  pkill -f overnight.sh; ~/.lmstudio/bin/lms unload --all
set -u
cd "$(dirname "$0")/.."

MODELS=(qwen2.5-coder-7b qwen3-4b phi-4-mini)   # roster names (models.toml)
LMS=~/.lmstudio/bin/lms
VD=.venv/bin/vulndetect
D=data/processed/primevul
R=data/results
LOG=$R/logs
STATUS=$LOG/status.txt
export VULNDETECT_REQUEST_TIMEOUT=600
DONE=$LOG/done
mkdir -p "$LOG" "$DONE"

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$STATUS"; }

lms_id() {  # roster name -> LM Studio model id
  .venv/bin/python -c "from vulndetect.config import get_model_spec; print(get_model_spec('$1').model)"
}

load() {
  local id; id=$(lms_id "$1")
  $LMS unload --all >/dev/null 2>&1
  if ! $LMS load "$id" -c 8192 -y >/dev/null 2>&1; then
    say "LOAD FAILED: $1 ($id) — skipping"; return 1
  fi
  say "loaded $1 ($id)"
}

step() {  # step <label> <command...>; never aborts the whole script
  local label=$1; shift
  if [ -f "$DONE/$label" ]; then say "skip   $label (checkpoint)"; return 0; fi
  say "start  $label"
  if "$@" > "$LOG/$label.log" 2>&1; then say "done   $label"; touch "$DONE/$label"
  else say "FAILED $label (exit $?) — see $LOG/$label.log"; fi
}

need_model() {  # true if any step for this model in the given phase is not yet checkpointed
  local phase=$1 m=$2; shift 2
  for lab in "$@"; do [ -f "$DONE/${phase}_${m}_${lab}" ] || return 0; done
  return 1
}

$LMS server start >/dev/null 2>&1
say "===== overnight run started; models: ${MODELS[*]}"

# ---------------- Phase 1
for M in "${MODELS[@]}"; do
  need_model p1 "$M" S1 S2_400 studyA_k0 || continue
  load "$M" || continue
  step "p1_${M}_S1" $VD run $D/test.jsonl --sample 100 --balanced --few-shot 3 -m "$M" --out $R/r2_${M}_S1.jsonl
  step "p1_${M}_S2_400" $VD run $D/test_paired.jsonl --sample 400 --few-shot 3 -m "$M" --out $R/r2_${M}_S2_400.jsonl
  step "p1_${M}_studyA_k0" $VD study-a --calib $D/valid.jsonl --eval $D/test_paired.jsonl \
       --calib-n 100 --eval-n 150 --k 0 --max-tokens 512 -m "$M"
  [ -f $R/studyA_${M}_k0_metrics.json ] || cp $R/studyA_${M}_metrics.json $R/studyA_${M}_k0_metrics.json 2>/dev/null
done
say "===== phase 1 complete"

# ---------------- Phase 2
for M in "${MODELS[@]}"; do
  need_model p2 "$M" S2_full || continue
  load "$M" || continue
  step "p2_${M}_S2_full" $VD run $D/test_paired.jsonl --few-shot 3 -m "$M" --out $R/r2_${M}_S2.jsonl
done
say "===== phase 2 complete"

# ---------------- Phase 3
for M in "${MODELS[@]}"; do
  need_model p3 "$M" studyA_k5 || continue
  load "$M" || continue
  step "p3_${M}_studyA_k5" $VD study-a --calib $D/valid.jsonl --eval $D/test_paired.jsonl \
       --calib-n 100 --eval-n 150 --k 5 --max-tokens 512 -m "$M"
done
$LMS unload --all >/dev/null 2>&1
say "===== ALL PHASES COMPLETE"
