#!/usr/bin/env bash
# Contamination phase (study C), then hand over to scripts/overnight.sh (self-consistency).
#
# Per model: (1) detection on the post-cutoff "unseen" pairs via LM Studio,
#            (2) memorization probes (Min-K% Prob, zlib, verbatim extraction) on
#                seen (PrimeVul paired) + unseen functions, directly on the MLX weights.
# Checkpointed like overnight.sh: data/results/logs/done/<step>.
#
# Usage:  nohup caffeinate -ims bash scripts/contamination/run_contamination.sh >> data/results/logs/contamination.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."

# roster name : MLX probe name
MODELS=("pilot-local:qwen2.5-coder-3b" "phi-4-mini:phi-4-mini" "qwen3-4b:qwen3-4b" "qwen2.5-coder-7b:qwen2.5-coder-7b")
LMS=~/.lmstudio/bin/lms
VD=.venv/bin/vulndetect
HARVEST=data/processed/postcutoff/pairs.jsonl
UNSEEN=data/processed/postcutoff/pairs.matched.jsonl   # matched subset, see select_matched.py
SEEN=data/processed/primevul/test_paired.jsonl
R=data/results
LOG=$R/logs
DONE=$LOG/done
STATUS=$LOG/status.txt
export VULNDETECT_REQUEST_TIMEOUT=600
mkdir -p "$LOG" "$DONE" "$R/contam"

say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$STATUS"; }
step() {
  local label=$1; shift
  if [ -f "$DONE/$label" ]; then say "skip   $label (checkpoint)"; return 0; fi
  say "start  $label"
  if "$@" > "$LOG/$label.log" 2>&1; then say "done   $label"; touch "$DONE/$label"
  else say "FAILED $label (exit $?) — see $LOG/$label.log"; fi
}
lms_id() { .venv/bin/python -c "from vulndetect.config import get_model_spec; print(get_model_spec('$1').model)"; }

if [ ! -s "$HARVEST" ]; then say "contamination: $HARVEST missing — run harvest-cves first"; exit 1; fi
[ -s "$UNSEEN" ] || .venv/bin/python scripts/contamination/select_matched.py --max-pairs 200 | tee -a "$STATUS"
$LMS server start >/dev/null 2>&1
say "===== contamination phase started ($(($(wc -l < $UNSEEN) / 2)) unseen pairs)"

for entry in "${MODELS[@]}"; do
  M=${entry%%:*}; P=${entry##*:}
  if [ ! -f "$DONE/c_${M}_unseen" ]; then
    $LMS unload --all >/dev/null 2>&1
    if $LMS load "$(lms_id "$M")" -c 8192 -y >/dev/null 2>&1; then
      say "loaded $M"
      step "c_${M}_unseen" $VD run $UNSEEN --few-shot 3 -m "$M" --out $R/contam/unseen_${P}.jsonl
    else
      say "LOAD FAILED: $M — skipping detection"
    fi
  fi
  $LMS unload --all >/dev/null 2>&1   # free memory for the MLX probe
  step "c_${P}_probe" .venv/bin/python scripts/contamination/memorization_probe.py --model "$P" \
       --data $SEEN --data $UNSEEN --extract --out $R/contam/mem_${P}.jsonl
done
say "===== contamination phase complete"

# Hand over: self-consistency (phase 3) and anything else left in the main queue.
exec bash scripts/overnight.sh
