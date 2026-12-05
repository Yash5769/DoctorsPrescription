#!/usr/bin/env bash
# Runs or resumes the ABL-PRE1 screen (four preprocessing operations, seed 1, one after another).
# Safe to start again after any interruption: finished runs are skipped, unfinished ones resume
# from last.pt. Do not start it twice at once.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=src
P=/c/Users/yash/venvs/doctors-gpu/Scripts/python.exe
for op in stretch median binarize deskew; do
  id=EXP-B1-P1-${op^^}-S1
  [ -f "runs/$id/summary.json" ] && { echo "$id already finished"; continue; }
  extra=""
  [ -f "runs/$id/last.pt" ] && { extra="--resume"; cp "runs/$id/last.pt" "runs/$id/last_before_resume_$(date +%Y%m%d-%H%M%S).pt"; }
  echo "$(date '+%F %T') starting $id $extra"
  $P -m rxpipeline.htr.train --config "configs/htr/b1_iam_pre_$op.toml" --exp_id "$id" \
     --set train.save_every=0 --set train.seed=1 $extra 2>&1 | tee -a "runs/console_$id.log" | cut -c1-110
  [ -f "runs/$id/summary.json" ] || { echo "$id did not finish; stopping"; exit 1; }
done
echo "$(date '+%F %T') ABL-PRE1 screen finished"
