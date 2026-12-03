#!/bin/bash
# Cleaning benchmark by shadow filtering (tools/analysis/clean_eval.py): rebuilds the 550 mixtures from their seeds and
# scores the cleaning settings on each. Writes only under $OUT. Re-submitting resumes (finished mixtures are skipped).
#   RUN_DIR=... DONOR_DIR=... OUT=$WORK_DIR/clean_eval/spectral_grid \
#   sbatch -o ~/marmoset_work/logs/%x-%A_%a.out --array=0-49 tools/cluster/clean_eval.sbatch --settings grid
# Then, anywhere: python tools/analysis/clean_eval.py grid-report $OUT
#SBATCH --job-name=clean-eval
#SBATCH --partition=elscn.q
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
set -euo pipefail
export PROJECT_DIR="${SLURM_SUBMIT_DIR:-$HOME/marmoset-developmental-agent}"
source "$PROJECT_DIR/tools/cluster/env.sh"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

RUN_DIR="${RUN_DIR:?set RUN_DIR=<the v6 detection run: files/ and calls/>}"
DONOR_DIR="${DONOR_DIR:?set DONOR_DIR=<donor_calls.py output: donors.tsv and audio/>}"
OUT="${OUT:?set OUT=<a new folder>}"
cd "$PROJECT_DIR"
python tools/analysis/clean_eval.py run "$RUN_DIR" "$DONOR_DIR" "$OUT" "$@"
