#!/bin/bash
# Background candidates (tools/synth/backgrounds.py): scan call-free night recordings (and a day
# reference) as an array, then select. Reads raw recordings; writes only $WORK_DIR/synth/backgrounds/.
#   J=$(RUN=v4_calls sbatch --parsable -o ~/marmoset_work/logs/%x-%A_%a.out tools/cluster/backgrounds.sbatch scan)
#   RUN=v4_calls sbatch --dependency=afterok:$J --array=0 -o ~/marmoset_work/logs/%x-select-%j.out tools/cluster/backgrounds.sbatch select
# Another recording period (e.g. November 2026) keeps its own candidates and verdicts: RUN_DIR names the folder whose
# files/*.json are pooled (a corpus run, or a folder of links to several runs' files/), BG_DIR the output folder.
#   RUN_DIR=$WORK_DIR/synth/backgrounds_2026/pool BG_DIR=$WORK_DIR/synth/backgrounds_2026 sbatch ... backgrounds.sbatch scan
#SBATCH --job-name=backgrounds
#SBATCH --partition=elscn.q
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
set -euo pipefail
export PROJECT_DIR="${SLURM_SUBMIT_DIR:-$HOME/marmoset-developmental-agent}"
source "$PROJECT_DIR/tools/cluster/env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
RUN_DIR="${RUN_DIR:-$WORK_DIR/corpus/${RUN:?set RUN=<name>, e.g. RUN=v4_calls, or RUN_DIR}}"
BG_DIR="${BG_DIR:-$WORK_DIR/synth/backgrounds}"
STEP="${1:?scan or select}"; shift
cd "$PROJECT_DIR"
PYTHONPATH="$PROJECT_DIR" python tools/synth/backgrounds.py "$STEP" "$RUN_DIR" "$BG_DIR" \
    --task-index "${SLURM_ARRAY_TASK_ID:-0}" --n-tasks 20 "$@"
