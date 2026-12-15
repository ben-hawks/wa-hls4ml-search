#!/bin/bash
# Submit one Vivado campaign over model batches START..END-1, one task per batch.
#
#   bash runner.sh <campaign> START_CONFIG END_CONFIG
#
# Campaigns are the files in campaigns/ (bash runner.sh with no arguments lists
# them). Run it from HPRC_scripts/.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -ne 3 ] || [ ! -f "${HERE}/campaigns/$1.env" ]; then
    echo "Usage: $0 CAMPAIGN START_CONFIG END_CONFIG"
    echo "Campaigns: $(cd "${HERE}/campaigns" && ls *.env | sed 's/\.env$//' | tr '\n' ' ')"
    exit 1
fi

source "${HERE}/campaigns/$1.env"
export NUM_TASKS=$(($3 - $2))

sbatch --job-name="$JOB_NAME" $SBATCH_OPTS --ntasks=$NUM_TASKS "${HERE}/hls4ml_slurm.sh" "$1" "$2" "$3"
