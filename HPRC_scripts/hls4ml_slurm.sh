#!/bin/bash
#SBATCH --output=out
#SBATCH --error=error
#
# One Vivado campaign: runs iter_manager over model batches START..END-1, one
# srun step per batch. Submit it through runner.sh, which passes the campaign's
# job name and resources to sbatch; the campaign's settings are in
# campaigns/<name>.env.
#
#   sbatch [options] hls4ml_slurm.sh <campaign> START_CONFIG END_CONFIG

set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 CAMPAIGN START_CONFIG END_CONFIG"
    exit 1
fi

CAMPAIGN="$1"
START_CONFIG="$2"
END_CONFIG="$3"

# -------------------------------
# 1. Set up the environment
# -------------------------------
export REPO_DIR="${SCRATCH}/wa-hls4ml-search/"
export MODULE_PATH="${REPO_DIR}/HPRC_scripts/modules.sh"
export VENV_PATH="${REPO_DIR}/HPRC_scripts/venv/bin/activate"
export VIVADO_SETUP_PATH="${VIVADO_SETUP_PATH:-/sw/hprc/sw/amd/Vivado/2024.2/settings64.sh}"
export HLS_PROJ_OUT="${REPO_DIR}/hlsproj/output"

# Campaign settings, with the defaults most campaigns share.
ITER_MANAGER=iter_manager_v2.py
PYTHON_ENV=conda        # conda: the wa-hls4ml conda env; venv: HPRC_scripts/venv
UDEV_PRELOAD=""
LOG_STDERR=""
source "${REPO_DIR}/HPRC_scripts/campaigns/${CAMPAIGN}.env"

if [ -n "$UDEV_PRELOAD" ]; then
    export LD_PRELOAD="/lib/x86_64-linux-gnu/libudev.so.1"
fi

source $MODULE_PATH

if [ "$PYTHON_ENV" = conda ]; then
    source activate wa-hls4ml
    which python
    PYTHON=(conda run --no-capture-output --name wa-hls4ml python3)
else
    if [ -f $VENV_PATH ]; then
        source $VENV_PATH
        echo "Activated virtual environment."
    else
        echo "Warning: Virtual environment not found."
    fi
    PYTHON=(python)
fi

# Source Vivado settings
if [ -f $VIVADO_SETUP_PATH ]; then
    source $VIVADO_SETUP_PATH
else
    echo "Warning: Vivado settings script not found."
fi

# -------------------------------
# 2. Run the main Python job
# -------------------------------
# Model batches kept as models/<name>.tar.xz are unpacked on first use.
MODEL_DIR="$(dirname "$(CONFIG=$START_CONFIG; eval echo "$MODELS")")"
if [ ! -d "$MODEL_DIR" ] && [ -f "${REPO_DIR}/models/$(basename "$MODEL_DIR").tar.xz" ]; then
    bash "${REPO_DIR}/models/unpack.sh" "$(basename "$MODEL_DIR")"
fi

echo "Starting the ${ITER_MANAGER} job for ${CAMPAIGN}..."
for (( CONFIG=START_CONFIG; CONFIG<END_CONFIG; CONFIG++ )); do
    LOG="logs/${LOG_PREFIX}${CONFIG}.log"
    CMD=(srun -N 1 -n 1 -c "$CPUS_PER_RUN" --overlap "${PYTHON[@]}" "${REPO_DIR}/${ITER_MANAGER}"
         -f "$(eval echo "$MODELS")"
         -o "$(eval echo "$OUTPUT")"
         --hls4ml_strat "$STRATEGY"
         --rf_upper "$RF_UPPER"
         --rf_lower "$RF_LOWER"
         --rf_step "$RF_STEP"
         --prefix "$REPO_DIR"
         --hlsproj "$HLS_PROJ_OUT"
         --vsynth)
    if [ -n "$LOG_STDERR" ]; then
        "${CMD[@]}" &> "$LOG" &
    else
        "${CMD[@]}" > "$LOG" &
    fi
done
wait
echo "Job completed."
