#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --account=amsc011
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --constraint=cpu
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# The entry point for every design-space sweep. One group per invocation; the
# group's parameters come from slurm/sweeps.tsv, never from a per-group script.
#
#   sbatch slurm/sweep.sh 3l_sz64_l3              # all reuse factors in the row
#   sbatch slurm/sweep.sh 3l_sz64_l3 --rf 1,4     # a subset
#   sbatch slurm/sweep.sh gf22_lhs_3l --n-lhs 10000 \
#          --exclude gf22fdx/gf22_lhs_3layer_500.txt
#   sbatch slurm/sweep.sh 45nm_sz128_2l --rf 1 --qos regular --time 1-22:00:00
#   bash   slurm/sweep.sh 1l_base --list          # show the row and exit
#   bash   slurm/sweep.sh 1l_base --check         # plan + sbatch --test-only, builds nothing
#   DRY_RUN=1 bash slurm/sweep.sh 1l_base         # build everything, submit nothing
#
# Options:
#   --rf LIST       reuse factors to run (default: the row's rf column)
# Defaults below come from slurm/defaults.json (sweep); they are starting points,
# so pick per run from make check-jobs and sweep-estimate.
#   --nodes N       synthesis nodes per group (default 1)
#   --parallelism N synthesis slots per node (default: the license seats in
#                   license_servers_perlmutter.json / nodes, at most 100). nodes x
#                   slots may not exceed the seats: each slot holds one license.
#   --mem SIZE      memory per node (default 0 = all of it, ~488G on a CPU node;
#                   older runs used 200G, the sz64 groups 400G). Required with
#                   --qos shared, which does not give a whole node.
#   --memfree SIZE  start a design only while the node has this much free memory
#                   (GNU parallel --memfree; default 64G, 0 disables). Catapult
#                   peak memory per design ranges from <2G to ~19G, so a fixed
#                   slot count alone gets designs OOM-killed. The value is read
#                   from /proc/meminfo, which ignores the ~27G SLURM keeps back
#                   on each node, hence 64G and not ~20G.
#   --qos NAME      SLURM QOS for the synthesis nodes (default express_amsc)
#   --time HH:MM:SS wall time per synthesis node (default 05:30:00)
#   --n-lhs N       LHS sample count for the sampled modes
#   --exclude PATH  archive-relative candidates file to exclude (archive_lhs only)
#   --candidates P  use this candidates file instead of the row's
#   --list          print the resolved row and exit
#   --check         print the resolved plan, validate one synthesis job script
#                   with sbatch --test-only, and exit (no models, no runs)

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CATALOG="${REPO_DIR}/slurm/sweeps.tsv"
SITE="python3 ${REPO_DIR}/slurm/site_config.py"
ARCHIVE_BASE=$($SITE get archive)
BASE_FLOW_CFG="${REPO_DIR}/configs/catapult_flow/config_catapult_flow.json"
VENV=$($SITE venv)
CATAPULT_SHELL="${REPO_DIR}/$($SITE get catapult_launcher)"

GROUP="${1:-}"
[[ -n "$GROUP" && "$GROUP" != -* ]] || {
    echo "usage: sweep.sh <group> [options]   (groups: $(awk -F'\t' '!/^#/ && NF{print $1}' "$CATALOG" | tr -d ' ' | paste -sd, -))" >&2
    exit 2
}
shift

dflt() { python3 "${REPO_DIR}/slurm/defaults_config.py" sweep "$1"; }
RF_LIST=""; N_NODES=$(dflt nodes); PARALLELISM=""; MEM_PER_NODE=$(dflt mem); MEMFREE=$(dflt memfree)
SLURM_QOS_SYNTH=$(dflt qos); SLURM_TIME=$(dflt time); SLOTS_MAX=$(dflt slots_per_node_max)
N_LHS=""; EXCLUDE=""; CANDIDATES_OVERRIDE=""; LIST_ONLY=0; CHECK_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rf)          RF_LIST="$2"; shift 2 ;;
        --nodes)       N_NODES="$2"; shift 2 ;;
        --parallelism) PARALLELISM="$2"; shift 2 ;;
        --mem)         MEM_PER_NODE="$2"; shift 2 ;;
        --memfree)     MEMFREE="$2"; shift 2 ;;
        --qos)         SLURM_QOS_SYNTH="$2"; shift 2 ;;
        --time)        SLURM_TIME="$2"; shift 2 ;;
        --n-lhs)       N_LHS="$2"; shift 2 ;;
        --exclude)     EXCLUDE="$2"; shift 2 ;;
        --candidates)  CANDIDATES_OVERRIDE="$2"; shift 2 ;;
        --list)        LIST_ONLY=1; shift ;;
        --check)       CHECK_ONLY=1; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
if [[ "$SLURM_QOS_SYNTH" == shared && "$MEM_PER_NODE" == 0 ]]; then
    echo "error: --qos shared needs an explicit --mem (0 asks for a whole node)" >&2
    exit 2
fi

source "$VENV"
cd "$REPO_DIR"

# ── Resolve the catalog row ───────────────────────────────────────────────────
SPEC="python3 -m slurm.sweeplib.sweep_spec"   # run from $REPO_DIR (cd above)
read_field() { $SPEC "$GROUP" --catalog "$CATALOG" field "$1"; }
export REPO_DIR GROUP

$SPEC "$GROUP" --catalog "$CATALOG" check

MODE=$(read_field mode)
TECH=$(read_field tech)
[[ -n "$RF_LIST" ]] || RF_LIST=$(read_field rf)
ROW_CANDIDATES=$(read_field candidates)

echo "=== $($SPEC "$GROUP" --catalog "$CATALOG" summary)"
if (( LIST_ONLY )); then exit 0; fi

LM_LICENSE_FILE=$($SITE licenses)
export LM_LICENSE_FILE

# Each slot runs one Catapult and holds one license, so nodes x slots may not
# exceed the seats the license file lists (5 CatapultUltra on fasic-135413).
LICENSE_SEATS=$($SITE seats)
[[ -n "$PARALLELISM" ]] || PARALLELISM=$(( LICENSE_SEATS / N_NODES < SLOTS_MAX ? LICENSE_SEATS / N_NODES : SLOTS_MAX ))
if (( PARALLELISM < 1 || N_NODES * PARALLELISM > LICENSE_SEATS )); then
    echo "error: ${N_NODES} nodes x ${PARALLELISM} slots needs more than the ${LICENSE_SEATS} license seats in license_servers_perlmutter.json" >&2
    exit 2
fi

SLURM_ACCOUNT=$($SITE get account)
SLURM_CONSTRAINT=cpu
SLURM_QOS="$SLURM_QOS_SYNTH"
export REPO_DIR VENV LM_LICENSE_FILE N_NODES PARALLELISM MEM_PER_NODE MEMFREE \
       SLURM_ACCOUNT SLURM_QOS SLURM_TIME SLURM_CONSTRAINT

source "${REPO_DIR}/slurm/sweeplib/orchestrate.sh"

if (( CHECK_ONLY )); then
    echo "Plan: rf=${RF_LIST}  nodes=${N_NODES} x ${PARALLELISM} slots  mem=${MEM_PER_NODE} (0 = whole node)"
    echo "      memfree=${MEMFREE}  qos=${SLURM_QOS}  time=${SLURM_TIME}  account=${SLURM_ACCOUNT}"
    echo "      output: ${SCRATCH}/catapult_${GROUP}_rf<RF>/run_*/; licenses: ${LM_LICENSE_FILE}"
    CHECK_DIR=$(mktemp -d)
    mkdir -p "${CHECK_DIR}/slurm_logs"
    RUN_DIR="$CHECK_DIR" BASE="$CHECK_DIR" RF="${RF_LIST%%,*}"
    script=$(make_synth_script check /dev/null)
    echo "Synthesis job script (one per node per round):"
    sbatch --test-only "$script" 2>&1 | sed 's/^/  /'
    status=${PIPESTATUS[0]}
    rm -rf "$CHECK_DIR"
    exit "$status"
fi

# ── Candidates, for the sampled modes ─────────────────────────────────────────
CANDIDATES=""
if [[ "$MODE" != "cartesian" ]]; then
    if [[ -n "$CANDIDATES_OVERRIDE" ]]; then
        CANDIDATES="$CANDIDATES_OVERRIDE"
    else
        CANDIDATES="${ARCHIVE_BASE}/${ROW_CANDIDATES}"
    fi
    if [[ ! -f "$CANDIDATES" ]]; then
        echo "=== Generating candidates for ${GROUP} ==="
        if [[ "$MODE" == "archive_lhs" ]]; then
            exclude_arg=()
            [[ -n "$EXCLUDE" ]] && exclude_arg=(--exclude "${ARCHIVE_BASE}/${EXCLUDE}")
            PYTHONPATH="${REPO_DIR}" python3 -m slurm.tools.sample_lhs_from_archive \
                --layers "$(read_field n_layers)" --n "${N_LHS:-5000}" \
                "${exclude_arg[@]}" --out "$CANDIDATES"
        else
            python3 -m slurm.sweeplib.candidates \
                --group "$GROUP" ${N_LHS:+--n-lhs "$N_LHS"} --out "$CANDIDATES"
        fi
    fi
    echo "Candidates: $(wc -l < "$CANDIDATES") designs at $CANDIDATES"
fi

# ── One run per reuse factor ──────────────────────────────────────────────────
for RF in ${RF_LIST//,/ }; do
    echo ""
    echo "=== ${GROUP}  RF=${RF} ==="
    BASE="${SCRATCH}/catapult_${GROUP}_rf${RF}"
    export GROUP RF BASE

    if [[ "$MODE" == "cartesian" ]]; then
        # iter_manager creates the run directory itself, so don't pre-create one
        # here: a second, empty run_* would confuse the newest-run lookup below
        # and the archiving tools. Stage the model space next to it instead.
        mkdir -p "$BASE"
        GEN_CFG="${BASE}/.gen_model_config_pending.json"
        $SPEC "$GROUP" --catalog "$CATALOG" gen-config "$GEN_CFG"
        FLOW_SETS=$($SPEC "$GROUP" --catalog "$CATALOG" flow-sets "$RF")
        python iter_manager_catapult.py \
            -o "$BASE" \
            --gen_model_config_json "$GEN_CFG" \
            --flow_config_json "$BASE_FLOW_CFG" \
            $FLOW_SETS \
            --catapult_shell "$CATAPULT_SHELL" \
            --flow_tcl util/catapult_hls4ml_flow.tcl \
            --cartesian \
            --prepare-only

        # Adopt the run directory iter_manager just created.
        RUN_DIR=$(ls -dt "${BASE}"/run_*/ 2>/dev/null | head -1)
        RUN_DIR="${RUN_DIR%/}"
        [[ -n "$RUN_DIR" && -f "${RUN_DIR}/joblist.txt" ]] \
            || { echo "ERROR: no joblist under $BASE" >&2; exit 1; }
        mv "$GEN_CFG" "${RUN_DIR}/gen_model_config.json"
        mkdir -p "${RUN_DIR}/tarballs" "${RUN_DIR}/slurm_logs"
        JOBLIST="${RUN_DIR}/joblist.txt"
        echo "  Run dir: $RUN_DIR"
    else
        RUN_DIR="${BASE}/run_$(date '+%Y%m%d_%H%M%S')_$(python3 -c 'import uuid; print(uuid.uuid4().hex[:8])')"
        mkdir -p "${RUN_DIR}/tarballs" "${RUN_DIR}/slurm_logs"
        JOBLIST="${RUN_DIR}/joblist.txt"
        echo "  Run dir: $RUN_DIR"
        python3 -m slurm.sweeplib.build_joblist \
            --group "$GROUP" --candidates "$CANDIDATES" \
            --run-dir "$RUN_DIR" --rf "$RF" --flow-config "$BASE_FLOW_CFG"
    fi
    export RUN_DIR JOBLIST

    run_group
done

echo ""
echo "${GROUP}: sweep complete (rf ${RF_LIST})."
