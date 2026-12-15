#!/bin/bash
# Tool setup for the Altera flow on ACES; sourced by the job scripts that
# `iter_manager_altera.py jobs` writes.
#
# The oneAPI FPGA compiler and Quartus Prime Pro are not installed on ACES yet,
# so their locations are not known here. Once they are, set the two paths below
# (or export them before submitting) and this file needs no other change.
#
#   WA_ONEAPI_SETVARS   path of the oneAPI setvars.sh that puts icpx on PATH
#   QUARTUS_ROOTDIR     Quartus Prime Pro install (the folder holding bin/quartus_sh)
: "${WA_ONEAPI_SETVARS:=}"
: "${QUARTUS_ROOTDIR:=}"

if [ -n "$WA_ONEAPI_SETVARS" ]; then
    # setvars.sh reads unset variables; job scripts run with `set -u`
    set +u; source "$WA_ONEAPI_SETVARS" >/dev/null; set -u
fi
if [ -n "$QUARTUS_ROOTDIR" ]; then
    export QUARTUS_ROOTDIR
    export PATH="$QUARTUS_ROOTDIR/bin:$PATH"
fi
command -v icpx >/dev/null || echo "modules_altera.sh: icpx is not on PATH; set WA_ONEAPI_SETVARS" >&2
command -v cmake >/dev/null || echo "modules_altera.sh: cmake is not on PATH" >&2
command -v parallel >/dev/null || echo "modules_altera.sh: GNU parallel is not on PATH" >&2
