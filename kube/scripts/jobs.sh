#!/bin/bash
# Apply or delete the rendered Kubernetes jobs START..STOP of a campaign.
#
#   jobs.sh apply|delete <campaign> START STOP [jobs_dir]
#
# Render them first with render_jobs.sh. jobs_dir defaults to kube/jobs/<campaign>.
set -euo pipefail

KUBE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$#" -lt 4 ] || { [ "$1" != apply ] && [ "$1" != delete ]; }; then
    sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
ACTION="$1"; CAMPAIGN="$2"; START="$3"; STOP="$4"; JOBS_DIR="${5:-$KUBE/jobs/$CAMPAIGN}"

for i in $(seq "$START" "$STOP"); do
    [ "$ACTION" = apply ] && sleep 1   # spacing the submissions makes job init fail less often
    kubectl "$ACTION" -f "$JOBS_DIR/job-$i.yaml"
done
