#!/bin/bash
# Render one Kubernetes job file per model batch of a campaign.
#
#   render_jobs.sh <campaign> [count] [out_dir]
#
# <campaign> names a file in kube/campaigns/ (3layer, 2layer, conv2d). Each
# job-<i>.yaml is kube/wa-hls4ml-search-job-template.yml with the campaign's
# values and $CONFIG = i, for i in 1..count (default: the campaign's COUNT).
# out_dir defaults to kube/jobs/<campaign>, which is not committed. Then:
#
#   jobs.sh apply  <campaign> START STOP
#   jobs.sh delete <campaign> START STOP
set -euo pipefail

KUBE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$#" -lt 1 ] || [ ! -f "$KUBE/campaigns/$1.env" ]; then
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    echo "campaigns: $(cd "$KUBE/campaigns" && ls *.env | sed 's/\.env$//' | tr '\n' ' ')"
    exit 2
fi
CAMPAIGN="$1"
# shellcheck disable=SC1090
source "$KUBE/campaigns/$CAMPAIGN.env"
COUNT="${2:-$COUNT}"
OUT_DIR="${3:-$KUBE/jobs/$CAMPAIGN}"

mkdir -p "$OUT_DIR"
for i in $(seq 1 "$COUNT"); do
    # MODELS holds a literal $CONFIG, so it goes in before $CONFIG is replaced.
    sed -e "s|\$NAME|$NAME|" -e "s|\$MODELS|$MODELS|" -e "s|\$OUTPUT|$OUTPUT|" \
        -e "s|\$REGION|$REGION|" -e "s|\$TOOLS_CLAIM|$TOOLS_CLAIM|" -e "s|\$CONFIG|$i|g" \
        "$KUBE/wa-hls4ml-search-job-template.yml" > "$OUT_DIR/job-$i.yaml"
done
echo "wrote $COUNT job files to $OUT_DIR"
