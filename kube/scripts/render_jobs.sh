#!/bin/bash
# Render one Kubernetes job file per model-config batch from a template.
#
#   render_jobs.sh <template.yml> <count> <out_dir>
#
# Each job-<i>.yaml is the template with $CONFIG replaced by i (1..count). The
# rendered folders are not committed (see .gitignore): run this before the
# launch_/kill_ scripts. The folders the launch scripts expect:
#
#   render_jobs.sh ../wa-hls4ml-search-job-template-2layer-2023.yml  57 ../pregen_2layer_jobs_2023
#   render_jobs.sh ../wa-hls4ml-search-job-template-3layer.yml      132 ../pregen_3layer_jobs
#   render_jobs.sh ../wa-hls4ml-search-job-template-2layer.yml       57 ../pregen_2layer_jobs
#   render_jobs.sh ../wa-hls4ml-search-job-template-latency.yml      82 ../pregen_latency_jobs
#   render_jobs.sh ../wa-hls4ml-search-job-template.yml              23 ../pregen_jobs
set -euo pipefail

if [ "$#" -ne 3 ]; then
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
TEMPLATE="$1"; COUNT="$2"; OUT_DIR="$3"

mkdir -p "$OUT_DIR"
for i in $(seq 1 "$COUNT"); do
    sed "s/\$CONFIG/$i/" "$TEMPLATE" > "$OUT_DIR/job-$i.yaml"
done
echo "wrote $COUNT job files to $OUT_DIR"
