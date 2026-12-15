# Installing on HPRC
```
# $SCRATCH is assumed to be your scratch directory (or wherever you have large amounts of storage) on HPRC
cd $SCRATCH
git clone git@github.com:ben-hawks/wa-hls4ml-search.git
cd wa-hls4ml-search.git
mkdir hlsproj
mkdir hlsproj/output
cd HPRC_scripts
source modules.sh
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

# runner.sh usage
`runner.sh` submits one SLURM batch job that runs a campaign's model batches in parallel.
```
bash runner.sh <campaign> <start_config_num> <end_config_num>
```
This submits a job for all batches in [start_config_num, end_config_num), one task per batch.
`bash runner.sh` with no arguments lists the campaigns.

## Example
```
bash runner.sh dense_latency 1 49
```
This runs dense-latency batches 1 - 48 (inclusive) in parallel, 48 tasks in total.

## Campaigns
Each file in `campaigns/` holds what one campaign's old `<name>_slurm.sh` script had
hardcoded: the model batches, output folder, hls4ml strategy, reuse-factor range, job
resources and Python environment (the `wa-hls4ml` conda env or `HPRC_scripts/venv`).
`hls4ml_slurm.sh` is the one job script they all use. To add a campaign, copy a file in
`campaigns/` and edit it.

`VIVADO_SETUP_PATH=/path/to/settings64.sh` in the environment picks another Vivado install
(default: `/sw/hprc/sw/amd/Vivado/2024.2/settings64.sh`).
