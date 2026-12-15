# `slurm/` — SLURM job-array submission for Catapult HLS

This directory contains the SLURM-specific code for running Catapult HLS synthesis at scale on Perlmutter (NERSC). The full SLURM surface lives here; the synthesis backend (model generation, `catapult_shell.sh`, report collection) lives in the parent module.

## What's in here

| Path | Purpose |
|---|---|
| `__init__.py` | Package marker + public API doc |
| `site.json`, `site_config.py` | Site facts (account, archive and tech folders, venv, Catapult tree, license file, node memory, express QOS names, scratch purge age) and their reader. `site_config.py get KEY` / `venv` / `licenses` / `seats` / `techs` / `archive-dir TECH` / `tech RUN_DIR` for shell and make. |
| `defaults.json`, `defaults_config.py` | Job defaults (QOS, time, memory, slots, retry rounds, Catapult version and product): starting points every run may override, and their reader. `defaults_config.py SECTION KEY` / `catapult-ver` / `catapult-product`. |
| `targets.json`, `targets.py` | Synthesis targets: what a design is built for (an ASIC library, an FPGA part) and which backend builds it. The catalog's `tech` column names one. `targets.py list` / `get NAME KEY`. |
| `plan.py` | Packs a sweep's concurrent designs into jobs: fills nodes by cores and memory per design, never asks for more slots than license seats, and stays inside the site's `limits` (jobs per user, nodes, nodes per job) by using multi-node jobs when jobs are the scarce thing. `python3 -m slurm.plan --designs N --seats N --cpus-per-design C --mem-per-design-gb G`. |
| `cli.py` | `add_slurm_args(parser)` — argparse group for `--slurm`, `--slurm-account`, `--slurm-time`, `--slurm-qos`, `--slurm-constraint`, `--collect-slurm` |
| `job_array.py` | `write_script(...)` and `submit(...)` — render `job_array.sh` SBATCH script, `sbatch` it, poll `squeue` until done, check `sacct` for failures |
| `tools/` | The tools behind the `make` targets (facts, gates, sweep helpers); a package, run as `python3 -m slurm.tools.<name>` from the repo root |
| `PROVENANCE.md` | Which run is which catalog group and RF, and how each was made. Tools take the group from it, else from the `catapult_<group>_rf<N>` folder a sweep writes (`site_config.py group`) |
| `repairs/` | One-off repairs (`reparse`, `rebuild-archived`), each with why it exists; a package like `tools/`; see its README |
| `legacy/run_single.sh` | 1-task smoke test (1 real model) |
| `legacy/run_pilot.sh` | 5-task pilot (toy models, ~5 min) |
| `legacy/run_scale.sh` | 100-task production run (real models, ~45 min wall-clock with the 32-node QoS cap) |
| `legacy/run_scale_toy.sh` | 100-task toy stress test (~12 min, 99/100 success rate) |

### A second site

`WA_SITE=<name>` makes every tool read `slurm/sites/<name>.json` instead of `slurm/site.json`.
A site file holds the same keys; `limits` is what `plan.py` packs within:

| Key | Meaning |
|---|---|
| `limits.max_jobs` | jobs one user may have queued or running at once (array tasks count one each) |
| `limits.max_nodes` | nodes in use at once |
| `limits.max_nodes_per_job` | largest job the scheduler accepts |
| `limits.node_cores`, `node_usable_gb` | what one node offers |

A limit a site does not list is not applied.

`sites/aces.json` is the Texas A&M ACES site used by the Altera flow ([ALTERA.md](../ALTERA.md)).

### Catapult ASIC sweeps

Catapult HLS synthesis is driven via **GNU parallel** (not SLURM job arrays). A sweep spawns
3 nodes × 100 parallel slots = 300 concurrent Catapult instances (one per license), submits
batches via `sbatch`, and auto-retries with `--resume-failed`.

There is one entry point. Everything that used to be a per-campaign script is now a row in
the catalog:

| File | Purpose |
|---|---|
| `sweep.sh` | The only thing you submit: `sbatch slurm/sweep.sh <group> [--rf ...] [--nodes N] [--qos ...]`. `--list` prints a group's parameters; `DRY_RUN=1` builds everything and submits nothing. |
| `sweeps.tsv` | The catalog: one row per campaign group (sizes, bitwidths, activations, reuse factors, sampling mode). Add rows, never edit them — see the header. |
| `sweeplib/sweep_spec.py` | Parses a row and renders it back to the model-generator config and the flow-config overrides. `python3 -m slurm.sweeplib.sweep_spec GROUP summary\|field NAME\|gen-config OUT\|flow-sets RF` is how `sweep.sh` reads a row. |
| `sweeplib/candidates.py` | Candidate list generators for the sampled modes (N-layer LHS, sz128). |
| `sweeplib/build_joblist.py` | Candidates → models → joblist, building networks from scratch or rebuilding them from an archived 45nm tarball. |
| `sweeplib/orchestrate.sh` | The submit / poll / retry / archive loop, in one copy. |
| `sweeplib/enumerate_space.py` | Enumerates a group's designs without building models; the oracle behind the design-space check. |
| `tests/check_design_space.py` | Asserts the catalog still describes exactly the archived design space. Run after touching `sweeps.tsv`. Away from the archive it regenerates the candidate lists a generator owns and holds them to the golden hashes, and skips the lists sampled from the archive. |

### Tools (`tools/`)

| Script | Purpose |
|---|---|
| `archive_sync.py` | Copy a run into the archive; dry run by default, `--apply` to copy. Replaces stale archive reports (backed up first), never deletes. Called by `orchestrate.sh`; `make archive-dry` / `make archive`. |
| `sample_lhs_from_archive.py` | KD-tree LHS sampling from the 45nm archive → candidates file for GF22 runs. |

## Index of files the SLURM workflow touches (across the whole repo)

The SLURM driver lives here, but it depends on a few sibling files. For a complete review:

| File | Role in SLURM flow |
|---|---|
| `iter_manager_catapult.py` | Orchestrator: prepare phase (model gen, joblist creation), dispatch to `slurm.job_array.submit(...)`, then collect reports. Each SLURM array task re-invokes this script with `--run-single-job <line>` to do one synthesis. |
| `slurm/job_array.py` (this dir) | Renders `job_array.sh` and submits it. Polls + reports failures. |
| `slurm/cli.py` (this dir) | argparse group consumed by `iter_manager_catapult.create_parser()` |
| `Perlmutter_scripts/catapult_shell.sh` | Apptainer wrapper. Each SLURM task runs this inside the container. Sources `~/bin/cad_env_perlmutter.sh` (or the older `~/bin/siemens.sh`), applies `LM_LICENSE_FILE` / `SALT_LICENSE_SERVER` / `CATAPULT_PATH` overrides (because the env script can hardcode broken defaults), invokes `catapult -product genesis -shell` |
| `Perlmutter_scripts/perlmutter_slurm/` (submodule) | Reference SLURM tutorials (08_array_parallel_catapult is the same-design-N-times pattern; 07_array_parallel shows outer-array + inner-GNU-parallel for true 100-concurrent on the 32-node QoS cap) |
| `~/bin/cad_env_perlmutter.sh` (per-user, NOT in repo; template `Perlmutter_scripts/cad_env_perlmutter.sh.example`) | Catapult environment setup (CATAPULT_VER, MGC_HOME, etc.) — sourced inside the container by catapult_shell.sh |
| `license_servers_perlmutter.json` (gitignored, copy from .example) | Per-user license server config: `{"servers": [{"host": "fasic-135413.fnal.gov", "port": 1717, "licenses": 100}]}`. Drives both `LM_LICENSE_FILE` env var and the SLURM array `%total_licenses` throttle. |
| `/global/common/software/amsc011/public/Siemens/Catapult/<version>/` (shared, amsc011; `catapult_root` in `site.json`) | The Catapult installs. `CATAPULT_VER` picks one (default: `catapult version` in `defaults.json`); `CATAPULT_PATH_OVERRIDE` points at another. See SETUP.md. |
| `/global/common/software/amsc011/public/venv_hls4ml/` (shared, `venv` in `site.json`, override with `WA_HLS4ML_VENV`) | DSE Python venv activated by each SLURM task before invoking iter_manager_catapult.py |

## How a single SLURM task flows

```
iter_manager_catapult.py --slurm  (on login node)
  ↓ generates models, builds joblist.txt, calls...
slurm.job_array.submit(...)
  ↓ writes job_array.sh, sbatch it
SLURM dispatches array task N to a compute node
  ↓ task reads JOB_LINE from joblist.txt (line N+1 via sed)
  ↓ exports LM_LICENSE_FILE=1717@fasic-135413.fnal.gov
  ↓ activates venv, runs:
    python iter_manager_catapult.py --run-single-job "${JOB_LINE}"
  ↓ iter_manager parses job line into kwargs, calls...
  run_flow(hls_dir, shell_script, flow_tcl, cfg_json)   (wa_search/backends/catapult.py)
  ↓ which runs catapult_shell.sh inside apptainer
  ↓ catapult_shell.sh sources ~/bin/cad_env_perlmutter.sh, overrides LM_LICENSE_FILE
    + SALT_LICENSE_SERVER + CATAPULT_PATH, invokes:
    catapult -product genesis -shell -eval '<TCL>'
  ↓ Catapult does HLS, writes outputs to $WORK_DIR/catapult_native/
SLURM task exits 0
  ↓ slurm.job_array.submit's polling loop sees task gone from squeue
  ↓ once all tasks done, control returns to iter_manager_catapult.py
iter_manager_catapult.py
  ↓ calls collect_reports(run_dir): parses each catapult_native/ →
    JSON report; bundles into tar.gz per task
DONE — outputs in $SCRATCH/catapult_*/run_<timestamp>/{data/reports/raw,tarballs}/
```

## Public API

```python
# In iter_manager_catapult.py:
from slurm import job_array, cli as slurm_cli

# In create_parser():
slurm_cli.add_slurm_args(parser)

# In main() synthesis branch:
job_array.submit(args, run_dir, joblist_path, job_lines, total_licenses,
                 lm_license_file)
```

## Quick start

See **`SETUP.md` at the repo root** for the one-time setup (shared installs, license
file, container) and **`SWEEP_GUIDE.md`** for running a sweep. The job-array smoke
tests are in `slurm/legacy/README.md`.

## Notes

- **Code surface**: ~135 lines (`job_array.py` + `cli.py`). `iter_manager_catapult.py`'s synthesis-phase branch (3-way: SLURM / GNU parallel / sequential) calls into here only for the SLURM path.
- **`express_amsc` QoS cap**: `GrpTRES=node=32` — caps concurrent array tasks at 32 nodes total across the AmSC group.
- **Each task uses 1 whole node** (`#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G`).
- **Recovery**: if the orchestrator's polling loop dies mid-run, the SLURM tasks keep going. Use `python iter_manager_catapult.py -o $SCRATCH/foo --collect-slurm <run_dir>` to re-collect reports after the array finishes.
