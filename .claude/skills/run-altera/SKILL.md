---
name: run-altera
description: >-
  Facts and gates for the wa-hls4ml Altera FPGA flow on Texas A&M ACES (hls4ml
  oneAPI backend, HGQ2 models): checking the site and tool chain (make
  altera-env-check), writing a run's models and hls4ml projects (make
  altera-prepare), planning and submitting its SLURM jobs within the cluster's
  job limit and the Quartus license seats (make altera-jobs), and reading
  progress and one design's target and built bit widths (make altera-status).
  Use when asked to run or plan Altera or Quartus synthesis, generate HGQ2
  models, choose designs for an Altera sweep, or check an Altera run.
---

# Running the Altera flow

Every target reads the site from `WA_SITE` (`export WA_SITE=aces`; the file is
`slurm/sites/aces.json`). Without it the Perlmutter site is used and the plans
are wrong. `ALTERA.md` in the repo root describes the flow and the result files.

Synthesis spends node hours and, for full compiles, shared Quartus seats, so it
has gates. Free checks first, then a plan the user approves, then the action.

Settings start from `slurm/defaults.json` (section `altera`); they are starting
points, not answers. When you show a plan, say for each one whether you kept it
or changed it, and the fact that decided it.

## Before anything runs

`make altera-env-check [BUILD=fpga]`: site file and limits, the venv and its
hls4ml (which Altera flow it offers), HGQ2, the tool setup script, the HLS
compiler, cmake, GNU parallel; with `BUILD=fpga` also Quartus and the license
seats. Read-only, seconds. Every line must be OK before `altera-jobs SUBMIT=1`.
`altera-prepare` needs only the venv lines.

## Choosing designs

The design space is the sweep catalog, `slurm/sweeps.tsv`: one row per group
(input and layer sizes, bit widths, activations). Do not edit or merge rows, since
a design's name is its position in the row; add a row for a new space.

- A whole row: `GROUP=<row>`.
- Part of a row, or your own selection: a candidates file, `CANDIDATES=<file>`,
  one design per line (`stem  input  size...  bitwidth  activation...`,
  whitespace-separated). Write the file, name the stems yourself, and keep it
  with the run. `GROUP` still supplies the integer bit widths.
- The designs of the 45 nm Catapult dataset: its rows (`45nm_*`) and their
  candidates files regenerate off Perlmutter with
  `python3 -m slurm.sweeplib.candidates --group <row> --out <file>`. The
  architectures match; the weights do not (they were never stored as HGQ2).

The cheap signal for choosing: `altera-prepare APPLY=1` needs no tool and no
license, takes seconds per design, and records for every design the bit widths
hls4ml will build. Prepare broadly, read the widths, synthesize selectively.

## A run

A run is one folder: one set of designs at one reuse factor and build type.

1. `make altera-prepare GROUP= RUN=<new folder> [RF=] [BUILD=report|fpga]
   [CANDIDATES=] [INIT=glorot|full_range] [IO=]`: prints the design count and
   what would be written. Show it. With `APPLY=1` it writes the HGQ2 models to
   `RUN/models` and one hls4ml project per design to `RUN/build`; it submits
   nothing. Designs hls4ml cannot convert are listed in `RUN/prepare_failed.tsv`
   and left out. Rerunning it adds only what is missing.
2. `make altera-jobs RUN= [CPUS=] [MEM=<GB per design>] [SEATS=] [RESERVE=]
   [TIME=]`: prints the plan: designs left, slots per node and what bounds them
   (cores or memory), jobs and nodes, and for `fpga` the seats used and idle. It
   never plans more designs at once than seats, nor more jobs than the site's
   limit; when one-node jobs would exceed the limit it uses multi-node jobs.
   `RESERVE=N` leaves N of the job limit for other work. Ask before `SUBMIT=1`,
   which writes the job scripts to `RUN/jobs` and submits them.
3. `make altera-status RUN= [DETAILS=1]`: good, no QoR, started (running or
   failed) and waiting designs. A finished design is one with a tarball; rerun
   `altera-jobs` after a timeout and it plans only what is left.

## Build types and what they cost

| `BUILD` | Does | Quartus seat | Use for |
|---|---|---|---|
| `report` | HLS only | none | estimates for many designs |
| `fpga` | full Quartus compile | one per design | fitted resources and fmax |

`CPUS` and `MEM` per design are placeholders until a compile has been measured
on ACES. For a first run of a new kind, submit a few designs, read their
runtime and peak memory with `sacct -j <job> --format=JobID,Elapsed,MaxRSS,NCPUS`,
then choose.

## Reading results

`make altera-status RUN= STEM=<stem>`: what the design was asked to be, each
layer's bit widths as `target/built`, latency and resources. Target is what the
quantizer allows; built is what hls4ml put in the hardware, which for HGQ2 models
depends on the weight values (`INIT=full_range` makes them equal). Both, and the
catalog bitwidth, are in every `RUN/reports/<stem>.json` under `design`.

## Not yet verified

No target here has run against the real compiler, Quartus or SLURM: the build
step was exercised with a stand-in compiler. The ACES limits in the site file
come from public documentation; confirm them with
`scontrol show partition cpu` before a large submission. Say so when you
report a plan.
