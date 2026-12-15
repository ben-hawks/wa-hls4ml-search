# Altera FPGA flow (hls4ml oneAPI backend, ACES)

`iter_manager_altera.py` turns models into hls4ml projects for an Altera part,
builds them, and writes one report per design in the shape of
`wa_search/report.py`. Nothing here has been run against the real compiler or
Quartus yet; see "Not yet verified" at the end.

## Which hls4ml flow

| Flow | hls4ml backend | Compiler | In hls4ml |
|---|---|---|---|
| `oneapi` (used now) | `oneAPI` | `icpx` (Intel oneAPI with FPGA support) | 1.3.1, the latest release |
| `ipgen` (later) | `Altera` | `ahls` (Altera HLS IP Gen) | development branch only |

Data is generated with a released hls4ml, so the flow is `oneapi`. The two
flows share the work area, make targets and report files; the only differences
are the four names in `FLOWS` in `wa_search/backends/altera.py`. When a release
ships the `Altera` backend, install it and pass `--flow ipgen` (or set
`WA_ALTERA_FLOW=ipgen`). Each design's report records the flow and the hls4ml
version, so the two never mix unnoticed.

Only the `Resource` strategy exists in this flow; the reuse factor is the knob.

## Environments

| Models | Install | Python |
|---|---|---|
| QKeras (the existing dataset's generator, `gen_models.py`) | `pip install -r requirements.altera.txt` | 3.10 |
| HGQ2 (Keras 3) | `pip install -r requirements.altera-hgq2.txt` | 3.11 |

The two cannot share a venv (Keras 2 against Keras 3).

## Steps

```bash
export WA_SITE=aces          # slurm/sites/aces.json: account, paths, node and job limits

# 1. Write the hls4ml projects (login node or a small job; no tools needed).
python iter_manager_altera.py prepare BATCH.json --run-dir RUN --rf 4 --build-type report

# 2. Lay the designs out as SLURM jobs and look at the plan.
python iter_manager_altera.py jobs --run-dir RUN --cpus-per-design 4 --mem-per-design-gb 32

# 3. The same with --submit to send them.
```

`MODELS` is a `gen_models.py` batch JSON (QKeras) or a folder of `<stem>.keras`
files (HGQ2). Results land in `RUN/reports/<stem>.json` (common shape),
`RUN/reports/raw/<stem>.json` (hls4ml's own report) and
`RUN/tarballs/<stem>.tar.gz`. A design with a tarball is skipped, so `jobs` can
be rerun after a timeout and only plans what is left.

### Build types

| `--build-type` | Does | Quartus license | Numbers |
|---|---|---|---|
| `report` (default) | HLS only | none | estimated ALUTs, registers, DSPs, RAMs; latency and interval |
| `fpga` | full Quartus compile | one seat per design | the above plus ALMs, fitted resources, fmax |

### Using every license seat

`jobs` plans with `slurm/plan.py`: never more designs at once than seats, and
never more jobs than the site allows. On ACES (96 cores and 488 GB per node,
40 running jobs, 64 nodes per job) with 500 seats:

| Per design | Slots per node | Jobs | Nodes | At once |
|---|---|---|---|---|
| 4 cores, 32 GB | 15 | 34 | 34 | 500 |
| 8 cores, 64 GB | 7 | 39 | 72 | 500 |

When one-node jobs would exceed the job limit, jobs take several nodes and
`srun` places each design on a free slot. Seats come from
`license_servers_aces.json` (copy `license_servers_aces.example.json`) or
`--seats`. `--reserve-jobs N` keeps N of the job limit free for other work.

## HGQ2 models and precision

For an HGQ2 model hls4ml does not use the configured bit widths as they are. It
derives each type from the quantizers and the weight values, and in `io_stream`
this cannot be switched off (hls4ml 1.3.1 refuses `bit_exact=False` there). The
derived types are saved per design under `design.precisions` in the report, so
they can be used as features.

Measured with hls4ml 1.3.1 on a 16-32-8 dense model configured for 8-bit
weights (1 sign, 2 integer, 5 fractional bits), `io_stream`:

| Weights drawn from | Weight type built | First layer accumulator |
|---|---|---|
| Keras default (Glorot) | 6 bits | 15 bits |
| uniform in ±0.2 | 6 bits | 14 bits |
| uniform in ±0.9 | 6 bits | 17 bits |
| uniform in ±3.5 | 8 bits | 19 bits |

So the configured width is an upper bound, and what is built depends on the
weight values. Three different seeds of the default initializer gave the same
types.

## Setting up ACES

1. Set `WA_ONEAPI_SETVARS` and `QUARTUS_ROOTDIR` in `HPRC_scripts/modules_altera.sh` once the tools are installed.
2. Create the venv named in `slurm/sites/aces.json` (`/scratch/group/p.cis250242.000/wa-hls4ml/venv_altera`).
3. Copy `license_servers_aces.example.json` to `license_servers_aces.json` and fill in the server and seat count.
4. Confirm the limits in `slurm/sites/aces.json` on the cluster: `scontrol show partition cpu`, `sacctmgr show assoc user=$USER format=account,maxjobs,maxsubmit,grptres`.

## Not yet verified

- A real `icpx` or Quartus build. The build step was exercised with a stand-in
  compiler that writes report files in the layout hls4ml's parser reads.
- That `report` needs no Quartus license on the installed version.
- Cores and memory a design needs, and how reuse factor behaves; both wait for the tools.
- A per-user node or core cap on ACES (none was found in the public documentation).
- GNU parallel being available on ACES compute nodes.
