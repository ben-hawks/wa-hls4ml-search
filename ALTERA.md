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

## Environment

Altera data is generated from HGQ2 models: `pip install -r requirements/altera-hgq2.txt` (Python 3.11, Keras 3).
`requirements/altera.txt` is the QKeras alternative (Python 3.10); the two cannot share a venv.

## Steps

The flow runs through `make` targets with the same gates as the Catapult ones:
a target prints a plan, and writes or submits only with `APPLY=1` or
`SUBMIT=1`. The `run-altera` skill (`.claude/skills/run-altera/SKILL.md`) gives
an agent the same steps and gates.

```bash
export WA_SITE=aces          # slurm/sites/aces.json: account, paths, node and job limits

make altera-env-check                                  # site, venv, compiler, GNU parallel
make altera-prepare GROUP=demo_1l_20 RUN=$SCRATCH/altera_demo RF=4            # the plan
make altera-prepare GROUP=demo_1l_20 RUN=$SCRATCH/altera_demo RF=4 APPLY=1    # writes models and projects
make altera-jobs    RUN=$SCRATCH/altera_demo CPUS=4 MEM=32                    # the job plan
make altera-jobs    RUN=$SCRATCH/altera_demo CPUS=4 MEM=32 SUBMIT=1           # submits
make altera-status  RUN=$SCRATCH/altera_demo
make altera-status  RUN=$SCRATCH/altera_demo STEM=dense_1l_7                  # one design
```

Unset settings start from `slurm/defaults.json` (section `altera`). Behind the
targets are `gen_models_hgq2.py` (models), `iter_manager_altera.py`
(`prepare`, `run-one`, `jobs`) and `slurm/tools/altera_env.py`, `altera_status.py`.

`gen_models_hgq2.py` writes `<stem>.keras` per design and a `designs.json`
manifest. Stems and designs are those of `gen_models.py --cartesian` for the
same catalog row, or of the candidates file given with `--candidates`.
`prepare` also takes a `gen_models.py` batch JSON (QKeras).

Results land in `RUN/reports/<stem>.json` (common shape),
`RUN/reports/raw/<stem>.json` (hls4ml's own report) and
`RUN/tarballs/<stem>.tar.gz`. A design with a tarball is skipped, so `jobs` can
be rerun after a timeout and only plans what is left. A design hls4ml cannot
convert is listed with the error in `RUN/prepare_failed.tsv` and left out.

### Build types

| `--build-type` | Does | Quartus license | Numbers |
|---|---|---|---|
| `report` (default) | HLS only | none | estimated ALUTs, registers, DSPs, RAMs; latency and interval |
| `fpga` | full Quartus compile | one seat per design | the above plus ALMs, fitted resources, fmax |

### IO type

`--io-type io_parallel` is the default, as in the Vivado dense datasets. In
`io_stream`, hls4ml 1.3.1 refuses an HGQ2 design when the elements of a layer's
output need different widths, which depends on the weight values: 2 of 6
four-layer test designs were refused.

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

## Target and built bit widths

For an HGQ2 model hls4ml does not build the configured widths as they are: it
derives each type from the quantizers and the weight values. Every report
therefore carries three views of the bit width under `design`, so a surrogate
model can be trained on any of them:

| Field | What | Known before synthesis |
|---|---|---|
| `spec.bitwidth` | the catalog's bitwidth: what the design was asked to be | yes |
| `bitwidth.layers[].<x>.target` | what the layer's quantizer allows | yes |
| `bitwidth.layers[].<x>.built` | the type hls4ml put in the hardware | after `prepare` (seconds, no tools) |

`<x>` is `weight`, `bias`, `input` (first layer), `output`, and `accum` (built
only). A width is `{"bits", "integer", "signed"}`, `integer` without the sign
bit. `bitwidth.summary` holds design-level numbers for both views:
`weight_{target,built}_{max,min,mean}`, `output_{target,built}_{max,min}` and
`parameter_bits_{target,built}` (bits times the number of weights and biases).
`spec` also records sizes, activations, the weight initialization and the seed;
`precisions` keeps hls4ml's full type strings (rounding and overflow modes).

Example, an 8-bit one-layer design with default (Glorot) weights:

```json
"weight": {"target": {"bits": 8, "integer": 2, "signed": true},
           "built":  {"bits": 6, "integer": 0, "signed": true}},
"output": {"target": {"bits": 8, "integer": 2, "signed": false},
           "built":  {"bits": 8, "integer": 2, "signed": false}}
```

Notes:

- `gen_models_hgq2.py --weight-init` sets how far the two views differ.
  `glorot` (default) gives small weights, so built weights are narrower than
  the target (2 bits narrower in the demo group). `full_range` draws weights
  over the whole quantizer range, so built equals target.
- An all-zero bias (the default) is built as hls4ml's placeholder type, 2 bits
  with a meaningless integer field.
- The built widths come from `prepare`, so they exist for every design before
  any synthesis and can be used to choose what to synthesize.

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
