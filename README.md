# wa-hls4ml-search

Scripts to run large-scale hls4ml conversion and synthesis jobs to generate training data for the wa-hls4ml surrogate model.

Two backends are supported:
- **Catapult HLS (ASIC)** on Perlmutter (NERSC) — Nangate 45nm and GF22FDX targets. See [Catapult/Perlmutter flow](#catapultperlmutter-asic-flow) below.
- **Vivado HLS (FPGA)** on k8s or SLURM clusters — original flow, described in the [k8s/Vivado overview](#overview).

---

## Catapult/Perlmutter ASIC flow

Design-space sweeps synthesised with Catapult HLS on Perlmutter (Nangate 45nm, GF22FDX),
run through `make` targets and archived to
`/global/cfs/cdirs/amsc011/shared/wa-hls4ml-catapult/` (see `README.md` there).

| Read | For |
|---|---|
| [SETUP.md](SETUP.md) | one-time setup per person |
| [SWEEP_GUIDE.md](SWEEP_GUIDE.md) | adding, running, archiving and recording a sweep |
| [.claude/skills/cheatsheet.txt](.claude/skills/cheatsheet.txt) | every make target on one page (`make help` lists them too) |
| [.claude/skills/README.md](.claude/skills/README.md) | targets by task, what each changes, how agents use them |
| [slurm/README.md](slurm/README.md) | the code behind the targets |
| [slurm/PROVENANCE.md](slurm/PROVENANCE.md) | what each archived run is |

---

## Layout

| Path | What |
|---|---|
| `gen_models.py` | Generates the Keras/QKeras models to synthesise |
| `iter_manager_v2.py`, `run_search_iteration.py` | Vivado/Vitis flow: hls4ml conversion and synthesis of model batches |
| `iter_manager_catapult.py`, `catapult_report.py`, `util/catapult_*` | Catapult flow: the run manager (command line, dispatch), report parser and flow config; the per-design steps are in `wa_search/backends/catapult.py` |
| `gen_models_hgq2.py` | Generates the same designs as HGQ2 (Keras 3) models, for the Altera flow |
| `iter_manager_altera.py` | Altera FPGA flow through hls4ml's oneAPI backend, on ACES; see [ALTERA.md](ALTERA.md) |
| `wa_search/backends/` | One class per synthesis tool behind a common interface (`prepare`, `run`, `parse_report`, `is_good`, `normalize`); a new tool is a new class here plus an entry in `slurm/targets.json` |
| `wa_search/report.py` | The report shape every backend's results map to |
| `slurm/` | Sweep catalog, targets, site facts, job planner, status and archive tools |
| `HPRC_scripts/`, `kube/`, `docker/` | Running the Vivado flow on TAMU HPRC and on Kubernetes |
| `models/` | The Vivado campaigns' pre-generated model batches as compressed archives; `models/unpack.sh` unpacks them |
| `requirements/` | Pinned environments: `venv.txt` (Vivado and Catapult), `altera.txt`, `altera-hgq2.txt`, `test.txt` |
| `tests/`, `slurm/tests/` | Unit tests (`python -m pytest`) and the design-space checks; `ci/tests.yml` is a GitHub workflow that runs both, and the linter, once copied to `.github/workflows/` |

`pip install -e .` makes the packages importable from anywhere; `pip install -e .[qkeras]`
adds the pinned model and synthesis stack from `requirements/venv.txt`.

---

## Overview
The standard flow for running a large scale generation & synthesis job is as follows:

* Determine the parameter space that you would like to scan over for model architectures and quantization schemes
* Generate a configuration file specifying the models to be converted and synthesized
  * If running on k8s, you also must commit the model config files to a git repository that is accessible from the k8s cluster (for example, your fork of this github repository) and configure your job to clone the repo and use those config files. 
* Split that model config file into multiple smaller config files so that each job only processes a subset of the models
  * Use the provided [config splitting script](util/pregen_filelist_split.py) to do this
* Generate a k8s job yaml file OR a HPRC Script (for SLURM based clusters) for the configuration file with some conversion/search parameters set in this file
  * The recommended way to generate a k8s job yaml file is to create a "template" config file with the common parameters set, and then use a script to generate multiple job yaml files with different model subsets (see [the template](kube/wa-hls4ml-search-job-template.yml), the per-campaign values in [kube/campaigns/](kube/campaigns/) and [render_jobs.sh](kube/scripts/render_jobs.sh); the rendered job files are not committed)
* Submit the jobs to the cluster (adhering to any cluster specific submission requirements/policies)
  * If using k8s and following the recommended approach of generating multiple job yaml files, it's also reccomended to use a script to submit/kill all the generated job yaml files (`kube/scripts/jobs.sh apply|delete <campaign> START STOP`)
* Collect the results from the cluster and aggregate them into a single results file for training the surrogate model
  * Use the provided [results aggregation script](util/json_dataset_merge.py) to do this
* Collect the generated projects for further analysis or use
  * If you plan on uploading the models to a service such as HuggingFace, it's recommended to "batch" the project files before uploading, primarily due to file count limits on such services. Use the provided [project batching script](util/batch_compress_files.py) to do this.


## Model Config File Generation
The model config files used to specify the models to be converted and synthesized are in JSON format. To generate these files, you can use the [gen_models script](gen_models.py) in the directory. This script allows you to define the architecture parameters, quantization schemes, and other relevant settings for the models you wish to include in your experiments.

At the moment, the way to configure the generation parameters is to modify the default values in the script itself. Future versions may include a more user-friendly way to specify these parameters via command line arguments or configuration files.

Documentation for the gen_models script can be found in [docs/gen_models.md](docs/gen_models.md).

## Requirements

* Python 3.10 conda environment created using the `environment.yml` file in this repository
  * If using the provided docker container, this is already set up for you
* Access to a k8s cluster OR a SLURM based cluster with the ability to submit jobs 
* An installation of Vivado 2023.2 or 2024.2 available on the cluster. 
  * This can either be as a module on a SLURM cluster (installed by cluster admins typically)
  * Or as part of a docker image + volume mount with the tools installed on a k8s cluster, this repository includes a Dockerfile that can be used to build an image for use with Vivado 2023.2 (see [The docker readme](/docker/README.md) on how to build the image, or use the one built by the github action in this repository).
  * 2020.1 is also included for historical purposes, but not recommended for new experiments and considered deprecated.