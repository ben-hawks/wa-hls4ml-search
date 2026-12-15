#!/usr/bin/env python3
"""Altera sweeps through hls4ml: prepare work areas, build one, lay out the jobs.

    prepare   models -> one HLS work area per design, and a joblist
    run-one   build one work area, write its report and tarball (a job slot runs this)
    jobs      split the unfinished designs into SLURM job scripts within the site's limits

A run folder holds one reuse factor, like a Catapult run:

    RUN/build/<stem>/            hls4ml work area + wa_job.json
    RUN/joblist.txt              one build folder per line
    RUN/reports/raw/<stem>.json  hls4ml's report
    RUN/reports/<stem>.json      the common report shape (wa_search/report.py)
    RUN/tarballs/<stem>.tar.gz   the work area, without the compiler's scratch files
    RUN/jobs/                    job scripts, their design lists and logs

A design is done when its tarball exists, so run-one and jobs can be repeated:
they skip finished designs and pick up the rest.

Models are a gen_models.py batch JSON ({stem: Keras model JSON}), or a folder
of <stem>.keras files (Keras 3 / HGQ2).
"""

import argparse
import glob
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile

REPO = os.path.dirname(os.path.abspath(__file__))

from slurm import defaults_config as defaults, plan, site_config as site, targets  # noqa: E402
from wa_search.backends import get_backend  # noqa: E402

# The compiler's intermediate files: large, and not needed to read or rebuild a design.
TAR_EXCLUDE = ("CMakeFiles", "qdb", "tmp-clearbox", "db", "incremental_db")


def load_models(path):
    """Yield (stem, model, spec) from a batch JSON or a folder of .keras files.

    spec is what the design was asked to be, from the designs.json that
    gen_models_hgq2.py writes next to the models ({} without one)."""
    if os.path.isdir(path):
        import keras
        try:
            importlib.import_module("hgq")      # registers the HGQ2 layers so saved models load
        except ImportError:
            pass
        specs = {}
        if os.path.exists(os.path.join(path, "designs.json")):
            with open(os.path.join(path, "designs.json")) as f:
                manifest = json.load(f)
            common = {k: manifest.get(k) for k in ("generator", "framework", "group", "candidates")}
            specs = {stem: dict(common, **d) for stem, d in manifest.get("designs", {}).items()}
        for f in sorted(glob.glob(os.path.join(path, "*.keras"))):
            stem = os.path.basename(f)[:-len(".keras")]
            yield stem, keras.saving.load_model(f), specs.get(stem, {})
        return
    from tensorflow.keras.models import model_from_json
    from qkeras.utils import _add_supported_quantized_objects
    custom_objects = {}
    _add_supported_quantized_objects(custom_objects)
    with open(path) as f:
        for stem, desc in json.load(f).items():
            yield stem, model_from_json(desc, custom_objects=custom_objects), {}


def cmd_prepare(args):
    backend = get_backend("altera")
    target = targets.get(args.target)
    if target["backend"] != "altera":
        sys.exit("prepare: target %s is built by %s, not altera" % (args.target, target["backend"]))
    build_root = os.path.join(args.run_dir, "build")
    os.makedirs(build_root, exist_ok=True)
    lines, failed, n_skipped = [], [], 0
    for source in args.models:
        for stem, model, spec in load_models(source):
            build_dir = os.path.abspath(os.path.join(build_root, stem))
            if os.path.exists(os.path.join(build_dir, "wa_job.json")):
                n_skipped += 1
            else:
                try:
                    backend.prepare(model, build_dir, target, {
                        "project_name": stem, "reuse_factor": args.rf, "io_type": args.io_type,
                        "clock_period": args.clock_period, "build_type": args.build_type,
                        "flow": args.flow, "spec": spec})
                except Exception as e:      # one design hls4ml cannot convert must not stop the rest
                    shutil.rmtree(build_dir, ignore_errors=True)
                    failed.append((stem, "%s: %s" % (type(e).__name__, " ".join(str(e).split())[:300])))
                    continue
            lines.append(build_dir)
    # Designs hls4ml could not convert are listed, not built: a design missing
    # from the results is then explained rather than silently absent.
    with open(os.path.join(args.run_dir, "prepare_failed.tsv"), "w") as f:
        f.write("".join("%s\t%s\n" % row for row in failed))
    joblist = os.path.join(args.run_dir, "joblist.txt")
    with open(joblist, "w") as f:
        f.write("".join(line + "\n" for line in lines))
    with open(os.path.join(args.run_dir, "run.json"), "w") as f:
        json.dump({"target": args.target, "reuse_factor": args.rf, "io_type": args.io_type,
                   "clock_period": args.clock_period, "build_type": args.build_type,
                   "models": [os.path.abspath(m) for m in args.models]}, f, indent=2)
    print("prepared %d design(s) (%d already there) -> %s" % (len(lines) - n_skipped, n_skipped, joblist))
    if failed:
        print("%d design(s) could not be converted; see %s (first: %s: %s)"
              % (len(failed), os.path.join(args.run_dir, "prepare_failed.tsv"), failed[0][0], failed[0][1][:120]))


def _paths(build_dir):
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(build_dir)))
    stem = os.path.basename(os.path.abspath(build_dir))
    return {"raw": os.path.join(run_dir, "reports", "raw", stem + ".json"),
            "report": os.path.join(run_dir, "reports", stem + ".json"),
            "tarball": os.path.join(run_dir, "tarballs", stem + ".tar.gz")}


def _tar(build_dir, tar_path, extra):
    def keep(info):
        return None if any(part in TAR_EXCLUDE for part in info.name.split("/")) else info
    tmp = tar_path + ".part"
    with tarfile.open(tmp, "w:gz") as tar:
        tar.add(build_dir, arcname=os.path.basename(build_dir), filter=keep)
        for path, arcname in extra:
            if os.path.isfile(path):
                tar.add(path, arcname=arcname)
    os.replace(tmp, tar_path)       # a killed job leaves no half tarball that looks done


def cmd_run_one(args):
    backend = get_backend("altera")
    build_dir = os.path.abspath(args.build_dir)
    paths = _paths(build_dir)
    if os.path.exists(paths["tarball"]):
        print("already done: %s" % paths["tarball"])
        return
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    job = backend.load_job(build_dir)
    backend.run(job)
    raw = backend.parse_report(build_dir)
    if raw is None:
        sys.exit("run-one: the build finished but left no report in %s" % build_dir)
    normalized = backend.normalize(raw, job.get("target"))
    normalized["latency"]["clock_target_ns"] = job.get("clock_period")
    normalized["design"] = {k: job[k] for k in ("project_name", "reuse_factor", "io_type", "clock_period",
                                                "build_type", "flow", "part", "hls4ml_version")}
    for key in ("spec", "bitwidth", "precisions"):
        normalized["design"][key] = job.get(key)
    with open(paths["raw"], "w") as f:
        json.dump(raw, f, indent=2)
    with open(paths["report"], "w") as f:
        json.dump(normalized, f, indent=2)
    _tar(build_dir, paths["tarball"], [(paths["raw"], "report_raw.json"), (paths["report"], "report.json")])
    print("%s: %s -> %s" % (job["project_name"], "good" if normalized["good"] else "NO QoR", paths["tarball"]))


JOB_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --nodes={nodes}
#SBATCH --ntasks={slots}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu={mem_per_cpu_mb}M
#SBATCH --time={time}
#SBATCH --output={jobs_dir}/{name}_%j.out
#
# {slots} designs at once on {nodes} node(s): GNU parallel keeps {slots} srun steps
# running, and SLURM places each step on a free task slot of the allocation.
set -uo pipefail
cd {repo}
{setup}
parallel -j {slots} --joblog {jobs_dir}/{name}_$SLURM_JOB_ID.joblog \\
    srun --exclusive -N1 -n1 -c {cpus} python {repo}/iter_manager_altera.py run-one {{}} \\
    :::: {designs}
"""


def cmd_jobs(args):
    with open(os.path.join(args.run_dir, "joblist.txt")) as f:
        builds = [line.strip() for line in f if line.strip()]
    with open(os.path.join(args.run_dir, "run.json")) as f:
        run = json.load(f)
    todo = [b for b in builds if not os.path.exists(_paths(b)["tarball"])]
    print("%d design(s), %d done, %d to run (build type %s)"
          % (len(builds), len(builds) - len(todo), len(todo), run["build_type"]))
    if not todo:
        return

    backend = get_backend("altera")
    seats = None
    if backend.needs_license(run["build_type"]):
        seats = args.seats if args.seats is not None else site.seats()
        if seats < 1:
            sys.exit("jobs: build type %s holds one Quartus license per design, but %s lists no seats "
                     "(or pass --seats)" % (run["build_type"], site.LICENSE_FILE))
    lim = site.LIMITS
    cores = lim.get("node_cores")
    if not cores:
        sys.exit("jobs: the site file has no limits.node_cores")
    per_node, binds = plan.slots_per_node(cores, site.NODE_USABLE_GB, args.cpus_per_design, args.mem_per_design_gb)
    try:
        layout = plan.pack(len(todo), per_node, seats=seats, max_jobs=lim.get("max_jobs"),
                           max_nodes=lim.get("max_nodes"), max_nodes_per_job=lim.get("max_nodes_per_job"),
                           reserve_jobs=args.reserve_jobs)
    except ValueError as e:
        sys.exit("jobs: %s" % e)
    print("%d slot(s) per node (set by %s)" % (per_node, binds))
    print(plan.describe(layout, seats))

    if not (args.write or args.submit):
        print("plan only: nothing written or submitted (--write writes the job scripts, --submit also submits them)")
        return

    jobs_dir = os.path.abspath(os.path.join(args.run_dir, "jobs"))
    os.makedirs(jobs_dir, exist_ok=True)
    setup = []
    if site.SITE.get("modules"):
        setup.append("source %s" % shlex.quote(os.path.join(REPO, site.SITE["modules"])))
    setup.append("source %s" % shlex.quote(site.venv()))
    if seats is not None and site.licenses():
        setup.append("export LM_LICENSE_FILE=%s" % shlex.quote(site.licenses()))

    # Deal the designs out in proportion to each job's slots, so the jobs end together.
    shares, start, scripts = [], 0, []
    for i, job in enumerate(layout["jobs"]):
        left_slots = sum(j["slots"] for j in layout["jobs"][i:])
        n = int(round((len(todo) - start) * job["slots"] / float(left_slots)))
        shares.append(todo[start:start + n])
        start += n
    for i, (job, designs) in enumerate(zip(layout["jobs"], shares)):
        if not designs:
            continue
        name = "altera_%s_%02d" % (os.path.basename(os.path.abspath(args.run_dir))[-8:], i)
        designs_file = os.path.join(jobs_dir, name + ".designs")
        with open(designs_file, "w") as f:
            f.write("".join(d + "\n" for d in designs))
        script = os.path.join(jobs_dir, name + ".sh")
        with open(script, "w") as f:
            f.write(JOB_TEMPLATE.format(
                name=name, account=site.ACCOUNT, partition=site.SITE.get("partition", "cpu"),
                nodes=job["nodes"], slots=job["slots"], cpus=int(args.cpus_per_design),
                mem_per_cpu_mb=int(args.mem_per_design_gb * 1024 / args.cpus_per_design),
                time=args.time or lim.get("max_time", "1-00:00:00"), jobs_dir=jobs_dir,
                repo=REPO, setup="\n".join(setup), designs=designs_file))
        scripts.append(script)
    print("wrote %d job script(s) to %s" % (len(scripts), jobs_dir))
    if not args.submit:
        print("not submitted; --submit runs sbatch on each")
        return
    for script in scripts:
        out = subprocess.run(["sbatch", "--parsable", script], check=True, stdout=subprocess.PIPE,
                             universal_newlines=True).stdout.strip()
        print("submitted %s as job %s" % (os.path.basename(script), out))


def create_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="models -> work areas and a joblist")
    p.add_argument("models", nargs="+", help="batch JSON file(s), or folder(s) of .keras files")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--target", default="agilex7", help="a target of slurm/targets.json built by altera")
    p.add_argument("--rf", type=int, default=defaults.get("altera", "reuse_factor"), help="reuse factor of this run")
    p.add_argument("--io-type", choices=["io_parallel", "io_stream"], default=defaults.get("altera", "io_type"),
                   help="io_parallel (default) converts every dense design; in io_stream hls4ml 1.3.1 "
                        "refuses HGQ2 designs whose outputs need different widths per element")
    p.add_argument("--clock-period", type=float, default=5)
    p.add_argument("--build-type", choices=["report", "fpga"], default=defaults.get("altera", "build_type"),
                   help="report: HLS estimates only; fpga: full Quartus compile (one license each)")
    p.add_argument("--flow", choices=["oneapi", "ipgen"], default=None,
                   help="toolchain (default: WA_ALTERA_FLOW, else what the installed hls4ml offers)")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run-one", help="build one work area")
    p.add_argument("build_dir")
    p.set_defaults(func=cmd_run_one)

    p = sub.add_parser("jobs", help="write (and with --submit, submit) the SLURM jobs of a run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cpus-per-design", type=float, default=defaults.get("altera", "cpus_per_design"),
                   help="cores one design's build gets (starting point: slurm/defaults.json)")
    p.add_argument("--mem-per-design-gb", type=float, default=defaults.get("altera", "mem_per_design_gb"),
                   help="memory one design's build gets, in GB (starting point: slurm/defaults.json)")
    p.add_argument("--seats", type=int, default=None, help="Quartus seats to use (default: the license file's)")
    p.add_argument("--reserve-jobs", type=int, default=0, help="jobs to leave free under the site's job limit")
    p.add_argument("--time", default=defaults.get("altera", "time"),
                   help="wall time per job (starting point: slurm/defaults.json; the site's limits.max_time is the most)")
    p.add_argument("--write", action="store_true", help="write the job scripts; without it only the plan is printed")
    p.add_argument("--submit", action="store_true", help="write the job scripts and submit them")
    p.set_defaults(func=cmd_jobs)
    return ap


if __name__ == "__main__":
    _args = create_parser().parse_args()
    _args.func(_args)
