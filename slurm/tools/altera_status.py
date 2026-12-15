#!/usr/bin/env python3
"""How an Altera run is doing: read-only.

    python3 -m slurm.tools.altera_status RUN_DIR [--details] [--stem STEM]

Counts the designs of RUN_DIR/joblist.txt as good (report with QoR), no QoR
(built, but the report lacks the numbers), running or failed (a work area but
no report yet) and waiting, and the designs hls4ml could not convert
(prepare_failed.tsv). --details lists the stems behind each count. --stem
prints one design: what it was asked to be, the bit widths hls4ml built, and
its results. Reports have the shape of wa_search/report.py.
"""

import argparse
import json
import os
import sys


def classify(run_dir):
    """{state: [stems]} for the designs of a run, and its run.json."""
    with open(os.path.join(run_dir, "joblist.txt")) as f:
        builds = [line.strip() for line in f if line.strip()]
    states = {"good": [], "no QoR": [], "started": [], "waiting": []}
    for build in builds:
        stem = os.path.basename(build)
        rep = os.path.join(run_dir, "reports", stem + ".json")
        if os.path.exists(rep):
            try:
                with open(rep) as f:
                    good = bool(json.load(f).get("good"))
            except (OSError, ValueError):
                good = False
            states["good" if good else "no QoR"].append(stem)
        elif os.path.isdir(os.path.join(run_dir, "build", stem, "build")):
            states["started"].append(stem)
        else:
            states["waiting"].append(stem)
    run = {}
    if os.path.exists(os.path.join(run_dir, "run.json")):
        with open(os.path.join(run_dir, "run.json")) as f:
            run = json.load(f)
    return states, run


def prepare_failures(run_dir):
    path = os.path.join(run_dir, "prepare_failed.tsv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [line.rstrip("\n").split("\t", 1) for line in f if line.strip()]


def show_design(run_dir, stem):
    rep = os.path.join(run_dir, "reports", stem + ".json")
    job = os.path.join(run_dir, "build", stem, "wa_job.json")
    if os.path.exists(rep):
        with open(rep) as f:
            data = json.load(f)
        design = data.get("design", {})
    elif os.path.exists(job):
        with open(job) as f:
            design = json.load(f)
        data = None
    else:
        print("%s: no work area and no report in %s" % (stem, run_dir))
        return 1
    spec = design.get("spec") or {}
    print("%s  rf %s, %s, %s, flow %s, hls4ml %s" % (stem, design.get("reuse_factor"), design.get("build_type"),
                                                 design.get("io_type"), design.get("flow"), design.get("hls4ml_version")))
    if spec:
        print("asked for   input %s, layers %s, activations %s, bitwidth %s, weights %s"
              % (spec.get("input_size"), spec.get("layer_sizes"), ",".join(spec.get("activations", [])),
                 spec.get("bitwidth"), spec.get("weight_init")))
    for row in (design.get("bitwidth") or {}).get("layers", []):
        cells = []
        for key in ("weight", "bias", "input", "output", "accum"):
            pair = row.get(key)
            if pair:
                cells.append("%s %s/%s" % (key, (pair.get("target") or {}).get("bits", "-"),
                                           (pair.get("built") or {}).get("bits", "-")))
        print("  %-12s %-8s %s" % (row["name"], row.get("activation") or row.get("class", ""), "  ".join(cells)))
    if (design.get("bitwidth") or {}).get("layers"):
        print("  (bits: target/built)")
    if data is None:
        print("result      none yet (prepared, not built)")
        return 0
    print("result      %s" % ("good" if data.get("good") else "NO QoR"))
    lat = data.get("latency", {})
    print("latency     %s cycle(s), interval %s, clock target %s ns, estimated %s ns"
          % (lat.get("cycles_max"), lat.get("interval_max"), lat.get("clock_target_ns"), lat.get("clock_estimated_ns")))
    for stage in ("hls", "rtl"):
        res = data.get("resources", {}).get(stage)
        if res:
            print("%-11s %s" % (stage, "  ".join("%s %s" % (k, v) for k, v in res.items())))
    print("files       %s" % rep)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--details", action="store_true", help="list the stems behind each count")
    ap.add_argument("--stem", help="show one design instead")
    args = ap.parse_args(argv)
    if not os.path.exists(os.path.join(args.run_dir, "joblist.txt")):
        sys.exit("altera_status: %s has no joblist.txt (not a prepared Altera run)" % args.run_dir)
    if args.stem:
        return show_design(args.run_dir, args.stem)

    states, run = classify(args.run_dir)
    failures = prepare_failures(args.run_dir)
    total = sum(len(v) for v in states.values())
    print("%s: target %s, rf %s, build type %s, %s" % (os.path.basename(os.path.abspath(args.run_dir)), run.get("target"),
                                                    run.get("reuse_factor"), run.get("build_type"), run.get("io_type")))
    print("%6d  prepared" % total)
    for state, note in (("good", "report with QoR"), ("no QoR", "built, report lacks the numbers"),
                        ("started", "work area has a build folder but no report: running, or failed"),
                        ("waiting", "not started")):
        print("%6d  %-8s %s" % (len(states[state]), state, note))
        if args.details and state != "good" and states[state]:
            print("          " + " ".join(states[state]))
    print("%6d  not convertible by hls4ml (prepare_failed.tsv)" % len(failures))
    if args.details:
        for stem, why in failures:
            print("          %s: %s" % (stem, why[:110]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
