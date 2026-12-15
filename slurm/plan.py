#!/usr/bin/env python3
"""Pack a sweep's concurrent designs into SLURM jobs.

A sweep wants as many designs running at once as it has license seats (or
designs, if fewer). A cluster limits how many jobs a user may have and how many
nodes they may hold. Job arrays do not help: every array task counts as a job.
So the planner fills whole nodes and, when the job limit is below the node
count, puts several nodes in one job.

    slots per node = min(node cores / cores per design,
                         usable node memory / memory per design)
    nodes          = ceil(concurrent designs / slots per node), up to max_nodes
    jobs           = nodes, or fewer multi-node jobs when max_jobs is lower

The result never asks for more slots than seats, so a backend that holds one
license per running design cannot be refused one.

Python:
    from slurm import plan
    p = plan.pack(designs=20000, seats=500, slots_per_node=16, max_jobs=10)
    p["jobs"]   [{"nodes": 4, "slots": 63}, ...]

Shell:
    plan.py --designs N --cpus-per-design C --mem-per-design-gb G [--seats N]
            [--slots-per-node N] [--reserve-jobs N] [--json]
Limits come from the site file (slurm/site.json, or slurm/sites/$WA_SITE.json):
limits.max_jobs, limits.max_nodes, limits.max_nodes_per_job, limits.node_cores
and node_usable_gb. --max-jobs, --max-nodes, --max-nodes-per-job, --node-cores
and --node-mem-gb override them.

Runs with the system python3 and the standard library only.
"""

import argparse
import json
import math
import os
import sys


def slots_per_node(node_cores, node_mem_gb, cpus_per_design, mem_per_design_gb):
    """Designs one node runs at once, by cores and by memory; and which binds."""
    by_cores = int(node_cores // cpus_per_design)
    by_mem = int(node_mem_gb // mem_per_design_gb)
    return min(by_cores, by_mem), ("cores" if by_cores <= by_mem else "memory")


def pack(designs, slots_per_node, seats=None, max_jobs=None, max_nodes=None,
         max_nodes_per_job=None, reserve_jobs=0):
    """Lay out the jobs of one sweep round.

    designs            designs still to run
    slots_per_node     designs one node runs at once
    seats              license seats (None: the backend needs none)
    max_jobs           jobs the user may have at once (None: no limit)
    max_nodes          nodes the user may hold at once (None: no limit)
    max_nodes_per_job  largest job the scheduler accepts (None: no limit)
    reserve_jobs       jobs kept free of the limit, e.g. 1 for a driver job

    Returns {"jobs": [{"nodes", "slots"}], "slots", "nodes", "wanted",
    "limited_by", "unused_seats"}. wanted is the concurrency asked for
    (min of designs and seats); slots is what the layout gives. limited_by
    names what holds slots below wanted: "max_nodes", "max_jobs" or None.
    """
    if designs < 1:
        return {"jobs": [], "slots": 0, "nodes": 0, "wanted": 0, "limited_by": None,
                "unused_seats": seats or 0}
    if slots_per_node < 1:
        raise ValueError("a node cannot hold one design: check cores and memory per design")

    wanted = designs if seats is None else min(designs, seats)
    if wanted < 1:
        raise ValueError("no license seats")
    nodes = int(math.ceil(wanted / float(slots_per_node)))
    limited_by = None

    if max_nodes is not None and nodes > max_nodes:
        nodes, limited_by = max_nodes, "max_nodes"

    n_jobs = nodes
    if max_jobs is not None:
        free_jobs = max_jobs - reserve_jobs
        if free_jobs < 1:
            raise ValueError("max_jobs=%d leaves no job after reserving %d" % (max_jobs, reserve_jobs))
        if n_jobs > free_jobs:
            n_jobs = free_jobs
            per_job = int(math.ceil(nodes / float(n_jobs)))
            if max_nodes_per_job is not None and per_job > max_nodes_per_job:
                nodes, limited_by = n_jobs * max_nodes_per_job, "max_jobs"

    slots = min(wanted, nodes * slots_per_node)

    # Spread nodes, then slots, as evenly as the jobs allow.
    jobs = []
    for i in range(n_jobs):
        job_nodes = nodes // n_jobs + (1 if i < nodes % n_jobs else 0)
        if job_nodes:
            jobs.append({"nodes": job_nodes, "slots": 0})
    left = slots
    for i, job in enumerate(jobs):
        share = int(math.ceil(left / float(len(jobs) - i)))
        job["slots"] = min(share, job["nodes"] * slots_per_node)
        left -= job["slots"]
    # A job that could not take its share (fewer nodes) leaves slots for the others.
    for job in jobs:
        if left <= 0:
            break
        extra = min(left, job["nodes"] * slots_per_node - job["slots"])
        job["slots"] += extra
        left -= extra
    slots -= left

    return {"jobs": jobs, "slots": slots, "nodes": sum(j["nodes"] for j in jobs),
            "wanted": wanted, "limited_by": limited_by,
            "unused_seats": 0 if seats is None else seats - slots}


def describe(p, seats=None):
    """The plan in words, one fact per line."""
    lines = ["%d job(s), %d node(s), %d designs at once (wanted %d)"
             % (len(p["jobs"]), p["nodes"], p["slots"], p["wanted"])]
    shapes = {}
    for j in p["jobs"]:
        shapes[(j["nodes"], j["slots"])] = shapes.get((j["nodes"], j["slots"]), 0) + 1
    for (n, s), count in sorted(shapes.items(), reverse=True):
        lines.append("  %d x job of %d node(s), %d slot(s)" % (count, n, s))
    if p["limited_by"]:
        lines.append("limited by %s: %d of %d wanted slots" % (p["limited_by"], p["slots"], p["wanted"]))
    if seats is not None:
        lines.append("license seats: %d used, %d idle" % (p["slots"], p["unused_seats"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", type=int, required=True)
    ap.add_argument("--seats", type=int, default=None, help="license seats (omit for a backend that needs none)")
    ap.add_argument("--cpus-per-design", type=float, default=None)
    ap.add_argument("--mem-per-design-gb", type=float, default=None)
    ap.add_argument("--slots-per-node", type=int, default=None, help="instead of the per-design needs")
    ap.add_argument("--reserve-jobs", type=int, default=0)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--max-nodes-per-job", type=int, default=None)
    ap.add_argument("--node-cores", type=int, default=None)
    ap.add_argument("--node-mem-gb", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from slurm import site_config as site
    lim = site.LIMITS

    def pick(flag, key):
        return flag if flag is not None else lim.get(key)

    per_node, binds = args.slots_per_node, "--slots-per-node"
    if per_node is None:
        cores = pick(args.node_cores, "node_cores")
        mem = args.node_mem_gb if args.node_mem_gb is not None else site.NODE_USABLE_GB
        if None in (cores, args.cpus_per_design, args.mem_per_design_gb):
            ap.error("give --slots-per-node, or --cpus-per-design and --mem-per-design-gb "
                     "with node cores (--node-cores or limits.node_cores in the site file)")
        per_node, binds = slots_per_node(cores, mem, args.cpus_per_design, args.mem_per_design_gb)
    try:
        p = pack(args.designs, per_node, seats=args.seats, max_jobs=pick(args.max_jobs, "max_jobs"),
                 max_nodes=pick(args.max_nodes, "max_nodes"),
                 max_nodes_per_job=pick(args.max_nodes_per_job, "max_nodes_per_job"),
                 reserve_jobs=args.reserve_jobs)
    except ValueError as e:
        sys.exit("plan: %s" % e)
    if args.json:
        print(json.dumps(dict(p, slots_per_node=per_node), indent=2))
    else:
        print("%d slot(s) per node (set by %s)" % (per_node, binds))
        print(describe(p, args.seats))


if __name__ == "__main__":
    if __package__ in (None, ""):  # run as a file: make the repo root importable
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
