#!/usr/bin/env python3
"""Synthesis targets: the reader of slurm/targets.json.

A target says what a design is synthesised for (an ASIC library, an FPGA part)
and which backend does it (wa_search/backends). The `tech` column of
slurm/sweeps.tsv names a target, so adding a tool or device is a new entry in
targets.json plus new catalog rows, never an edit of existing rows.

Runs with the system python3 and the standard library only.

Python:
    from slurm import targets
    targets.get("gf22")              the entry, with its name under "name"
    targets.flow_overrides("gf22")   flow-config keys the target fixes

Shell and make:
    targets.py list                  every target: name, backend, kind
    targets.py get NAME KEY          one value (backend, kind, part, ...)
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "targets.json")) as _f:
    TARGETS = {k: v for k, v in json.load(_f).items() if not k.startswith("_")}


def names(backend=None):
    """Target names, in file order; only those of one backend if given."""
    return [n for n, t in TARGETS.items() if backend in (None, t["backend"])]


def get(name):
    if name not in TARGETS:
        raise KeyError("unknown target %r (known: %s)" % (name, ", ".join(TARGETS)))
    return dict(TARGETS[name], name=name)


def flow_overrides(name, startup=None):
    """Flow-config keys a Catapult ASIC target fixes: its library, and the
    startup script that loads it. The script path is a site fact
    (site.json tech_startup); a target with none gets ''."""
    target = get(name)
    if startup is None:
        from slurm import site_config
        startup = site_config.TECH_STARTUP.get(name, "")
    out = dict(target.get("flow", {}))
    out["startup"] = startup
    return out


def main(argv):
    if argv == ["list"]:
        for name in TARGETS:
            t = TARGETS[name]
            print("%-12s %-10s %-5s %s" % (name, t["backend"], t["kind"], t.get("description", "")))
    elif len(argv) == 3 and argv[0] == "get":
        try:
            print(get(argv[1])[argv[2]])
        except KeyError as e:
            sys.exit("targets: %s" % e.args[0] if argv[1] not in TARGETS
                     else "targets: %s has no %r" % (argv[1], argv[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(HERE))
    main(sys.argv[1:])
