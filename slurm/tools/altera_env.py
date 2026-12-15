#!/usr/bin/env python3
"""Read-only checks that the Altera flow can run on this site.

    python3 -m slurm.tools.altera_env [--build-type report|fpga]

Checks the site file, the venv and what it holds (hls4ml and which Altera flow
it offers, HGQ2, Keras), the tool setup script, the HLS compiler, cmake and GNU
parallel after sourcing it, and, for build type fpga, Quartus and the license
file's seats. Each check prints OK, WARN or FAIL; the exit status is 1 if any
check failed. Nothing is written, no license is checked out and no job is
submitted. Whether a license is actually granted is only known from a first
small `fpga` run.
"""

import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from slurm import site_config as site  # noqa: E402

failed = []


def report(status, what, detail=""):
    print("%-4s  %-18s %s" % (status, what, detail))
    if status == "FAIL":
        failed.append(what)


def sh(script):
    """(exit status, stdout) of a bash snippet."""
    p = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       universal_newlines=True)
    return p.returncode, p.stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-type", choices=["report", "fpga"], default="report")
    args = ap.parse_args(argv)

    name = os.environ.get("WA_SITE") or "default (slurm/site.json)"
    report("OK", "site", "%s: account %s, partition %s" % (name, site.ACCOUNT, site.SITE.get("partition", "-")))
    lim = site.LIMITS
    if lim.get("node_cores"):
        report("OK", "limits", "%s cores and %s GB per node; %s jobs; %s nodes per job; %s"
               % (lim["node_cores"], site.NODE_USABLE_GB, lim.get("max_jobs", "no limit on"),
                  lim.get("max_nodes_per_job", "no limit on"), lim.get("max_time", "no time limit")))
    else:
        report("FAIL", "limits", "the site file has no limits.node_cores; set WA_SITE=aces?")

    venv = site.venv()
    if not os.path.isfile(venv):
        report("FAIL", "venv", "%s is missing (pip install -r requirements/altera-hgq2.txt)" % venv)
    else:
        code = ("import hls4ml, sys; from hls4ml.backends import get_available_backends as g; "
                "b = [x.lower() for x in g()]; "
                "print(hls4ml.__version__, ','.join(f for f, n in (('oneapi', 'oneapi'), ('ipgen', 'altera')) if n in b) or '-')")
        rc, out = sh("source %s && python -c %r" % (venv, code))
        if rc != 0 or not out:
            report("FAIL", "hls4ml", "does not import in %s" % venv)
        else:
            version, flows = out.split()[-2:]
            report("OK" if flows != "-" else "FAIL", "hls4ml", "%s; Altera flow(s): %s" % (version, flows))
        rc, out = sh("source %s && python -c 'import hgq, keras; print(hgq.__version__, keras.__version__)'" % venv)
        report("OK" if rc == 0 else "WARN", "hgq2", "hgq2 %s, keras %s" % tuple(out.split()[-2:]) if rc == 0
               else "not importable: only QKeras batch files can be prepared")

    setup = ""
    modules = site.SITE.get("modules")
    if modules:
        path = os.path.join(REPO, modules)
        if os.path.isfile(path):
            setup = "source %s >/dev/null 2>&1; " % path
            report("OK", "tool setup", modules)
        else:
            report("FAIL", "tool setup", "%s is missing" % modules)
    for tool, why in (("icpx", "the oneAPI HLS compiler (flow oneapi)"), ("cmake", "configures each build"),
                      ("parallel", "GNU parallel runs the designs of a job")):
        rc, out = sh(setup + "command -v " + tool)
        report("OK" if rc == 0 else "FAIL", tool, out if rc == 0 else "not on PATH: " + why)

    if args.build_type == "fpga":
        rc, out = sh(setup + "command -v quartus_sh")
        report("OK" if rc == 0 else "FAIL", "quartus_sh", out if rc == 0 else "not on PATH: build type fpga needs Quartus Prime Pro")
        seats = site.seats()
        if os.environ.get("WA_LICENSES"):
            report("WARN", "license", "WA_LICENSES=%s; seats unknown, pass SEATS=" % os.environ["WA_LICENSES"])
        elif seats:
            report("OK", "license", "%d seat(s) at %s" % (seats, site.licenses()))
        else:
            report("FAIL", "license", "%s lists no seats (copy the .example.json)" % os.path.basename(site.LICENSE_FILE))
    else:
        report("OK", "license", "build type report holds no Quartus license (unverified until tools are installed)")

    print()
    print("FAILED: %s" % ", ".join(failed) if failed else "all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
