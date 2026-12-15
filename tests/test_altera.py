"""The Altera backend's parts that need neither hls4ml nor the tools."""

import json
import os
import subprocess
import sys

import pytest

from wa_search import report
from wa_search.backends import altera, for_target, get_backend
from slurm import targets

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# hls4ml's oneAPI/Altera report: one entry per build type, numbers as strings in 'Loop'.
HLS = {"total": {"alut": 1200, "reg": 3400, "ram": 2, "dsp": 6, "mlab": 1},
       "available": {"alut": 900000, "reg": 1800000, "ram": 7000, "dsp": 4500, "mlab": 40000}}
LOOP = {"worstFrequency": "480.0", "worstII": "4", "worstLatency": "9.0"}
REPORT_ONLY = {"report": {"HLS": HLS, "Loop": LOOP}}
FULL = {"fpga": {"HLS": HLS, "Loop": LOOP,
                 "Quartus": {"fmax": 400.0, "alm": 810.5, "alut": 1100, "reg": 3100, "dsp": 6, "ram": 2, "mlab": 1}}}


def test_good_needs_hls_numbers():
    assert report.is_good(REPORT_ONLY, "altera")
    assert report.is_good(FULL, "altera")
    for bad in ({}, {"report": {}}, {"report": {"HLS": {"total": {}}, "Loop": LOOP}}):
        assert not report.is_good(bad, "altera")


def test_fpga_build_without_quartus_numbers_is_not_good():
    assert not report.is_good({"fpga": {"HLS": HLS, "Loop": LOOP}}, "altera")


def test_normalize_report_only():
    out = report.normalize(REPORT_ONLY, "altera", "agilex7")
    assert out["good"] and out["backend"] == "altera" and out["target"] == "agilex7"
    assert out["latency"]["cycles_max"] == 9 and out["latency"]["interval_max"] == 4
    assert out["resources"]["hls"] == {"alut": 1200, "reg": 3400, "dsp": 6, "ram": 2, "mlab": 1}
    assert out["resources"]["rtl"] == {}


def test_normalize_full_compile_has_quartus_numbers_and_clock():
    out = report.normalize(FULL, "altera")
    assert out["resources"]["rtl"]["alm"] == 810.5 and out["resources"]["rtl"]["fmax"] == 400.0
    assert out["latency"]["clock_estimated_ns"] == 2.5


def test_target_and_license_rule():
    assert targets.get("agilex7")["backend"] == "altera"
    backend = for_target("agilex7")
    assert backend is get_backend("altera") or backend.name == "altera"
    assert backend.needs_license("fpga") and not backend.needs_license("report")


def test_flow_selection(monkeypatch):
    monkeypatch.delenv("WA_ALTERA_FLOW", raising=False)
    monkeypatch.setattr(altera, "available_flows", lambda: ["oneapi", "ipgen"])
    assert altera.pick_flow() == "oneapi"
    assert altera.pick_flow("ipgen") == "ipgen"
    monkeypatch.setenv("WA_ALTERA_FLOW", "ipgen")
    assert altera.pick_flow() == "ipgen"
    with pytest.raises(ValueError):
        altera.pick_flow("quartus")
    monkeypatch.delenv("WA_ALTERA_FLOW")
    monkeypatch.setattr(altera, "available_flows", lambda: ["oneapi"])
    with pytest.raises(RuntimeError):
        altera.pick_flow("ipgen")
    monkeypatch.setattr(altera, "available_flows", lambda: ["ipgen"])
    assert altera.pick_flow() == "ipgen"


def test_both_flows_share_one_job_shape():
    assert set(altera.FLOWS["oneapi"]) == set(altera.FLOWS["ipgen"])
    assert altera.FLOWS["oneapi"]["compiler"] == "icpx" and altera.FLOWS["ipgen"]["compiler"] == "ahls"


def _run_dir(tmp_path, n, build_type):
    run = tmp_path / "run"
    (run / "build").mkdir(parents=True)
    builds = [str(run / "build" / ("dense_1l_%d" % i)) for i in range(n)]
    (run / "joblist.txt").write_text("".join(b + "\n" for b in builds))
    (run / "run.json").write_text(json.dumps({"build_type": build_type}))
    return run


def _jobs(run, *args):
    env = dict(os.environ, WA_SITE="aces")
    env.pop("WA_LICENSES", None)
    return subprocess.run([sys.executable, os.path.join(REPO, "iter_manager_altera.py"), "jobs",
                           "--run-dir", str(run)] + list(args), env=env, cwd=REPO,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)


def test_jobs_only_plan_unless_asked_to_write(tmp_path):
    run = _run_dir(tmp_path, 30, "report")
    p = _jobs(run)                                   # cores and memory per design from slurm/defaults.json
    assert p.returncode == 0 and "plan only" in p.stdout, p.stdout
    assert not (run / "jobs").exists()


def test_jobs_fill_every_seat_within_the_job_limit(tmp_path):
    run = _run_dir(tmp_path, 2000, "fpga")
    p = _jobs(run, "--cpus-per-design", "8", "--mem-per-design-gb", "64", "--seats", "500", "--write")
    assert p.returncode == 0, p.stdout
    scripts = sorted((run / "jobs").glob("*.sh"))
    assert len(scripts) <= 40                       # ACES: 40 running jobs
    slots, listed = 0, []
    for s in scripts:
        text = s.read_text()
        slots += int(text.split("parallel -j ")[1].split()[0])
        listed += (run / "jobs" / (s.stem + ".designs")).read_text().split()
        assert "--account=157537460776" in text
    assert slots == 500                             # every seat, never more
    assert sorted(listed) == sorted((run / "joblist.txt").read_text().split())


def test_full_compile_without_seats_is_refused(tmp_path):
    p = _jobs(_run_dir(tmp_path, 5, "fpga"), "--cpus-per-design", "8", "--mem-per-design-gb", "64")
    assert p.returncode != 0 and "seats" in p.stdout


def test_report_builds_need_no_seats(tmp_path):
    run = _run_dir(tmp_path, 30, "report")
    p = _jobs(run, "--cpus-per-design", "4", "--mem-per-design-gb", "32", "--write")
    assert p.returncode == 0, p.stdout
    assert "LM_LICENSE_FILE" not in "".join(s.read_text() for s in (run / "jobs").glob("*.sh"))


def test_status_counts_each_state(tmp_path):
    from slurm.tools import altera_status

    run = _run_dir(tmp_path, 4, "report")
    (run / "reports").mkdir()
    (run / "reports" / "dense_1l_0.json").write_text(json.dumps({"good": True}))
    (run / "reports" / "dense_1l_1.json").write_text(json.dumps({"good": False}))
    (run / "build" / "dense_1l_2" / "build").mkdir(parents=True)
    (run / "prepare_failed.tsv").write_text("dense_1l_9\tNotImplementedError: nope\n")
    states, info = altera_status.classify(str(run))
    assert {k: len(v) for k, v in states.items()} == {"good": 1, "no QoR": 1, "started": 1, "waiting": 1}
    assert info == {"build_type": "report"}
    assert altera_status.prepare_failures(str(run)) == [["dense_1l_9", "NotImplementedError: nope"]]
    assert altera_status.main([str(run), "--details"]) == 0


def test_generator_dry_run_needs_no_keras(tmp_path, capsys):
    import gen_models_hgq2

    gen_models_hgq2.main(["--group", "demo_1l_20", "--out", str(tmp_path / "m"), "--dry-run"])
    assert "20 design(s) of group demo_1l_20" in capsys.readouterr().out
    assert not (tmp_path / "m").exists()
