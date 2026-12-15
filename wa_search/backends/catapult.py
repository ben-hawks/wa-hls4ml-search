"""Catapult HLS (ASIC) through Catapult's own hls4ml flow.

The steps for one design, used by iter_manager_catapult.py (which the SLURM
jobs call) and, behind the Backend interface, by CatapultBackend:

    prepare_model   model JSON -> build folder, .h5, flow config; returns a job line
    run_flow        start Catapult on one build folder, with retries
    process_build   parse the report and write the tarball (skips what exists)
    collect_reports process_build over every build of a run

A job line is four tab-separated paths: build folder, launcher, flow Tcl script,
flow config JSON (format_job_line / parse_job_line). joblist.txt holds one per
design.
"""

import glob
import json
import logging
import os
import random
import shutil
import subprocess
import tarfile
import time

from util.catapult_dataflow_config import CatapultDataflowConfig
from wa_search.backends.base import Backend

logger = logging.getLogger(__name__)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JOB_SEP = "\t"


def parse_catapult_report(catapult_dir):
    """Catapult's report as a dict (None when unreadable); imported on first
    use so that this module loads without the report parser's dependencies."""
    from catapult_report import parse_catapult_report as parse

    return parse(catapult_dir)


def format_job_line(hls_dir, shell_script, flow_tcl, cfg_json):
    """Serialize one job's parameters to a single tab-separated line for joblist.txt."""
    parts = [
        os.path.abspath(hls_dir),
        os.path.abspath(shell_script) if shell_script else "",
        os.path.abspath(flow_tcl) if flow_tcl else "",
        os.path.abspath(cfg_json) if cfg_json else "",
    ]
    return JOB_SEP.join(parts)


def parse_flow_sets(pairs):
    """Turn --flow-set KEY=VALUE strings into kwargs for CatapultDataflowConfig.override.

    Values are coerced to the dataclass field's declared type so that
    `--flow-set default_reuse_factor=4` yields an int, not the string "4".
    Unknown keys are rejected by override() itself.
    """
    import dataclasses

    field_types = {f.name: f.type for f in dataclasses.fields(CatapultDataflowConfig)}
    overrides = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"--flow-set expects KEY=VALUE, got: {pair!r}")
        key, _, raw = pair.partition("=")
        key, raw = key.strip(), raw.strip()
        if key not in field_types:
            raise KeyError(f"Unknown flow config key: {key}")
        ftype = field_types[key]
        # Annotations may be strings, Optional[...] or Literal[...]; match on text.
        text = ftype if isinstance(ftype, str) else str(ftype)
        if "int" in text and "float" not in text:
            overrides[key] = int(raw)
        elif "float" in text:
            overrides[key] = float(raw)
        else:
            overrides[key] = raw
    return overrides


def parse_job_line(line):
    """Deserialize a joblist.txt line back into keyword arguments for run_flow."""
    parts = line.strip().split(JOB_SEP)
    if len(parts) != 4:
        raise ValueError(f"Expected 4 tab-separated fields, got {len(parts)}: {line!r}")
    hls_dir, shell_script, flow_tcl, cfg_json = parts
    return {
        "hls_dir": hls_dir,
        "shell_script": shell_script or None,
        "flow_tcl": flow_tcl or None,
        "cfg_json": cfg_json or None,
    }


def load_license_config(path):
    """
    Load license_servers.json and return (total_licenses, lm_license_file_str).

    The JSON format is:
    {
      "servers": [
        {"host": "server1.example.com", "port": 1717, "licenses": 4},
        {"host": "server2.example.com", "port": 1717, "licenses": 2}
      ]
    }

    Returns:
        tuple: (total_licenses: int, lm_license_file: str, servers: list)
               lm_license_file is in FlexLM format: "port@host1:port@host2:..."
               servers is the raw list of {"host", "port", "licenses"} dicts.
    """
    with open(path, "r") as f:
        cfg = json.load(f)

    servers = cfg["servers"]
    if not servers:
        raise ValueError(f"No servers defined in {path}")

    total_licenses = sum(s["licenses"] for s in servers)
    lm_parts = [f"{s['port']}@{s['host']}" for s in servers]
    lm_license_file = ":".join(lm_parts)

    if total_licenses <= 0:
        raise ValueError(f"Total licenses must be > 0, got {total_licenses}")

    return total_licenses, lm_license_file, servers


def make_tarfile(output_path, source_dir, extra_files=None, exclude_dirs=None):
    """Create .tar.gz of source_dir, skipping directory names in exclude_dirs.

    extra_files: list of absolute paths added at the tarball root (outside source_dir).
    """
    exclude_set = set(exclude_dirs or [])

    def _filter(tarinfo):
        for part in tarinfo.name.split(os.sep):
            if part in exclude_set:
                return None
        return tarinfo

    with tarfile.open(output_path, "w:gz") as tar:
        tar.add(source_dir, arcname=os.path.basename(source_dir), filter=_filter)
        for extra in (extra_files or []):
            path, arcname = extra if isinstance(extra, tuple) else (extra, os.path.basename(extra))
            if os.path.isfile(path):
                tar.add(path, arcname=arcname)


def run_flow(hls_dir, shell_script=None, flow_tcl=None, cfg_json=None):
    hls_dir_abs = os.path.abspath(hls_dir)

    # Each default applies on its own: passing only one of the two keeps it.
    if shell_script is None:
        shell_script = os.path.join(REPO, "Correlator4_scripts", "catapult_shell.sh")
    if flow_tcl is None:
        flow_tcl = os.path.join(REPO, "util", "catapult_hls4ml_flow.tcl")

    if cfg_json is None:
        cfg_json = ""

    # Write TCL commands to a file to avoid shell quoting issues with --cmd.
    tcl_script = os.path.join(hls_dir_abs, "_run.tcl")
    with open(tcl_script, "w") as f:
        f.write(f"set model_path {{{hls_dir_abs}/keras_model.h5}}\n")
        f.write(f"set out_dir {{{hls_dir_abs}/catapult_native}}\n")
        f.write(f"set cfg_json {{{cfg_json}}}\n")
        f.write("set run_synth 1\n")
        f.write("set auto_exit 0\n")
        f.write(f"dofile {{{flow_tcl}}}\n")

    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        result = subprocess.run(
            [
                shell_script,
                "--work-dir", hls_dir_abs,
                "--cmd", f"source {{{tcl_script}}}; exit",
            ],
            cwd=hls_dir_abs,
        )
        if result.returncode == 0:
            return
        wait = random.uniform(30, 90) * attempt
        if attempt < max_attempts:
            logger.warning(
                f"Catapult exited with code {result.returncode} "
                f"(attempt {attempt}/{max_attempts}), retrying in {wait:.0f}s..."
            )
            time.sleep(wait)
    raise subprocess.CalledProcessError(result.returncode, result.args)


def process_build(catapult_dir, run_dir):
    """Parse report and create tarball for one completed synthesis.

    Idempotent: skips steps whose output files already exist.
    Returns True if the report was successfully parsed (or already existed).
    """
    tag = os.path.basename(os.path.dirname(catapult_dir))
    raw_report_dir = os.path.join(run_dir, "data", "reports", "raw")
    tar_dir = os.path.join(run_dir, "tarballs")
    os.makedirs(raw_report_dir, exist_ok=True)
    os.makedirs(tar_dir, exist_ok=True)

    raw_json_path = os.path.join(raw_report_dir, f"{tag}.json")
    tar_path = os.path.join(tar_dir, f"{tag}.tar.gz")

    if not os.path.exists(raw_json_path):
        report = parse_catapult_report(catapult_dir)
        if report is None:
            logger.warning(f"Failed to parse report for {tag}")
            return False
        with open(raw_json_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved report for {tag} → {raw_json_path}")

    if not os.path.exists(tar_path):
        model_json_path = os.path.join(os.path.dirname(catapult_dir), "model.json")
        make_tarfile(
            tar_path,
            catapult_dir,
            extra_files=[(model_json_path, "model.json"), (raw_json_path, "report.json")],
            exclude_dirs=["SIF"],
        )
        logger.info(f"Tarball: {tar_path}")

    return True


def collect_reports(run_dir):
    """Parse all completed builds in run_dir and create report JSONs + tarballs.

    Skips builds already processed on compute nodes (both files will exist).
    """
    build_root = os.path.join(run_dir, "build")
    logger.info("Collecting synthesis reports...")
    build_dirs = sorted(glob.glob(os.path.join(build_root, "*", "catapult_native")))
    parsed_count = sum(
        process_build(catapult_dir, run_dir) for catapult_dir in build_dirs
    )
    raw_report_dir = os.path.join(run_dir, "data", "reports", "raw")
    logger.info(f"Collected {parsed_count}/{len(build_dirs)} reports to {raw_report_dir}")


def prepare_model(task):
    model_name, model_desc, data_models, build_root, base_cfg, shell_script, flow_tcl, co = task
    tag = model_name
    tag_data_dir = os.path.abspath(os.path.join(data_models, tag))
    tag_build_dir = os.path.abspath(os.path.join(build_root, tag))
    os.makedirs(tag_data_dir, exist_ok=True)
    os.makedirs(tag_build_dir, exist_ok=True)

    from tensorflow.keras.models import model_from_json

    model = model_from_json(model_desc, custom_objects=co)
    h5_data = os.path.join(tag_data_dir, "keras_model.h5")
    model.save(h5_data, include_optimizer=False)

    with open(os.path.join(tag_build_dir, "model.json"), "w") as f:
        f.write(model_desc)
    shutil.copy2(h5_data, os.path.join(tag_build_dir, "keras_model.h5"))

    cfg = base_cfg.override(output_dir=os.path.join(tag_build_dir, "catapult_native"))
    cfg_json_path = os.path.join(tag_data_dir, "dataflow_config.json")
    cfg.save_json(cfg_json_path)

    return format_job_line(
        hls_dir=tag_build_dir,
        shell_script=shell_script,
        flow_tcl=flow_tcl,
        cfg_json=cfg_json_path,
    )


class CatapultBackend(Backend):
    name = "catapult"
    licensed = True

    def prepare(self, model, build_dir, target, options=None):
        """model: (name, Keras JSON string). options: flow_config (a
        CatapultDataflowConfig), data_models (folder for the .h5 and flow
        config), launcher and flow_tcl paths. build_dir is the run's build
        root; the design gets build_dir/<name>."""
        from qkeras.utils import _add_supported_quantized_objects

        options = dict(options or {})
        name, model_json = model
        custom_objects = {}
        _add_supported_quantized_objects(custom_objects)
        line = prepare_model((
            name, model_json, options["data_models"], build_dir, options["flow_config"],
            options.get("launcher"), options.get("flow_tcl"), custom_objects))
        return parse_job_line(line)

    def run(self, job):
        run_flow(**job)

    def parse_report(self, build_dir):
        return parse_catapult_report(os.path.join(build_dir, "catapult_native"))
