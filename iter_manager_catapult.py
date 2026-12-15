"""Catapult synthesis runner: generates a run's models, prepares one build
folder per design, then runs Catapult on them sequentially, under GNU parallel
or as a SLURM job array, and collects the reports.

    iter_manager_catapult.py -o OUT ...                    a whole run
    iter_manager_catapult.py -o OUT --run-single-job LINE  one design (job slots call this)
    iter_manager_catapult.py -o OUT --collect-slurm RUN    parse reports of a finished run

The per-design steps are in wa_search/backends/catapult.py.
"""

import argparse
import os
import json
import glob
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from qkeras.utils import _add_supported_quantized_objects
import subprocess
import logging
import shutil

from util.catapult_dataflow_config import CatapultDataflowConfig
from slurm import job_array, cli as slurm_cli
from wa_search.backends import catapult
from wa_search.backends.catapult import parse_flow_sets  # noqa: F401  (part of this module's interface)

# The Catapult steps live in wa_search/backends/catapult.py; these names are
# what the repair tools and older scripts import from here.
_format_job_line = catapult.format_job_line
_parse_job_line = catapult.parse_job_line
_load_license_config = catapult.load_license_config
_make_tarfile = catapult.make_tarfile
_run_catapult_flow = catapult.run_flow
_process_single_build = catapult.process_build
_collect_reports = catapult.collect_reports
_prepare_single_model = catapult.prepare_model

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _make_run_dir(output_root):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = uuid.uuid4().hex[:8]
    run_dir = os.path.join(output_root, f"run_{ts}_{run_id}")
    os.makedirs(run_dir, exist_ok=False)
    return run_dir


def _generate_models(batch_range, batch_size, config_params_arg, output_dir, cartesian=False):
    os.makedirs(output_dir, exist_ok=True)
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    gen_models_script = os.path.join(repo_dir, "gen_models.py")

    cmd = [
        "python",
        gen_models_script,
        "--output_dir",
        output_dir,
    ]

    if cartesian:
        cmd.append("--cartesian")
        logger.info(f"Generating models via subprocess (cartesian): output_dir={output_dir}")
    else:
        cmd += ["--batch_range", str(batch_range), "--batch_size", str(batch_size)]
        logger.info(
            f"Generating models via subprocess: batch_range={batch_range}, batch_size={batch_size}, output_dir={output_dir}"
        )

    if config_params_arg:
        if not os.path.isfile(config_params_arg):
            raise ValueError(
                "--gen_model_config_json must be a valid JSON config file path in subprocess mode"
            )
        cmd.extend(["--config", config_params_arg])
        logger.info(f"Loaded configuration from {config_params_arg}")

    subprocess.run(cmd, check=True)

def main(args):
    os.makedirs(args.output, exist_ok=True)
    run_dir = _make_run_dir(args.output)
    logger.info(f"Run directory: {run_dir}")

    # Output layout
    generated_models_dir = os.path.join(run_dir, "generated_models")
    build_root = os.path.join(run_dir, "build")
    data_root = os.path.join(run_dir, "data")
    data_batches = os.path.join(data_root, "batches")
    data_models = os.path.join(data_root, "models")
    raw_report_dir = os.path.join(data_root, "reports", "raw")
    proc_report_dir = os.path.join(data_root, "reports", "processed")
    tar_dir = os.path.join(run_dir, "tarballs")

    os.makedirs(generated_models_dir, exist_ok=True)
    os.makedirs(data_batches, exist_ok=True)
    os.makedirs(data_models, exist_ok=True)
    os.makedirs(raw_report_dir, exist_ok=True)
    os.makedirs(proc_report_dir, exist_ok=True)
    os.makedirs(tar_dir, exist_ok=True)
    os.makedirs(build_root, exist_ok=True)

    _generate_models(args.batch_range, args.batch_size, args.gen_model_config_json, generated_models_dir,
                     cartesian=args.cartesian)

    batch_files = sorted(glob.glob(os.path.join(generated_models_dir, "*_batch_*.json")))
    assert batch_files, f"[ERROR] No generated batch JSON files found in {generated_models_dir}"

    # Load base flow config once (optional)
    if args.flow_config_json:
        base_cfg = CatapultDataflowConfig.load_json(args.flow_config_json)
        logger.info(f"Loaded flow config JSON: {args.flow_config_json}")
    else:
        base_cfg = CatapultDataflowConfig()
        logger.info("Using default CatapultDataflowConfig()")

    flow_overrides = parse_flow_sets(args.flow_set)
    if flow_overrides:
        base_cfg = base_cfg.override(**flow_overrides)
        logger.info(f"Flow config overrides: {flow_overrides}")

    # --- Prepare phase: generate models, save configs, collect job entries ---
    job_lines = []

    co = {}
    _add_supported_quantized_objects(co)
    n_workers = min(16, os.cpu_count() or 8)
    for batch_file in batch_files:
        print(f"Found JSON File, loading: {batch_file}")

        # Copy batch JSON into run/data/batches/
        batch_copy = os.path.join(data_batches, os.path.basename(batch_file))
        if os.path.abspath(batch_file) != os.path.abspath(batch_copy):
            shutil.copy2(batch_file, batch_copy)

        with open(batch_file, "r") as file:
            models = json.load(file)
        print(f"[INFO] Preparing {len(models)} models in parallel (workers={n_workers})...")

        tasks = [
            (name, desc, data_models, build_root, base_cfg,
             args.catapult_shell, args.flow_tcl, co)
            for name, desc in models.items()
        ]
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            job_lines.extend(executor.map(_prepare_single_model, tasks))


    # Write joblist (for both parallel and sequential runs)
    joblist_path = os.path.join(run_dir, "joblist.txt")
    with open(joblist_path, "w") as jf:
        jf.write("\n".join(job_lines) + "\n")
    logger.info(f"Wrote {len(job_lines)} jobs to {joblist_path}")

    if args.prepare_only:
        logger.info("--prepare-only: model generation complete, exiting before synthesis.")
        logger.info(f"Run dir : {run_dir}")
        logger.info(f"Joblist : {joblist_path} ({len(job_lines)} jobs)")
        return

    # --- Synthesis phase ---
    if args.slurm:
        # SLURM job array mode
        if not args.license_config:
            raise SystemExit("ERROR: --slurm requires --license_config")
        total_licenses, lm_license_file, servers = _load_license_config(args.license_config)
        logger.info(f"SLURM mode: {total_licenses} licenses, LM_LICENSE_FILE={lm_license_file}")
        job_array.submit(args, run_dir, joblist_path, job_lines, total_licenses,
                         lm_license_file, servers)
    elif args.license_config:
        # Parallel mode via GNU parallel
        total_licenses, lm_license_file, servers = _load_license_config(args.license_config)
        logger.info(f"Parallel mode: {total_licenses} licenses, LM_LICENSE_FILE={lm_license_file}")

        env = os.environ.copy()
        env["LM_LICENSE_FILE"] = lm_license_file

        joblog_path = os.path.join(run_dir, f"parallel_joblog_{datetime.now().strftime('%Y%m%d_%H%M%S')}.tsv")

        parallel_cmd = [
            "parallel",
            "--line-buffer",
            "--halt", "soon,fail=1",
            "--joblog", joblog_path,
            "-j", str(total_licenses),
            sys.executable, os.path.abspath(__file__),
            "-o", args.output,
            "--run-single-job", "{}",
        ]

        logger.info(f"Launching GNU parallel with -j {total_licenses}")
        logger.info(f"Job log: {joblog_path}")

        result = subprocess.run(
            parallel_cmd,
            input="\n".join(job_lines) + "\n",
            text=True,
            env=env,
        )

        if result.returncode != 0:
            logger.error(f"GNU parallel exited with code {result.returncode}")
            logger.error(f"Check job log: {joblog_path}")
            sys.exit(result.returncode)

        logger.info(f"All parallel jobs completed.\nJob log: {joblog_path}")
    else:
        # Sequential mode (backward compatible)
        for i, job_line in enumerate(job_lines):
            job_kwargs = _parse_job_line(job_line)
            logger.info(f"Running job {i+1}/{len(job_lines)}: {job_kwargs['hls_dir']}")
            _run_catapult_flow(**job_kwargs)

    # --- Report collection phase ---
    _collect_reports(run_dir)
    logger.info(f"Run complete. Results in: {run_dir}")


def create_parser():
    """
    Create and configure the argument parser.

    Returns:
        argparse.ArgumentParser: Configured argument parser
    """
    parser = argparse.ArgumentParser(description='Catapult synthesis runner for generated model JSON')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output directory root (output)')
    parser.add_argument('--batch_range', type=int, default=1, help='Number of batch JSON files to generate when --file is not provided')
    parser.add_argument('--batch_size', type=int, default=1, help='Number of models per generated batch JSON when --file is not provided')
    parser.add_argument('--gen_model_config_json', type=str, default=None, help='gen_models config file path or inline JSON string')
    parser.add_argument('--catapult_shell', type=str, default=None, help='Path to catapult_shell.sh')
    parser.add_argument('--flow_tcl', type=str, default=None, help='Path to catapult_hls4ml_flow.tcl')
    parser.add_argument('--flow_config_json', type=str, default=None, help='Path to CatapultDataflowConfig JSON')
    parser.add_argument('--flow-set', action='append', default=[], metavar='KEY=VALUE',
        help='Override one flow config key (repeatable), e.g. --flow-set default_reuse_factor=4. '
             'Applied on top of --flow_config_json.')
    parser.add_argument('--license_config', type=str, default=None, help='Path to license_servers.json. Enables parallel synthesis via GNU parallel.')
    parser.add_argument('--run-single-job', type=str, default=None, metavar='JOB_LINE', help='Run a single synthesis job from a tab-separated job line (used internally by GNU parallel)')
    parser.add_argument('--cartesian', action='store_true',
        help='Enumerate the full Cartesian product of the design space instead of random sampling')
    parser.add_argument('--prepare-only', action='store_true',
        help='Generate models and write joblist.txt, then exit without running synthesis.')

    # SLURM job array options (defined in slurm/cli.py — see slurm/README.md)
    slurm_cli.add_slurm_args(parser)

    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    if args.collect_slurm is not None:
        _collect_reports(args.collect_slurm)
        sys.exit(0)
    elif args.run_single_job is not None:
        job_kwargs = _parse_job_line(args.run_single_job)
        hls_dir = os.path.abspath(job_kwargs['hls_dir'])
        run_dir = os.path.dirname(os.path.dirname(hls_dir))
        tag = os.path.basename(hls_dir)
        tar_path = os.path.join(run_dir, "tarballs", f"{tag}.tar.gz")
        if os.path.exists(tar_path):
            logger.info(f"Already done (tarball exists): {tar_path}")
            sys.exit(0)
        logger.info(f"Running single job: {hls_dir}")
        _run_catapult_flow(**job_kwargs)
        catapult_dir = os.path.join(hls_dir, "catapult_native")
        _process_single_build(catapult_dir, run_dir)
    else:
        main(args)

