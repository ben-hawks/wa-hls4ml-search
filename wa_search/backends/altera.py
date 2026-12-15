"""Altera FPGAs through hls4ml's SYCL HLS flow.

hls4ml has had this flow under two names, with the same work area, make
targets and report files:

    flow      hls4ml backend   compiler   toolchain
    oneapi    'oneAPI'         icpx       Intel oneAPI with FPGA support
    ipgen     'Altera'         ahls       Altera HLS IP Gen (hls4ml after 1.3.1)

FLOWS below is the only place that knows the difference. Which one a design
uses is recorded in its job and report, so a dataset never mixes them unseen.
The flow is taken from WA_ALTERA_FLOW or the `flow` option; left to itself it
is the one the installed hls4ml offers (oneapi when both are present).

Two build types matter for the dataset, as csynth and vsynth do for Vivado:

    report   HLS estimates only: minutes, no Quartus run, no Quartus license
    fpga     full Quartus compile: ALMs, registers, fmax; one license per design

Only the Resource strategy exists for this flow, so reuse factor is the knob.
"""

import json
import os
import shutil
import subprocess

from wa_search import bitwidths
from wa_search.backends.base import Backend

FLOWS = {
    "oneapi": {"hls4ml_backend": "oneAPI", "compiler": "icpx",
               "report_module": "hls4ml.report.oneapi_report", "report_function": "parse_oneapi_report"},
    "ipgen": {"hls4ml_backend": "Altera", "compiler": "ahls",
              "report_module": "hls4ml.report.altera_report", "report_function": "parse_altera_report"},
}
BUILD_TYPES = ("report", "fpga")
JOB_FILE = "wa_job.json"


def available_flows():
    """The flows the installed hls4ml has a backend for."""
    from hls4ml.backends import get_available_backends

    have = {b.lower() for b in get_available_backends()}
    return [flow for flow, f in FLOWS.items() if f["hls4ml_backend"].lower() in have]


def pick_flow(requested=None):
    """The flow to use: the one asked for (option, then WA_ALTERA_FLOW), else
    the first one the installed hls4ml offers."""
    requested = requested or os.environ.get("WA_ALTERA_FLOW")
    have = available_flows()
    if requested:
        if requested not in FLOWS:
            raise ValueError("unknown Altera flow %r (known: %s)" % (requested, ", ".join(FLOWS)))
        if requested not in have:
            raise RuntimeError("this hls4ml has no %s backend (flow %r); it offers: %s"
                               % (FLOWS[requested]["hls4ml_backend"], requested, ", ".join(have) or "none"))
        return requested
    if not have:
        raise RuntimeError("this hls4ml has neither the oneAPI nor the Altera backend")
    return have[0]


def is_keras3(model):
    """True for a Keras 3 model (HGQ2), whose precisions hls4ml derives itself."""
    return not type(model).__module__.startswith(("keras.engine", "keras.src.engine", "tensorflow"))


def hls_config(model, reuse_factor, hls4ml_backend, default_precision="ac_fixed<16,6>"):
    """hls4ml configuration with one reuse factor on every dense and conv layer.

    A Keras 2 / QKeras model gets a per-layer config, as the Vivado flow does. A
    Keras 3 / HGQ2 model gets a model-level one: hls4ml reads its quantizers and
    derives every precision itself, and a per-layer precision would override that.
    """
    if is_keras3(model):
        return {"Model": {"Precision": default_precision, "ReuseFactor": reuse_factor,
                          "Strategy": "Resource"}}
    from wa_search.backends.vivado import hls_config as per_layer_config

    return per_layer_config(model, reuse_factor, "Resource", hls4ml_backend)


def layer_precisions(hls_model):
    """The fixed-point types hls4ml settled on, per layer: result, accumulator
    and weights. For an HGQ2 model these are derived from the weight values, not
    read from the configured bit widths, so they are part of what was built."""
    out = []
    for layer in hls_model.get_layers():
        row = {"name": layer.name, "class": layer.class_name}
        try:
            row["result"] = str(layer.get_output_variable().type.precision)
        except Exception:
            pass
        accum = layer.get_attr("accum_t")
        if accum is not None:
            row["accum"] = str(accum.precision)
        weights = {w.name: str(w.type.precision) for w in layer.get_weights()}
        if weights:
            row["weights"] = weights
        out.append(row)
    return out


class AlteraBackend(Backend):
    name = "altera"
    licensed = True     # for build type 'fpga'; see needs_license()

    @staticmethod
    def needs_license(build_type):
        """Only a full Quartus compile holds a Quartus license."""
        return build_type == "fpga"

    def prepare(self, model, build_dir, target, options=None):
        """Write the HLS work area for one design and return its job.

        model: a Keras/QKeras or HGQ2 model. target: an entry of
        slurm/targets.json (its 'part': a device family or a part number).
        options: project_name (the design's stem; required, it names the IP and
        keeps the output reproducible), reuse_factor (1), io_type ('io_parallel'),
        clock_period (5 ns), build_type ('report'), flow, default_precision,
        spec (what the design was asked to be; copied into the job).
        """
        import hls4ml

        options = dict(options or {})
        if not options.get("project_name"):
            raise ValueError("project_name is required: the default name gets a random "
                             "suffix on every write, so the same design would differ run to run")
        build_type = options.get("build_type", "report")
        if build_type not in BUILD_TYPES:
            raise ValueError("build_type %r is not one of %s" % (build_type, ", ".join(BUILD_TYPES)))
        flow = pick_flow(options.get("flow"))
        backend = FLOWS[flow]["hls4ml_backend"]
        reuse_factor = int(options.get("reuse_factor", 1))

        config = hls_config(model, reuse_factor, backend,
                            options.get("default_precision", "ac_fixed<16,6>"))
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=build_dir, backend=backend,
            part=target["part"], io_type=options.get("io_type", "io_parallel"),
            clock_period=options.get("clock_period", 5), project_name=options["project_name"])
        hls_model.write()

        job = {"build_dir": os.path.abspath(build_dir), "build_type": build_type, "flow": flow,
               "project_name": options["project_name"], "part": target["part"],
               "target": target.get("name"), "reuse_factor": reuse_factor,
               "io_type": options.get("io_type", "io_parallel"),
               "clock_period": options.get("clock_period", 5),
               "hls4ml_version": hls4ml.__version__,
               # what the design was asked to be, what its quantizers allow and
               # what hls4ml built: see wa_search/bitwidths.py
               "spec": options.get("spec") or {},
               "bitwidth": bitwidths.combine(bitwidths.target_from_model(model),
                                             bitwidths.built_from_hls_model(hls_model)),
               "precisions": layer_precisions(hls_model)}
        with open(os.path.join(build_dir, JOB_FILE), "w") as f:
            json.dump(job, f, indent=2)
        return job

    @staticmethod
    def load_job(build_dir):
        with open(os.path.join(build_dir, JOB_FILE)) as f:
            return json.load(f)

    def run(self, job):
        """cmake and make the build type in the work area, as hls4ml's own
        build() does, without loading the model again: a job slot only needs
        the work area prepare() wrote."""
        compiler = FLOWS[job["flow"]]["compiler"]
        if shutil.which(compiler) is None:
            raise RuntimeError("could not find %s on PATH; set up the %s toolchain"
                               % (compiler, "Altera HLS IP Gen" if job["flow"] == "ipgen" else "Intel oneAPI FPGA"))
        builddir = os.path.join(job["build_dir"], "build")
        os.makedirs(builddir, exist_ok=True)
        subprocess.run(["cmake", ".."], cwd=builddir, check=True)
        subprocess.run(["make", job["build_type"]], cwd=builddir, check=True)

    def parse_report(self, build_dir):
        """hls4ml's report for the work area, for the flow that built it, or None."""
        import importlib

        flow = FLOWS[self.load_job(build_dir)["flow"]]
        parse = getattr(importlib.import_module(flow["report_module"]), flow["report_function"])
        return parse(build_dir) or None
