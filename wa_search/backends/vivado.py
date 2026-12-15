"""Vivado/Vitis HLS (AMD FPGAs) through hls4ml.

run_search_iteration.run_iter() drives these steps for the dataset runs; they
are separate here so a design can be converted without a tool install, and so
other hls4ml backends can reuse the configuration step.
"""

import logging
import os

from wa_search.backends.base import Backend

logger = logging.getLogger(__name__)


def tool_backend():
    """hls4ml backend name for the tools in the environment: 'Vitis' when both
    XILINX_VIVADO and XILINX_VITIS are set, else 'Vivado'. Puts their bin
    folders on PATH once."""
    path = os.environ.get("PATH", "").split(os.pathsep)
    vivado, vitis = os.environ.get("XILINX_VIVADO"), os.environ.get("XILINX_VITIS")
    for root in (vivado, vitis if vivado else None):
        if root and os.path.join(root, "bin") not in path:
            path.insert(0, os.path.join(root, "bin"))
    os.environ["PATH"] = os.pathsep.join(path)
    if vivado and vitis:
        return "Vitis"
    if not vivado:
        logger.warning("No Vivado or Vitis environment variables found, using default Vivado backend")
    return "Vivado"


def hls_config(model, reuse_factor, strategy, hls4ml_backend):
    """Per-layer hls4ml config with one reuse factor on every dense and conv layer."""
    import hls4ml

    config = hls4ml.utils.config_from_keras_model(model, granularity="name", backend=hls4ml_backend)
    config["Model"]["ReuseFactor"] = reuse_factor
    config["Model"]["Strategy"] = strategy
    for layer in config["LayerName"]:
        if "dense" in layer.lower() or "conv" in layer.lower():
            config["LayerName"][layer]["ReuseFactor"] = reuse_factor
    return config


def convert(model, config, output_dir, part, hls4ml_backend, conv=False):
    """Keras model -> hls4ml model. conv=True uses io_stream, as CNNs need."""
    import hls4ml

    if conv:
        cfg = hls4ml.converters.create_config(backend=hls4ml_backend)
        cfg["IOType"] = "io_stream"
        cfg["HLSConfig"] = config
        cfg["KerasModel"] = model
        cfg["OutputDir"] = output_dir
        cfg["Part"] = part
        return hls4ml.converters.keras_to_hls(cfg)
    return hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, part=part, backend=hls4ml_backend)


class VivadoBackend(Backend):
    name = "vivado"
    licensed = False

    def prepare(self, model, build_dir, target, options=None):
        """model: a Keras model. target: an entry of slurm/targets.json (its
        'part'). options: reuse_factor, strategy, conv, vsynth. Writes the HLS
        project and returns the job for run()."""
        options = dict(options or {})
        backend = tool_backend()
        config = hls_config(model, options.get("reuse_factor", 1),
                            options.get("strategy", "Resource"), backend)
        hls_model = convert(model, config, build_dir, target["part"], backend,
                            conv=options.get("conv", False))
        hls_model.write()
        self._hls_model = hls_model
        return {"build_dir": build_dir, "vsynth": bool(options.get("vsynth", False)),
                "hls_config": config, "part": target["part"]}

    def run(self, job):
        self._hls_model.build(csim=False, vsynth=job["vsynth"], cosim=False, export=False)

    def parse_report(self, build_dir):
        import hls4ml
        return hls4ml.report.vivado_report.parse_vivado_report(build_dir)
