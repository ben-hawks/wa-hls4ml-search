"""Catapult HLS (ASIC) through Catapult's own hls4ml flow.

The work is done by iter_manager_catapult.py, which the SLURM jobs call
directly; this class is the same steps behind the Backend interface.
"""

import os

from wa_search.backends.base import Backend


class CatapultBackend(Backend):
    name = "catapult"
    licensed = True

    def prepare(self, model, build_dir, target, options=None):
        """model: (name, Keras JSON string). options: flow_config (a
        CatapultDataflowConfig), data_models (folder for the .h5 and flow
        config), launcher and flow_tcl paths. build_dir is the run's build
        root; the design gets build_dir/<name>."""
        import iter_manager_catapult as im
        from qkeras.utils import _add_supported_quantized_objects

        options = dict(options or {})
        name, model_json = model
        custom_objects = {}
        _add_supported_quantized_objects(custom_objects)
        line = im._prepare_single_model((
            name, model_json, options["data_models"], build_dir, options["flow_config"],
            options.get("launcher"), options.get("flow_tcl"), custom_objects))
        return im._parse_job_line(line)

    def run(self, job):
        import iter_manager_catapult as im
        im._run_catapult_flow(**job)

    def parse_report(self, build_dir):
        from catapult_report import parse_catapult_report
        return parse_catapult_report(os.path.join(build_dir, "catapult_native"))
