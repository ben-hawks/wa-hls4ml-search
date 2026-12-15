"""Synthesis backends, by the name slurm/targets.json uses.

Backends import their tool's Python stack (TensorFlow, hls4ml) only when a
method needs it, so get_backend() itself is cheap and works in any python3.
"""

import importlib

_BACKENDS = {
    "altera": ("wa_search.backends.altera", "AlteraBackend"),
    "catapult": ("wa_search.backends.catapult", "CatapultBackend"),
    "vivado": ("wa_search.backends.vivado", "VivadoBackend"),
}


def names():
    return sorted(_BACKENDS)


def get_backend(name):
    if name not in _BACKENDS:
        raise KeyError("unknown backend %r (known: %s)" % (name, ", ".join(names())))
    module, cls = _BACKENDS[name]
    return getattr(importlib.import_module(module), cls)()


def for_target(target_name):
    """The backend that builds a target from slurm/targets.json."""
    from slurm import targets
    return get_backend(targets.get(target_name)["backend"])
