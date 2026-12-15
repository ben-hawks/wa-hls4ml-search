"""One report shape for every backend.

Each tool writes its own report (hls4ml's Vivado dict, catapult_report.py's
dict). normalize() maps either to the shape below so datasets from different
tools can be read by the same code. The tool's own report is kept untouched
next to it: nothing here replaces the raw files.

    {
      "schema": "wa-hls4ml-report/1",
      "backend": "vivado" | "catapult" | ...,
      "target": the target name from slurm/targets.json, or None,
      "good": True when the design has usable results (see is_good),
      "latency": {"cycles_min", "cycles_max", "interval_min", "interval_max",
                  "clock_target_ns", "clock_estimated_ns"},
      "resources": {"hls": {...}, "rtl": {...}},
    }

Values a tool does not report are None; a resource stage a tool did not run is
{}. Resource names are the tool's own vocabulary, lower-cased (lut, ff, dsp,
bram, uram for AMD parts; alm, alut, reg, dsp, ram, mlab for Altera parts; area
for ASIC flows), because an ALM and a LUT are not the same thing and must not
share a column. Altera reports also carry "fmax" (as Quartus reports it) under resources.rtl.

Standard library only, so the status tools can import it with any python3.
"""

import json

SCHEMA = "wa-hls4ml-report/1"

# QOFRSummary fields a Catapult design needs, all positive, to count as good.
CATAPULT_REQUIRED = ("total_area", "latency_cycles", "thruput_cycles")
# CSynthesisReport fields a Vivado/Vitis design needs to count as good.
VIVADO_REQUIRED = ("BestLatency", "WorstLatency", "LUT", "FF")

_LATENCY_KEYS = ("cycles_min", "cycles_max", "interval_min", "interval_max",
                 "clock_target_ns", "clock_estimated_ns")


def _num(value):
    """A report value as a number, or None. Tools write numbers as strings."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        f = float(str(value).strip())
    except ValueError:
        return None
    return int(f) if f == int(f) else f


def _positive(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0


def is_good_catapult(raw):
    """Positive area, latency and throughput in QOFRSummary."""
    q = raw.get("QOFRSummary") if isinstance(raw, dict) else None
    return isinstance(q, dict) and all(_positive(q.get(k)) for k in CATAPULT_REQUIRED)


def is_good_vivado(raw):
    """C synthesis finished: its report has latency and resource numbers."""
    c = raw.get("CSynthesisReport") if isinstance(raw, dict) else None
    return isinstance(c, dict) and all(_num(c.get(k)) is not None for k in VIVADO_REQUIRED)


def _altera_stage(raw):
    """The build an Altera report describes: the full compile if there is one."""
    if not isinstance(raw, dict):
        return {}
    for build_type in ("fpga", "report"):
        if isinstance(raw.get(build_type), dict):
            return raw[build_type]
    return {}


def is_good_altera(raw):
    """HLS finished: its resource totals are there. A design built to 'fpga'
    also needs the Quartus fit results."""
    stage = _altera_stage(raw)
    total = (stage.get("HLS") or {}).get("total") or {}
    if not all(_num(total.get(k)) is not None for k in ("alut", "reg")):
        return False
    if isinstance(raw.get("fpga"), dict):
        quartus = stage.get("Quartus") or {}
        return _num(quartus.get("alm")) is not None and _num(quartus.get("fmax")) is not None
    return True


_IS_GOOD = {"catapult": is_good_catapult, "vivado": is_good_vivado, "altera": is_good_altera}


def is_good(raw, backend):
    return _IS_GOOD[backend](raw)


def is_good_file(path, backend):
    """is_good for a report file; an unreadable or unparseable file is not good."""
    try:
        with open(path) as f:
            raw = json.load(f)
    except Exception:
        return False
    return is_good(raw, backend)


def _empty(backend, target, good):
    return {"schema": SCHEMA, "backend": backend, "target": target, "good": good,
            "latency": dict.fromkeys(_LATENCY_KEYS), "resources": {"hls": {}, "rtl": {}}}


def normalize_catapult(raw, target=None):
    out = _empty("catapult", target, is_good_catapult(raw))
    q = raw.get("QOFRSummary") or {}
    lat = out["latency"]
    lat["cycles_min"] = lat["cycles_max"] = _num(q.get("latency_cycles"))
    lat["interval_min"] = lat["interval_max"] = _num(q.get("thruput_cycles"))
    lat["clock_target_ns"] = _num((raw.get("Config") or {}).get("ClockPeriod"))
    if q.get("total_area") is not None:
        out["resources"]["hls"] = {"area": _num(q.get("total_area"))}
    util = raw.get("UtilizationReport")
    if isinstance(util, dict):          # only when the flow ran RTL synthesis
        out["resources"]["rtl"] = {str(k).lower(): _num(v) for k, v in util.items()}
    return out


def normalize_vivado(raw, target=None):
    out = _empty("vivado", target, is_good_vivado(raw))
    c = raw.get("CSynthesisReport") or {}
    lat = out["latency"]
    lat["cycles_min"] = _num(c.get("BestLatency"))
    lat["cycles_max"] = _num(c.get("WorstLatency"))
    lat["interval_min"] = _num(c.get("IntervalMin"))
    lat["interval_max"] = _num(c.get("IntervalMax"))
    lat["clock_target_ns"] = _num(c.get("TargetClockPeriod"))
    lat["clock_estimated_ns"] = _num(c.get("EstimatedClockPeriod"))
    if c:
        out["resources"]["hls"] = {"lut": _num(c.get("LUT")), "ff": _num(c.get("FF")),
                                   "dsp": _num(c.get("DSP")), "bram": _num(c.get("BRAM_18K")),
                                   "uram": _num(c.get("URAM"))}
    v = raw.get("VivadoSynthReport") or {}
    if v:
        out["resources"]["rtl"] = {"lut": _num(v.get("LUT")), "ff": _num(v.get("FF")),
                                   "dsp": _num(v.get("DSP48E")), "bram": _num(v.get("BRAM_18K")),
                                   "uram": _num(v.get("URAM"))}
    return out


def normalize_altera(raw, target=None):
    out = _empty("altera", target, is_good_altera(raw))
    stage = _altera_stage(raw)
    loop = stage.get("Loop") or {}
    lat = out["latency"]
    lat["cycles_min"] = lat["cycles_max"] = _num(loop.get("worstLatency"))
    lat["interval_min"] = lat["interval_max"] = _num(loop.get("worstII"))
    total = (stage.get("HLS") or {}).get("total") or {}
    if total:
        out["resources"]["hls"] = {k: _num(total.get(k)) for k in ("alut", "reg", "dsp", "ram", "mlab")}
    quartus = stage.get("Quartus") or {}
    if quartus:
        rtl = {k: _num(quartus.get(k)) for k in ("alm", "alut", "reg", "dsp", "ram", "mlab")}
        rtl["fmax"] = _num(quartus.get("fmax"))
        out["resources"]["rtl"] = rtl
        if rtl["fmax"]:
            lat["clock_estimated_ns"] = round(1000.0 / rtl["fmax"], 4)   # fmax is in MHz
    return out


_NORMALIZE = {"catapult": normalize_catapult, "vivado": normalize_vivado, "altera": normalize_altera}


def normalize(raw, backend, target=None):
    return _NORMALIZE[backend](raw, target)


def main(argv=None):
    """report.py BACKEND RAW.json [--target NAME]: print the normalized report."""
    import argparse
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("backend", choices=sorted(_NORMALIZE))
    ap.add_argument("raw")
    ap.add_argument("--target", default=None)
    args = ap.parse_args(argv)
    with open(args.raw) as f:
        print(json.dumps(normalize(json.load(f), args.backend, args.target), indent=2))


if __name__ == "__main__":
    main()
