"""wa_search/report.py: one report shape, and the 'good design' rule per backend."""

import json

import pytest

from wa_search import report

CATAPULT = {"Config": {"ClockPeriod": 5},
            "QOFRSummary": {"total_area": 101426.0, "latency_cycles": 169, "thruput_cycles": 64}}
# hls4ml's Vivado report holds its numbers as strings.
VIVADO = {"CSynthesisReport": {"TargetClockPeriod": "5.00", "EstimatedClockPeriod": "4.351",
                               "BestLatency": "3", "WorstLatency": "3", "IntervalMin": "1",
                               "IntervalMax": "1", "BRAM_18K": "0", "DSP": "12", "FF": "1054",
                               "LUT": "5403", "URAM": "0"},
          "VivadoSynthReport": {"LUT": "4011", "FF": "987", "BRAM_18K": "0", "DSP48E": "12", "URAM": "0"}}


def test_catapult_good_needs_positive_qor():
    assert report.is_good(CATAPULT, "catapult")
    for bad in ({}, {"QOFRSummary": None}, {"QOFRSummary": {"total_area": 1.0}},
                {"QOFRSummary": dict(CATAPULT["QOFRSummary"], latency_cycles=0)},
                {"QOFRSummary": dict(CATAPULT["QOFRSummary"], total_area=True)}):
        assert not report.is_good(bad, "catapult")


def test_vivado_good_needs_c_synthesis_numbers():
    assert report.is_good(VIVADO, "vivado")
    assert report.is_good({"CSynthesisReport": VIVADO["CSynthesisReport"]}, "vivado")
    assert not report.is_good({}, "vivado")
    assert not report.is_good({"CSynthesisReport": {}}, "vivado")


def test_is_good_file_treats_unreadable_as_not_good(tmp_path):
    good = tmp_path / "a.json"
    good.write_text(json.dumps(CATAPULT))
    broken = tmp_path / "b.json"
    broken.write_text("{not json")
    assert report.is_good_file(str(good), "catapult")
    assert not report.is_good_file(str(broken), "catapult")
    assert not report.is_good_file(str(tmp_path / "missing.json"), "catapult")


def test_normalized_reports_share_a_shape():
    c = report.normalize(CATAPULT, "catapult", target="nangate45")
    v = report.normalize(VIVADO, "vivado", target="xcu250")
    assert c.keys() == v.keys() and c["latency"].keys() == v["latency"].keys()
    assert c["schema"] == v["schema"] == report.SCHEMA
    assert c["good"] and v["good"]


def test_catapult_values():
    c = report.normalize(CATAPULT, "catapult", target="nangate45")
    assert c["latency"]["cycles_max"] == 169 and c["latency"]["interval_min"] == 64
    assert c["latency"]["clock_target_ns"] == 5
    assert c["resources"] == {"hls": {"area": 101426}, "rtl": {}}


def test_vivado_values_become_numbers():
    v = report.normalize(VIVADO, "vivado")
    assert v["latency"]["clock_estimated_ns"] == pytest.approx(4.351)
    assert v["resources"]["hls"]["lut"] == 5403
    assert v["resources"]["rtl"] == {"lut": 4011, "ff": 987, "dsp": 12, "bram": 0, "uram": 0}


def test_failed_design_normalizes_without_error():
    for backend in ("catapult", "vivado"):
        out = report.normalize({}, backend)
        assert out["good"] is False and out["resources"] == {"hls": {}, "rtl": {}}
        assert set(out["latency"].values()) == {None}
