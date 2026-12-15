"""Targets, the backend registry and the catalog agree with each other."""

import pytest

from slurm import targets
from slurm.sweeplib.sweep_spec import TECHS, load_catalog
from slurm import site_config
from wa_search import backends


def test_every_target_names_a_known_backend():
    for name in targets.names():
        assert targets.get(name)["backend"] in backends.names()
        assert targets.get(name)["kind"] in ("asic", "fpga")


def test_every_catalog_row_names_a_target():
    for group, spec in load_catalog(site_config.CATALOG).items():
        assert spec.tech in targets.names(), group


def test_every_catapult_target_has_an_archive_folder():
    assert set(targets.names(backend="catapult")) == set(site_config.TECH_MAP)


def test_catapult_flow_overrides():
    assert TECHS["nangate45"] == {"asiclibs": "nangate-45nm_beh", "startup": ""}
    assert TECHS["gf22"]["startup"].endswith("libsetup.tcl")
    assert targets.flow_overrides("gf22", startup="/x.tcl")["startup"] == "/x.tcl"


def test_unknown_names_fail_clearly():
    with pytest.raises(KeyError, match="unknown target"):
        targets.get("nope")
    with pytest.raises(KeyError, match="unknown backend"):
        backends.get_backend("nope")


def test_backends_load_without_the_tool_stack():
    cat, viv = backends.get_backend("catapult"), backends.for_target("xcu250")
    assert (cat.name, cat.licensed) == ("catapult", True)
    assert (viv.name, viv.licensed) == ("vivado", False)
    assert cat.is_good({"QOFRSummary": {"total_area": 1.0, "latency_cycles": 2, "thruput_cycles": 1}})
    assert not viv.is_good(None)
    assert viv.normalize(None, "xcu250")["good"] is False
