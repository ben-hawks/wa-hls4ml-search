"""slurm/plan.py: licenses are used in full, and no scheduler limit is exceeded."""

import pytest

from slurm import plan


def test_slots_per_node_takes_the_tighter_of_cores_and_memory():
    assert plan.slots_per_node(96, 488, 4, 32) == (15, "memory")
    assert plan.slots_per_node(96, 488, 8, 16) == (12, "cores")


def test_one_node_per_job_when_jobs_are_not_limited():
    p = plan.pack(designs=20000, slots_per_node=16, seats=500)
    assert p["slots"] == 500 and p["unused_seats"] == 0 and p["limited_by"] is None
    assert len(p["jobs"]) == 32 and all(j["nodes"] == 1 for j in p["jobs"])


def test_job_limit_gives_multi_node_jobs_that_still_use_every_seat():
    p = plan.pack(designs=20000, slots_per_node=15, seats=500, max_jobs=10, reserve_jobs=1)
    assert len(p["jobs"]) == 9
    assert p["slots"] == 500 and p["unused_seats"] == 0
    assert all(j["slots"] <= j["nodes"] * 15 for j in p["jobs"])


@pytest.mark.parametrize("seats,per_node,max_jobs,max_nodes,per_job", [
    (500, 15, 10, None, None), (500, 15, 8, None, 2), (512, 7, 3, 40, None),
    (5, 100, 1, 32, None), (500, 16, None, 20, None), (1000, 24, 50, 64, 4),
])
def test_never_exceeds_seats_jobs_or_nodes(seats, per_node, max_jobs, max_nodes, per_job):
    p = plan.pack(designs=10 ** 6, slots_per_node=per_node, seats=seats, max_jobs=max_jobs,
                  max_nodes=max_nodes, max_nodes_per_job=per_job)
    assert p["slots"] == sum(j["slots"] for j in p["jobs"]) <= seats
    assert p["unused_seats"] == seats - p["slots"]
    assert max_jobs is None or len(p["jobs"]) <= max_jobs
    assert max_nodes is None or p["nodes"] <= max_nodes
    assert per_job is None or all(j["nodes"] <= per_job for j in p["jobs"])
    assert all(1 <= j["slots"] <= j["nodes"] * per_node for j in p["jobs"])
    # Seats are left idle only when a limit says so.
    assert (p["slots"] == seats) == (p["limited_by"] is None)


def test_limits_are_named_when_they_cost_slots():
    assert plan.pack(10 ** 5, 15, seats=500, max_nodes=32)["limited_by"] == "max_nodes"
    p = plan.pack(10 ** 5, 15, seats=500, max_jobs=8, max_nodes_per_job=2)
    assert p["limited_by"] == "max_jobs" and p["slots"] == 240


def test_few_designs_ask_for_few_slots():
    p = plan.pack(designs=20, slots_per_node=15, seats=500)
    assert p["slots"] == 20 and p["nodes"] == 2 and p["limited_by"] is None


def test_unlicensed_backend_is_bounded_by_designs_and_nodes():
    p = plan.pack(designs=1000, slots_per_node=10, seats=None, max_nodes=8)
    assert p["slots"] == 80 and p["unused_seats"] == 0


def test_errors():
    assert plan.pack(0, 10, seats=5)["jobs"] == []
    with pytest.raises(ValueError):
        plan.pack(10, 0, seats=5)
    with pytest.raises(ValueError):
        plan.pack(10, 10, seats=5, max_jobs=1, reserve_jobs=1)
