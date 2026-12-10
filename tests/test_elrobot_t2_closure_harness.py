# SPDX-License-Identifier: Apache-2.0
"""The closure harness (tests/elrobot_t2_closure_harness.py) runs the draft's loop closures on strict fakes with the real ports and loop.

Why: the closures that the tick loop first calls exist only inside main() of episode_t2.py, so no unit test reached them with simulator-shaped
values (the slot 2 stop at 1521 was one of them). The harness takes them by their syntax tree and runs them; these checks keep that true:
the first two ticks run with no stop, the probe and the step readings are called for every physics step, and no read the loop absorbs is named
(an absorbed error would hide a defect in the record). The full planned episode is run by the module's own command (`python ... all`), not here.
"""

import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import elrobot_t2_closure_harness as H  # noqa: E402

try:  # threadpoolctl is not in the requirements file; without it the fixture does nothing and the check below skips, with its reason
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:
    threadpool_info = threadpool_limits = None


@pytest.fixture(scope="module", autouse=True)
def _one_blas_and_openmp_thread():
    """Keeps the BLAS and OpenMP pools at one thread while this module runs. This also holds when numpy was imported before this file (the
    environment variables set in the harness act only on a first import, so they do not reach the full suite). Without threadpoolctl it does nothing."""
    if threadpool_limits is None:
        yield
        return
    with threadpool_limits(limits=1):
        yield


def test_the_blas_and_openmp_pools_are_one_thread_while_this_module_runs():
    if threadpool_info is None:
        pytest.skip("threadpoolctl is not installed here: this module does not cap the BLAS and OpenMP pools")
    pools = [pool for pool in threadpool_info() if pool["internal_api"] in ("openblas", "openmp", "mkl")]
    assert pools, "threadpoolctl found no BLAS or OpenMP pool to cap"
    assert all(pool["num_threads"] == 1 for pool in pools), [(pool["internal_api"], pool["num_threads"]) for pool in pools]


def test_the_first_two_ticks_run_on_the_fakes_with_the_probe_and_the_readings_for_every_step():
    r = H.run(ticks=2)
    assert r.ticks == 2 and len(r.steps) == 24 and r.stopped is None and r.ended_by is None
    assert len(r.probes) == 24 and len(r.step_readings) == 24
    assert r.record_errors == {} and r.step_read_errors == 0


def test_the_closures_are_taken_from_the_draft_as_written():
    closures = H.main_closures()
    assert set(closures) == set(H.CLOSURES)
    assert all(fn.col_offset == 4 for fn in closures.values())  # one level inside main(), not at module level


def test_the_tail_after_the_loop_runs_to_the_end_and_names_only_the_draft_gaps(tmp_path):
    """The draft's own statements from the O coupling block to the end of main() (the readings, the finish, the notes) on the fakes: they run to
    the end, and the only absorbed errors are the three the draft names itself as not written in T2 (bolster path, cut face picture, the force
    balance). Any other absorbed error is a fake to model or a draft read to check (the record would hide it otherwise)."""
    import json as _json
    g = H.run_tail(tmp_path)
    assert "ticks_result" in g and g["ticks_result"].ticks == 158
    out = tmp_path / "H"
    notes = _json.loads((out / "run_notes.json").read_text(encoding="utf-8"))
    assert set(notes["kept_poses"]) == {"after the first physics step", "before the camera guard", "after the start settle"}
    assert notes["g1_errors"] == {}
    episode = _json.loads((out / "episode.json").read_text(encoding="utf-8"))
    assert set(episode["record_errors"]) == {"bolster_path", "cut_face_view", "force_balance_residual_N"}


def _source_with(old, new):
    """The draft's text with one replacement (a mutant of the draft), for the positive controls."""
    text = (TESTS.parent / "scripts" / "elrobot" / "twoarm" / "episode_t2.py").read_text(encoding="utf-8")
    assert text.count(old) == 1, (text.count(old), old[:70])
    return text.replace(old, new)


def test_the_harness_fails_a_draft_whose_coupler_is_never_started(tmp_path):
    """Positive control for the slot 2 failure: without start() the callback is never subscribed, the physics step records nothing, and the
    physics port refuses the step (t2_physics_step.py 85), as the simulator did at step 1."""
    source = _source_with("    coupler.start()\n", "")
    with pytest.raises(Exception, match="appended nothing"):
        H.run_tail(tmp_path, source=source)


def test_the_harness_refuses_a_draft_that_passes_the_root_link_object_as_the_knife_body(tmp_path):
    """Positive control for the second defect: the root link object is not a prim path; the build's guard refuses it before the solver."""
    source = _source_with("build_run_solver(plan_kitchen, knife.root_link.prim_path, DEVICE,", "build_run_solver(plan_kitchen, knife.root_link, DEVICE,")
    with pytest.raises(TypeError, match="prim path"):
        H.run_tail(tmp_path, source=source)


def test_the_fixed_draft_prints_the_subscription_and_the_first_tick_record_count(tmp_path, capsys):
    """The markers the next run is read by: the subscription count after start() (two), and the coupler's record count after the first tick (12)."""
    H.run_tail(tmp_path)
    out = capsys.readouterr().out
    assert "t2-phase: coupler started (subscriptions=2)" in out
    assert "t2-notes: coupler records after first tick = 12" in out
