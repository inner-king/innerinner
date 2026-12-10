# SPDX-License-Identifier: Apache-2.0
"""The optional record keys and arrays the loop's facts can add (record-only): ``q16_step`` (the joints after each physics step), and
``coupling_blown_first`` and ``solver_warnings`` (episode.json).

Each one is written only when its source is given, and leaving it out changes no other key. Each has a good pair with the number it should
give, and each deliberately broken copy (a length, a key name, a type) is refused with a message that names it.
"""

import dataclasses
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

TWOARM = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm"
TESTS = Path(__file__).resolve().parent
SCHEMA_COPY = TESTS / "fixtures" / "t2_schema" / "T2_RECORD_SCHEMA_ko.md"
sys.path.insert(0, str(TWOARM))
sys.path.insert(0, str(TESTS))
import t2_record as R  # noqa: E402
import t2_run_state as RS  # noqa: E402
from t2_synthetic_run import N, synthetic  # noqa: E402


def build(**changes):
    return R.build_episode_record(synthetic(**changes))


def _schema_section(number):
    """The text of one numbered section of the schema snapshot (from its heading to the next heading of the same level)."""
    text = SCHEMA_COPY.read_text(encoding="utf-8")
    start = text.index(f"### {number} ")
    end = text.index("\n### ", start + 1) if "\n### " in text[start + 1:] else len(text)
    return text[start:end]


# -- q16_step: the joints after each physics step ------------------------------------------------------------------


def _joints():
    return np.arange(N * 16, dtype=float).reshape(N, 16) * 1e-3


def test_q16_step_is_written_as_the_given_float_array_of_n_by_16():
    q = _joints()
    ep, arr = build(q16_step=q)
    assert arr["q16_step"].shape == (N, 16) and arr["q16_step"].dtype == np.float64
    assert np.array_equal(arr["q16_step"], q)
    assert "q16_step" not in ep  # an array of the npz, not a key of the json


def test_q16_step_is_left_out_when_the_loop_did_not_read_the_joints():
    ep, arr = build()
    assert "q16_step" not in arr


def test_a_nan_step_of_q16_step_is_kept_as_nan_and_is_not_a_zero():
    q = _joints()
    q[5] = np.nan
    _, arr = build(q16_step=q)
    assert np.isnan(arr["q16_step"][5]).all() and np.isfinite(arr["q16_step"][4]).all()


def test_q16_step_with_the_wrong_number_of_steps_is_refused_and_named():
    with pytest.raises(RS.RunStateError, match=re.escape(f"q16_step has {N - 1} steps, the run has {N}")):
        build(q16_step=np.zeros((N - 1, 16)))


def test_q16_step_with_the_wrong_number_of_joints_is_refused_and_named():
    with pytest.raises(RS.RunStateError, match=re.escape("q16_step has trailing shape (15,): expected (16,)")):
        build(q16_step=np.zeros((N, 15)))


def test_q16_step_as_one_dimension_is_refused_and_named():
    with pytest.raises(RS.RunStateError, match="q16_step has shape"):
        build(q16_step=np.zeros(N * 16))


def test_adding_q16_step_changes_only_the_one_array():
    ep0, arr0 = build()
    ep1, arr1 = build(q16_step=_joints())
    assert json.dumps(ep0, sort_keys=True) == json.dumps(ep1, sort_keys=True)  # no json key moves
    assert set(arr1) - set(arr0) == {"q16_step"} and set(arr0) - set(arr1) == set()
    for name in arr0:  # numbers compare with NaN equal to NaN; the phase names are strings and compare as they are
        equal_nan = arr0[name].dtype.kind not in "US"
        assert np.array_equal(arr0[name], arr1[name], equal_nan=equal_nan), name


def test_the_schema_names_q16_step_as_an_optional_per_step_array_of_the_run():
    field = {f.name: f for f in dataclasses.fields(RS.RunState)}["q16_step"]
    assert field.metadata["kind"] == "opt" and field.metadata["axis"] == "step" and field.metadata["shape"] == (16,)
    assert "`q16_step`" in _schema_section("7.2")


# -- coupling_blown_first and solver_warnings (episode.json): written when given, left out when not --------------------

BLOWN = {"step": 37, "solver_t": 0.3125, "reason": "wall_band"}


def blown(**changes):
    """A run whose coupling blew at BLOWN's step (the blown flag and its reason go with the first blow, as the coupling writes them)."""
    first = dict(BLOWN, **changes)
    return build(coupling_blown=True, blown_reasons=["wall_band"], coupling_blown_first=first)


def test_coupling_blown_first_is_written_as_the_step_the_solver_time_and_the_reason():
    ep, _ = blown()
    assert ep["coupling_blown_first"] == {"step": 37, "solver_t": 0.3125, "reason": "wall_band"}
    assert type(ep["coupling_blown_first"]["step"]) is int and type(ep["coupling_blown_first"]["solver_t"]) is float
    json.dumps(ep, allow_nan=False)


def test_coupling_blown_first_is_left_out_when_the_coupling_never_blew():
    ep, _ = build()
    assert "coupling_blown_first" not in ep


def test_a_first_blow_with_an_unblown_coupling_is_refused():
    with pytest.raises(RS.RunStateError, match="coupling is not blown"):
        build(coupling_blown_first=dict(BLOWN))  # coupling_blown stays False


def test_a_first_blow_with_a_wrong_key_name_is_refused_and_names_the_keys():
    with pytest.raises(RS.RunStateError, match="must have exactly the keys reason, solver_t, step"):
        build(coupling_blown=True, blown_reasons=["wall_band"],
              coupling_blown_first={"step": 37, "solver_time": 0.3125, "reason": "wall_band"})


def test_a_first_blow_with_a_missing_key_is_refused():
    with pytest.raises(RS.RunStateError, match="exactly the keys"):
        build(coupling_blown=True, blown_reasons=["wall_band"], coupling_blown_first={"step": 37, "solver_t": 0.3125})


@pytest.mark.parametrize("step", [37.0, -1, N + 1, True])
def test_a_first_blow_step_must_be_a_whole_step_in_range(step):
    with pytest.raises(RS.RunStateError, match="step counter"):
        blown(step=step)


def test_a_first_blow_time_must_be_finite_and_its_reason_text():
    with pytest.raises(RS.RunStateError, match="finite time"):
        blown(solver_t=float("nan"))
    with pytest.raises(RS.RunStateError, match="non-empty str"):
        blown(reason="")


def test_a_first_blow_before_any_step_is_step_zero():
    ep, _ = blown(step=0)
    assert ep["coupling_blown_first"]["step"] == 0


def test_solver_warnings_are_written_as_the_list_and_an_empty_list_keeps_its_key():
    ep, _ = build(solver_warnings=["particles outside the box", "dt clipped"])
    assert ep["solver_warnings"] == ["particles outside the box", "dt clipped"]
    ep, _ = build(solver_warnings=[])
    assert ep["solver_warnings"] == []  # a run with no warning: the key stays, empty
    ep, _ = build()
    assert "solver_warnings" not in ep


def test_a_solver_warning_that_is_not_text_is_refused():
    with pytest.raises(RS.RunStateError, match="list of str"):
        build(solver_warnings=["ok", 3])


def test_the_judge_facts_do_not_change_when_the_optional_keys_are_added():
    """Record-only: the facts the V1 judge reads from the record are the same with and without the keys."""
    ep0, _ = build(coupling_blown=True, blown_reasons=["wall_band"])
    ep1, _ = build(coupling_blown=True, blown_reasons=["wall_band"], coupling_blown_first=dict(BLOWN), solver_warnings=["dt clipped"])
    f0, f1 = R.facts_from_record(ep0), R.facts_from_record(ep1)
    assert json.dumps(f0, sort_keys=True, default=str) == json.dumps(f1, sort_keys=True, default=str)


def test_adding_the_optional_keys_changes_only_their_own_keys():
    ep0, arr0 = build(coupling_blown=True, blown_reasons=["wall_band"])
    ep1, arr1 = build(coupling_blown=True, blown_reasons=["wall_band"], coupling_blown_first=dict(BLOWN), solver_warnings=["dt clipped"])
    assert set(ep1) - set(ep0) == {"coupling_blown_first", "solver_warnings"}
    assert all(ep0[k] == ep1[k] for k in ep0)
    assert set(arr0) == set(arr1)


def test_the_schema_names_both_keys_as_optional_additions_with_their_kinds():
    section = _schema_section("7.1")
    assert "`coupling_blown_first`" in section and "`solver_warnings`" in section
    fields = {f.name: f for f in dataclasses.fields(RS.RunState)}
    assert fields["coupling_blown_first"].metadata["kind"] == "opt" and fields["coupling_blown_first"].metadata["dtype"] == "dict"
    assert fields["solver_warnings"].metadata["kind"] == "opt" and fields["solver_warnings"].metadata["dtype"] == "list"


def test_a_numpy_bool_blown_coupling_is_a_blown_coupling():
    """The coupling's flag may be a numpy bool (the field's check takes it): a np.True_ with a first blow is written, not refused."""
    ep, _ = build(coupling_blown=np.True_, blown_reasons=["wall_band"], coupling_blown_first=dict(BLOWN))
    assert ep["coupling_blown_first"] == {"step": 37, "solver_t": 0.3125, "reason": "wall_band"}
    assert ep["sim_blown"] is True
    json.dumps(ep, allow_nan=False)


def test_a_numpy_bool_unblown_coupling_still_refuses_a_first_blow():
    with pytest.raises(RS.RunStateError, match="coupling is not blown"):
        build(coupling_blown=np.False_, coupling_blown_first=dict(BLOWN))


# -- 11판 3h: the principal-axis thickness (judged), its angle to e_v (record only) and the block's height (judged) ---------------------

PCA_KEYS = ("small_piece_pca_thickness_mm", "small_piece_pca_axis_vs_ev_deg", "block_height_mm")


def test_the_three_11pan_3h_keys_are_written_as_floats_when_given():
    ep, _ = build(small_piece_pca_thickness_mm=22.96909060995584, small_piece_pca_axis_vs_ev_deg=88.89, block_height_mm=30.0)
    assert ep["small_piece_pca_thickness_mm"] == pytest.approx(22.96909060995584, rel=1e-12)
    assert ep["small_piece_pca_axis_vs_ev_deg"] == pytest.approx(88.89)
    assert isinstance(ep["block_height_mm"], float) and ep["block_height_mm"] == 30.0
    json.dumps(ep, allow_nan=False)


def test_the_three_keys_are_left_out_when_not_given_and_a_nan_is_not_written():
    ep, _ = build()
    assert not (set(PCA_KEYS) & set(ep))
    ep, _ = build(small_piece_pca_thickness_mm=float("nan"), block_height_mm=float("nan"))
    assert not (set(PCA_KEYS) & set(ep))


def test_adding_the_three_keys_changes_only_their_own_keys():
    base, _ = build()
    more, _ = build(small_piece_pca_thickness_mm=22.97, small_piece_pca_axis_vs_ev_deg=88.9, block_height_mm=30.0)
    assert {k for k in set(base) | set(more) if base.get(k) != more.get(k)} == set(PCA_KEYS)


def test_the_schema_names_the_three_keys_as_optional_floats_on_the_json_side():
    section = _schema_section("7.1")
    for name in PCA_KEYS:
        assert f"`{name}`" in section, name
    fields = {f.name: f for f in dataclasses.fields(RS.RunState)}
    for name in PCA_KEYS:
        assert fields[name].metadata["kind"] == "opt" and fields[name].metadata["dtype"] == "float", name


def test_a_string_for_a_11pan_3h_key_is_refused_and_named():
    with pytest.raises(RS.RunStateError, match="block_height_mm"):
        build(block_height_mm="30")
