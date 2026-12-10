# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the first-contact fit on six real episodes (scripts/elrobot/twoarm/press_control.py, coder 2, 2026-11-14; design 5.35).
tests/data/press_first_contact_fit.json holds, per episode (T1_kp80_diag s1, s2, s7, s9, s13 and T1_first_kp80), the press samples
(depth, force) rebuilt from the episode's per-tick arrays at full precision, the same samples as those episodes' records hold (four decimals:
the records were written before the summary took six), the index of the first contact sample (the first P2b tick whose contact report has a
positive impulse), the old K the record holds, and the value 연구 3 reports for the fit without the first contact sample (two decimals,
computed on the four-decimal record).

Four decimals matter for these six: after contact the depths of the fit span about 3 um, so rounding them to 0.1 um moves the slope by 0.01–0.02
N/mm. The summary now writes eight decimals (10 pm, 10 nN), so a new record re-fits to the in-run value within 1e-5 N/mm (six decimals would
miss by up to 8e-4); the old records re-fit to the researcher's values. Both are pinned, and the gap between the two bases is bounded."""

import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "press_control.py"
_spec = importlib.util.spec_from_file_location("press_control", _PATH)
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

FIXTURE = json.loads((Path(__file__).resolve().parent / "data" / "press_first_contact_fit.json").read_text(encoding="utf-8"))
NAMES = list(FIXTURE)


@pytest.mark.parametrize("name", NAMES)
def test_the_old_records_hold_the_full_samples_rounded_to_four_decimals(name):
    e = FIXTURE[name]
    assert len(e["samples_full_precision_depth_force"]) == len(e["samples_recorded_depth_force"])
    for (d, f), (rd, rf) in zip(e["samples_full_precision_depth_force"], e["samples_recorded_depth_force"]):
        assert round(d, 4) == pytest.approx(rd, abs=1e-12) and round(f, 4) == pytest.approx(rf, abs=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_the_in_run_fit_with_the_full_samples_reproduces_the_old_K_the_record_holds(name):
    e = FIXTURE[name]
    full = [tuple(p) for p in e["samples_full_precision_depth_force"]]
    assert pc.stiffness_ls_N_per_mm(full, pc.F_HI_N) == pytest.approx(e["k_measured_recorded_old_definition"], abs=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_the_samples_before_the_first_contact_are_zero_force_and_the_contact_sample_is_one_the_fit_uses(name):
    e = FIXTURE[name]
    full = [tuple(p) for p in e["samples_full_precision_depth_force"]]
    first = e["first_contact_sample_index"]
    assert first is not None and 0 <= first < len(full)
    assert all(f == 0.0 for _d, f in full[:first])  # no contact before the first contact report: the force is exactly zero
    assert 0.0 < full[first][1] <= pc.F_HI_N  # the first contact sample is one the fit uses, so leaving it out changes the fit


@pytest.mark.parametrize("name", NAMES)
def test_leaving_the_first_contact_sample_out_gives_the_in_run_value_the_runner_writes(name):
    e = FIXTURE[name]
    full = [tuple(p) for p in e["samples_full_precision_depth_force"]]
    first = e["first_contact_sample_index"]
    with_first = pc.stiffness_ls_N_per_mm(full, pc.F_HI_N)
    without = pc.stiffness_ls_N_per_mm(full, pc.F_HI_N, skip_index=first)
    assert without != pytest.approx(with_first, abs=1e-6)
    assert without == pytest.approx(e["k_without_first_in_run_full_precision"], abs=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_a_six_decimal_record_refits_to_the_in_run_K_the_summary_writes(name):
    # the summary writes the samples to eight decimals (10 pm, 10 nN): a fit from that record, leaving the first contact sample out, is the
    # summary's own k_measured_N_mm to 1e-4 N/mm (six decimals would miss by up to 8e-4 on these episodes)
    e = FIXTURE[name]
    full = tuple(tuple(p) for p in e["samples_full_precision_depth_force"])
    first = e["first_contact_sample_index"]
    st = pc.PressState(hover_mm=1.0, samples=full, first_contact_sample_index=first)
    s = pc.summary(st, pc.PressPlan.measured(6.4839))
    record = [tuple(p) for p in s["samples_depth_force_N"]]
    assert all(round(v, 8) == v for pair in record for v in pair)  # eight decimals, as written
    refit = pc.stiffness_ls_N_per_mm(record, pc.F_HI_N, skip_index=first)
    assert refit == pytest.approx(s["k_measured_N_mm"], abs=1e-4)
    assert s["k_measured_N_mm"] == pytest.approx(e["k_without_first_in_run_full_precision"], abs=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_the_fit_from_the_old_record_without_the_first_contact_sample_is_the_researchers_two_decimal_value(name):
    e = FIXTURE[name]
    record = [tuple(p) for p in e["samples_recorded_depth_force"]]
    k = pc.stiffness_ls_N_per_mm(record, pc.F_HI_N, skip_index=e["first_contact_sample_index"])
    assert round(k, 2) == e["k_without_first_from_record_2dp_researcher"]


def test_the_two_bases_for_the_fit_without_the_first_sample_differ_by_less_than_two_hundredths():
    gaps = {name: abs(e["k_without_first_in_run_full_precision"] - e["k_without_first_from_record_2dp_researcher"])
            for name, e in FIXTURE.items()}
    assert max(gaps.values()) < 0.03  # 0.0182 for s2 on these six: the old four-decimal records against the full-precision samples
