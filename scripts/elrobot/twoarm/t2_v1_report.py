# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The V1 report: the verdict of two finished episodes (0.075 and 0.030 m/s), read on the CPU after the run (coder 1, 2026-11-15).

The run cannot judge the force itself: the reference is a run on the V1 cut plane (force prereg 4.3, §2b), made after the run. So this script
takes the two episode records (episode.json and episode.npz each), the two reference files with their pinned sha256 (given on the command
line or in a pins file), and prints the verdict of t2_v1_judge.v1_verdict as a table and as JSON. The expected steps are read from the plan
file (the V1 rows at each speed, times 12), never from the record.

What it prints, in this order: the record-only values (not decisive); each episode's item table (26 rows in ACCEPTANCE's order); the pair
verdict; the out-of-scope rows that are FAIL or UNCHECKED; the thin margins (the coordinator's list, 8 lines in ACCEPTANCE 21절's order); the
particle probe's time; the record's read errors; and the cut plane against each reference's plane (with the command that makes the reference
on this plane, when they differ).

A reference whose sha256 is not the pinned one is an error (exit status 2), not INCONCLUSIVE.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

import elrobot_kin
import t2_knife_path as KP
import t2_layout as L
import t2_v1_judge as J

CORNER = 64
VARIANT = "top"
STEPS_PER_TICK = 12
SPEEDS = (0.075, 0.03)
#: The research 2 script that makes a reference on a given plane (the coordinator's; its md5 and the --plane-y argument it takes).
RESEARCH2_SCRIPT_MD5 = "8446bde9c42f2d374cd52dfff504f038"
RESEARCH2_SCRIPT_PLACEHOLDER = "<연구 2 재실행 스크립트 경로>"
ACCEPTANCE = "ACCEPTANCE_T2_layout_ko.md 21절 398행 (78b33f2c008c)"

#: The out-of-scope banner (the coordinator's decision): what V1 never looks at at run time. Text only; it decides nothing.
OUT_OF_SCOPE_BANNER = ("  범위 밖(런타임에 안 봄): 5a, 5e와 카메라 가드는 카메라 마운트, 보드 · LED, 렌즈를 포함하지 않는다. "
                       "A8(왼 마운트 ↔ 칼날, 계획 여유 0.911 mm; 계획값 10.911 mm, 임계 10 mm)은 V1에서 런타임 검사가 없다.")
#: The thin margins, in the coordinator's order (ACCEPTANCE 21절: the first seven, then 6c). Each: the id, its label, the planned value, the
#: threshold, the direction (>= a lower limit, <= an upper limit), whether the verdict judges it or it is record-only, and the record's
#: measured value (a dotted key path into the episode record, or None when V1 has no measurement for it, with the reason beside it).
#: ``comparable``: True when the record's value is the same quantity as the line's (A5, 6c, A6); False when it is a superset's minimum over all
#: parts (A3, A10, A8): such a value is printed beside the line but never compared with its threshold (a superset's minimum below the
#: limit does not say the named pair is over it).
THIN_MARGINS = (
    {"id": "A3", "label": "A3 칼 ↔ 두부 (R4a)", "planned": 3.063, "threshold": 3.0, "direction": ">=", "kind": "기록 전용",
     "comparable": False, "source": "visual_penetration.particle_min_mm", "note": "입자 탐침의 부품 최솟값(칼 부품만 따로 적는 키 없음)"},
    {"id": "A10", "label": "A10 칼 ↔ 두부 상자 밖 (R4b)", "planned": 0.196, "threshold": 0.0, "direction": ">=", "kind": "기록 전용",
     "comparable": False, "source": "visual_penetration.particle_min_mm", "note": "같은 입자 탐침 값"},
    {"id": "A4", "label": "A4 판 테두리 −v", "planned": 12.58, "threshold": 12.0, "direction": ">=", "kind": "기록 전용",
     "comparable": None, "source": None, "note": "V1에 실행 대응 없음(판 없음)"},
    {"id": "A7", "label": "A7 왼 카메라 K1 LOW 1", "planned": 20.593, "threshold": 20.0, "direction": ">=", "kind": "기록 전용",
     "comparable": None, "source": None, "note": "기록에 대응값 없음(틱별 카메라 간격 키 없음)"},
    {"id": "A8", "label": "A8 왼 마운트 ↔ 칼날", "planned": 10.911, "threshold": 10.0, "direction": ">=", "kind": "기록 전용",
     "comparable": False, "source": "visual_penetration.shell_min_mm",
     "note": "팔 셸의 최솟값, 마운트 몸체 미포함(이 쌍만의 값 키 없음); V1 런타임 대응 없음(마운트 몸체 미포함)"},
    {"id": "A5", "label": "A5 두 팔 정확 간격", "planned": 10.924, "threshold": 10.0, "direction": ">=", "kind": "판정",
     "comparable": True, "source": "two_arm_gap.min_mm", "note": "두 팔 간격 최솟값(5a)"},
    {"id": "A6", "label": "A6 받침 ↔ 평평한 도마", "planned": 12.287, "threshold": 10.0, "direction": ">=", "kind": "기록 전용",
     "comparable": True, "source": "board.bolster_handle_clearance_mm", "note": "받침 · 손잡이 ↔ 도마 충돌체 최소 거리(운동학)"},
    {"id": "6c", "label": "6c F 아래 충돌체 대 MPM 평면", "planned": -0.236, "threshold": 0.0, "direction": "<=", "kind": "판정",
     "comparable": True, "source": "board.collider_above_plane_under_path_max_mm", "note": "라이브 자세의 충돌체 윗면 최댓값(6c)"},
)

#: The record-only values the report prints first, under "판정에 안 쓰는 값" (none of them is read by a verdict).
RECORD_ONLY = (
    ("board.collider_above_plane_under_live_path_max_mm", "판정 6c와 같은 양, F를 기록된 칼 자세로(기록 전용; 판정 6c는 읽지 않음)"),
    ("board.highest_point_mm", "AABB 윗면 − 평면(mm; 양수는 평면 위)"),
    ("board.footprint_gap_mm", "두부 발자국 아래 평면 − 충돌체 윗면 {min, median, max}(mm)"),
    ("board.path_gap_mm", "칼 지나가는 자리 F 아래 평면 − 충돌체 윗면 {min, median, max}(mm)"),
    ("board.visible_footprint_gap_mm", "보이는 메시, 두부 발자국 아래 {min, median, max}(mm)"),
    ("board.visible_path_gap_mm", "보이는 메시, F 아래 {min, median, max}(mm)"),
    ("board.bolster_handle_clearance_mm", "받침 · 손잡이 ↔ 도마 충돌체 최소 거리(mm)"),
    ("board.bolster_handle_plan_mm", "계획 값(mm)"),
    ("bolster.r3b_min_mm", "받침 간극의 R3b 창 최솟값(mm)"),
    ("bolster.unmeasured_steps", "받침 간극을 읽지 못한 스텝 수"),
    ("cut_plane_plan_solver_y_m", "계획 첫 R3b 자세의 평면 y(m)"),
    ("cut_plane_angle_deg", "begin_cut의 칼 날 축 각(도)"),
    ("cut_plane_from_plus_v_mm", "같은 평면, plus-v 가장자리에서(mm)"),
    ("mpm_step_ms", "MPM 스텝 시간(mean은 6a, median · p90은 기록)"),
    ("finish_timing_s", "finish 시간(초): board_geometry(도마 기하), readings_and_record(읽기와 기록 전체); 첫 실행 뒤 확인"),
)

#: The 6c pair: the judged collider value and its record-only twin on the live knife path. The report prints one difference line beside the 6c
#: margin; the verdict reads the judged key only.
JUDGED_6C_KEY = "board.collider_above_plane_under_path_max_mm"
LIVE_6C_KEY = "board.collider_above_plane_under_live_path_max_mm"


def live_minus_judged(ep):
    """live − judged (mm) for one record, or None when either value is missing or not a number."""
    live, judged = _dig(ep, LIVE_6C_KEY), _dig(ep, JUDGED_6C_KEY)
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (live, judged))
    return float(live) - float(judged) if numeric else None


#: The probe's timing keys the report prints.
PROBE_KEYS = ("vis_particle_probe_median_ms", "vis_particle_probe_max_ms", "vis_particle_probe_steps", "vis_particle_probe_rebuilds")


def plan_steps(v_cut_m_s):
    """The expected physics steps of a run at this cut speed: the plan's V1 rows at that speed (the corner's top variant, the R3b leg
    rebuilt at the speed) times 12. Read from the pinned plan file and the knife frame, never from an episode record."""
    rows, names = L.load_plan_rows(CORNER, VARIANT)
    _rows2, names2 = KP.plan_rows_for_speed(rows, names, v_cut_m_s, robot=elrobot_kin.Robot(), T_knife=KP.load_t_knife())
    return len(names2) * STEPS_PER_TICK


def load_episode(directory):
    """An episode record: (episode.json as a dict, the arrays of episode.npz as a dict)."""
    directory = Path(directory)
    ep = json.loads((directory / "episode.json").read_text(encoding="utf-8"))
    with np.load(directory / "episode.npz", allow_pickle=False) as npz:
        arrays = {name: npz[name] for name in npz.files}
    return ep, arrays


def _dig(ep, path):
    """The value at a dotted path of the record (None when any part is missing)."""
    value = ep
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def thin_margin_rows(episodes):
    """The eight thin-margin lines: planned value and margin, and each speed's measured value and margin (None where V1 has no measurement).
    The margin is the distance to the threshold on the passing side: positive passes, negative is over the limit."""
    rows = []
    for line in THIN_MARGINS:
        sign = 1.0 if line["direction"] == ">=" else -1.0
        planned_margin = sign * (line["planned"] - line["threshold"])
        measured = {}
        for speed in SPEEDS:
            ep = episodes[speed]["ep"]
            value = _dig(ep, line["source"]) if line["source"] else None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                measured[speed] = {"value": None, "margin": None}
            elif line["comparable"]:
                measured[speed] = {"value": float(value), "margin": sign * (float(value) - line["threshold"])}
            else:
                measured[speed] = {"value": float(value), "margin": None}
        rows.append({"id": line["id"], "label": line["label"], "kind": line["kind"], "planned": line["planned"],
                     "threshold": line["threshold"], "direction": line["direction"], "planned_margin": planned_margin,
                     "comparable": line["comparable"], "note": line["note"], "measured": {str(s): measured[s] for s in SPEEDS}})
    return rows


def verdict_report(episodes, references, expected, expected_steps):
    """The report's data: episodes is {speed: (episode dict, arrays)}, references is {speed: reference values}, expected_steps is {speed:
    steps}. Returns a dict of everything the printed report shows (plain values, JSON-ready after to_jsonable)."""
    pair = [(episodes[s]["ep"], episodes[s]["arrays"]) for s in SPEEDS]
    result = J.v1_verdict(pair, {J.speed_key(s): references[s] for s in SPEEDS}, expected, {s: expected_steps[s] for s in SPEEDS})
    per_episode = {}
    planes = {}
    for index, speed in enumerate(SPEEDS):
        ep = episodes[speed]["ep"]
        row = result["episodes"][index]
        per_episode[str(speed)] = {"verdict": row["verdict"], "reason": row["reason"], "item": row["item"], "items": row["items"],
                                   "out_of_scope": row["out_of_scope"], "expected_steps": expected_steps[speed]}
        plane = ep.get("cut_plane_solver_y_m")
        ref_plane = references[speed].get("plane_y_arg_m")
        planes[str(speed)] = {"cut_plane_solver_y_m": plane, "reference_plane_y_m": ref_plane,
                              "same": plane is not None and ref_plane is not None and float(plane) == float(ref_plane)}
    record_only = {}
    for path, label in RECORD_ONLY:
        record_only[path] = {"label": label, "values": {str(s): _dig(episodes[s]["ep"], path) for s in SPEEDS}}
    probe = {str(s): {k: episodes[s]["ep"].get(k) for k in PROBE_KEYS} for s in SPEEDS}
    read_errors = {str(s): episodes[s]["ep"].get("record_errors") or {} for s in SPEEDS}
    live_6c = {str(s): live_minus_judged(episodes[s]["ep"]) for s in SPEEDS}
    return {"pair": {"verdict": result["verdict"], "reason": result["reason"], "item": result["item"]},
            "episodes": per_episode, "planes": planes, "thin_margins": thin_margin_rows(episodes),
            "record_only": record_only, "live_minus_judged": live_6c, "probe": probe, "record_errors": read_errors,
            "out_of_scope_pair": result["out_of_scope"]}


def _cell(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def format_report(data):
    """The printed report (a list of lines)."""
    lines = ["V1 보고 (t2_v1_report)", "", "[판정에 안 쓰는 값] 아래 값은 판정에 쓰이지 않아요(기록 전용).", ]
    for path, info in data["record_only"].items():
        vals = ", ".join(f"{s} m/s: {_cell(v)}" for s, v in info["values"].items())
        lines.append(f"  {path} — {info['label']} · {vals}")
    lines.append("  22 mm 기준 비, 평면 이동 표: 연구 2 파일 참조(판정에 쓰지 않음)")
    for speed in SPEEDS:
        ep = data["episodes"][str(speed)]
        lines += ["", f"[에피소드 {speed} m/s] 판정 {ep['verdict']}"
                  + (f" ({ep['reason']}, 항목 {ep['item']})" if ep["reason"] else ""),
                  f"  예상 스텝 {ep['expected_steps']} (계획 V1 행 × 12)", "  항목 | 키 | 값 | 임계 | 상태 | 이유"]
        for row in ep["items"]:
            lines.append(f"  {row['item']} | {row['key']} | {_cell(row['value'])} | {_cell(row['threshold'])} | {row['status']} | {_cell(row['reason'])}")
    pair = data["pair"]
    lines += ["", f"[묶음 판정] {pair['verdict']}" + (f" ({pair['reason']}, 항목 {pair['item']})" if pair["reason"] else "")]
    lines += ["", "[범위 밖 목록 (FAIL 또는 UNCHECKED; 판정에 안 들어감)]"]
    lines.append(OUT_OF_SCOPE_BANNER)
    for speed in SPEEDS:
        for out in data["episodes"][str(speed)]["out_of_scope"]:
            lines.append(f"  {speed} m/s: {out['kind']} {out['state']} — {_cell(out.get('reason'))}")
    if not any(data["episodes"][str(s)]["out_of_scope"] for s in SPEEDS):
        lines.append("  없음")
    lines += ["", f"[얇은 여유 목록] ({ACCEPTANCE}; 여유 음수는 '!! 넘음 !!')"]
    for row in data["thin_margins"]:
        head = f"  {row['id']} {row['label']} | {row['kind']} | 계획 {row['planned']} · 임계 {row['direction']} {row['threshold']} · 계획 여유 {row['planned_margin']:.3f}"
        lines.append(head)
        for speed in SPEEDS:
            m = row["measured"][str(speed)]
            if m["value"] is None:
                lines.append(f"      {speed} m/s: V1 실행 대응 없음 — {row['note']}")
            elif not row["comparable"]:
                lines.append(f"      {speed} m/s: {m['value']:.6g} — 다른 양(모든 부품의 최솟값, {row['note']}): 이 쌍의 값이 아니라 임계와 비교하지 않음")
            else:
                flag = "  !! 넘음 !!" if m["margin"] < 0 else ""
                lines.append(f"      {speed} m/s: {m['value']:.6g} · 여유 {m['margin']:.3f} ({row['note']}){flag}")
    diff = data["live_minus_judged"]
    lines.append("  6c 차 (기록 전용 live − 판정, mm): " + ", ".join(
        f"{s} m/s: " + (f"{diff[str(s)]:.3f}" if diff[str(s)] is not None else "-") for s in SPEEDS))
    lines += ["", "[입자 탐침 시간]"]
    for speed in SPEEDS:
        probe = data["probe"][str(speed)]
        lines.append(f"  {speed} m/s: " + (", ".join(f"{k}={_cell(v)}" for k, v in probe.items() if v is not None) or "없음"))
    lines += ["", "[읽기 오류 (record_errors)]"]
    for speed in SPEEDS:
        errors = data["record_errors"][str(speed)]
        lines.append(f"  {speed} m/s: " + ("없음" if not errors else json.dumps(errors, ensure_ascii=False)))
    lines += ["", "[절단 평면 대 기준 평면]"]
    for speed in SPEEDS:
        p = data["planes"][str(speed)]
        if p["cut_plane_solver_y_m"] is None:
            lines.append(f"  {speed} m/s: 절단 평면 측정 없음 (not_measured)")
        elif p["same"]:
            lines.append(f"  {speed} m/s: 같음 ({p['cut_plane_solver_y_m']!r}) — 기준 사용")
        else:
            y = p["cut_plane_solver_y_m"]
            lines.append(f"  {speed} m/s: reference_plane_pending — 기준 평면 {p['reference_plane_y_m']!r} ≠ 에피소드 {y!r}")
            lines.append(f"      연구 2가 이 값으로 다시 돌려야 해요: python {RESEARCH2_SCRIPT_PLACEHOLDER} --plane-y {y!r}")
            lines.append(f"      (스크립트 md5 {RESEARCH2_SCRIPT_MD5}; --plane-y 값은 그대로)")
    return lines


def to_jsonable(value):
    """A JSON-ready copy: numpy scalars and arrays as Python values, dataclasses as dicts."""
    if dataclasses.is_dataclass(value):
        return to_jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episode-075", required=True, type=Path, help="the 0.075 m/s episode directory (episode.json, episode.npz)")
    parser.add_argument("--episode-030", required=True, type=Path, help="the 0.030 m/s episode directory")
    parser.add_argument("--reference-075", required=True, type=Path)
    parser.add_argument("--sha256-075", required=True)
    parser.add_argument("--reference-030", required=True, type=Path)
    parser.add_argument("--sha256-030", required=True)
    parser.add_argument("--json", type=Path, help="also write the report as JSON to this file")
    args = parser.parse_args(argv)
    try:
        references = {0.075: J.load_reference(args.reference_075, 0.075, args.sha256_075),
                      0.03: J.load_reference(args.reference_030, 0.03, args.sha256_030)}
    except J.ReferenceError as exc:
        print(f"오류: 기준 파일 해시가 고정값과 달라요(INCONCLUSIVE가 아니라 오류): {exc}", file=sys.stderr)
        return 2
    episodes = {}
    for speed, directory in ((0.075, args.episode_075), (0.03, args.episode_030)):
        ep, arrays = load_episode(directory)
        if "v_cut_m_s" not in ep:  # every record build_episode_record writes carries it; without it the plan's steps and the reference cannot be chosen
            print(f"오류: {directory}의 episode.json에 v_cut_m_s가 없어요(T2 기록이 아님)", file=sys.stderr)
            return 2
        episodes[speed] = {"ep": ep, "arrays": arrays}
    expected_steps = {speed: plan_steps(speed) for speed in SPEEDS}
    data = verdict_report(episodes, references, J.expected_constants(None), expected_steps)
    print("\n".join(format_report(data)))
    if args.json:
        args.json.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
