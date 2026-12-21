#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare regenerated mat_r1 ElRobot dice episodes against original 7b9f741 episodes and build final selections.

Uses the exact demo_selection.judge() + draw_gate.require() + safety_verdict from floor_plane (7b9f741)
without modifying any product code.

Modes:
  --mode compare   Compare new demo dir against original 7b9f741 episodes seed-by-seed; write TSV + JSON report.
                   Supports --seeds S1,S2,... (e.g. --seeds 0 for smoke) and --self-test-orig (compare orig vs orig).
  --mode select    Require all 78 target seeds to pass acceptance + scene draw + material read-back, then write
                   selection_<stamp>.json, accepted_<stamp>.txt (75), holdout_<stamp>.txt (3) compatible with
                   eval_episode_s.py, dice_to_lerobot.py, and train_prep_r2.sh.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

SEEDS_JSON_DEFAULT = Path("<LOGS>/one_arm_elrobot/dice_runner/mat_r1_seeds.json")
FLOOR_PLANE_WT = Path("<REPO>")
MAT_WT = Path("<REPO>")
JOINT_DIFF_REPORT_RAD = 1e-3  # [hand] DECISIONS_ko.md 2026-12-05 21:52:51 record-only threshold
FLOAT_TOL = 1e-6

EXPECTED_KNIFE_MAT = {
    "blade": {"diffuse_color_constant": [0.86, 0.87, 0.89], "metallic_constant": 1.0, "reflection_roughness_constant": 0.12, "specular_level": 0.5},
    "bolster": {"diffuse_color_constant": [0.78, 0.79, 0.81], "metallic_constant": 1.0, "reflection_roughness_constant": 0.20, "specular_level": 0.5},
    "handle": {"diffuse_color_constant": [0.01, 0.01, 0.01], "metallic_constant": 0.0, "reflection_roughness_constant": 0.52, "specular_level": 0.45},
}
EXPECTED_ROBOT_MAT = {
    "mesh_count": 19,
    "diffuse_color_constant": [0.88, 0.88, 0.88],
    "metallic_constant": 0.0,
    "reflection_roughness_constant": 0.28,
    "specular_level": 0.5,
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_7b9f741_modules():
    for p in (FLOOR_PLANE_WT / "scripts/cutting/policy", FLOOR_PLANE_WT / "scripts/cutting"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import demo_selection as DS  # noqa: E402
    import draw_gate as DG  # noqa: E402
    return DS, DG


def _approx_equal(a, b, tol=FLOAT_TOL):
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_approx_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_approx_equal(a[k], b[k], tol) for k in a)
    return a == b


def _bg_draw_fields(ep_doc):
    bg = ep_doc.get("background") or {}
    return {
        "id": bg.get("id"),
        "seed": bg.get("seed"),
        "lighting": bg.get("lighting"),
        "mesh_hue_deg": bg.get("mesh_hue_deg"),
        "mesh_tint_rgb": bg.get("mesh_tint_rgb"),
        "plate_texture": bg.get("plate_texture"),
        "applied": bg.get("applied"),
    }


def _check_material_readback(setup_doc, ep_doc):
    errors = []
    if ep_doc.get("knife_material") != "realistic_stainless":
        errors.append(f"ep.knife_material={ep_doc.get('knife_material')!r}")
    if ep_doc.get("robot_material") != "white_painted":
        errors.append(f"ep.robot_material={ep_doc.get('robot_material')!r}")

    km = setup_doc.get("knife_material")
    if not isinstance(km, dict) or km.get("preset") != "realistic_stainless":
        errors.append("setup.knife_material missing or wrong preset")
    else:
        parts = km.get("parts") or {}
        for part, exp in EXPECTED_KNIFE_MAT.items():
            rb = (parts.get(part) or {}).get("read_back") or {}
            for k, v in exp.items():
                if not _approx_equal(rb.get(k), v, tol=1e-5):
                    errors.append(f"knife.{part}.read_back.{k}={rb.get(k)!r} != {v!r}")

    rm = setup_doc.get("robot_material")
    if not isinstance(rm, dict) or rm.get("preset") != "white_painted":
        errors.append("setup.robot_material missing or wrong preset")
    else:
        if rm.get("mesh_count") != EXPECTED_ROBOT_MAT["mesh_count"]:
            errors.append(f"robot.mesh_count={rm.get('mesh_count')!r} != {EXPECTED_ROBOT_MAT['mesh_count']}")
        rb = rm.get("read_back") or {}
        if rb.get("bound_mesh_count") != EXPECTED_ROBOT_MAT["mesh_count"]:
            errors.append(f"robot.read_back.bound_mesh_count={rb.get('bound_mesh_count')!r}")
        for k in ("diffuse_color_constant", "metallic_constant", "reflection_roughness_constant", "specular_level"):
            if not _approx_equal(rb.get(k), EXPECTED_ROBOT_MAT[k], tol=1e-5):
                errors.append(f"robot.read_back.{k}={rb.get(k)!r} != {EXPECTED_ROBOT_MAT[k]!r}")
    return (len(errors) == 0), errors


def _discover_new_episodes(new_dir: Path):
    """Map seed -> {ep_json, npz, setup_json, chunk_dir, retried}. Retry chunks override initial chunks."""
    found = {}
    if not new_dir.is_dir():
        return found
    # Process normal chunk_* first, then chunk_retry_* so retries take precedence
    chunk_dirs = sorted(d for d in new_dir.glob("chunk_*") if d.is_dir())
    ordered = [d for d in chunk_dirs if not d.name.startswith("chunk_retry_")] + [
        d for d in chunk_dirs if d.name.startswith("chunk_retry_")
    ]
    for cd in ordered:
        is_retry = cd.name.startswith("chunk_retry_")
        setup_p = cd / "setup.json"
        for ej in sorted(cd.glob("ep_*.json")):
            stem = ej.stem
            if not (stem.startswith("ep_") and stem[3:].isdigit()):
                continue
            seed = int(stem[3:])
            npz_p = cd / f"ep_{seed:05d}.npz"
            found[seed] = {
                "seed": seed,
                "ep_json": ej,
                "npz": npz_p if npz_p.is_file() else None,
                "setup_json": setup_p if setup_p.is_file() else None,
                "chunk_dir": cd,
                "retried": is_retry,
            }
    return found


def _max_abs_diff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    return float(np.abs(a[:n] - b[:n]).max())


def compare_background(seeds_doc, bg, new_dir: Path, *, subset_seeds=None, self_test_orig=False):
    DS, DG = _load_7b9f741_modules()
    info = seeds_doc["backgrounds"][bg]
    b_idx = info["background_index"]
    target_seeds = sorted(subset_seeds) if subset_seeds is not None else list(info["target_seeds"])
    found = _discover_new_episodes(new_dir)

    # Run draw_gate.require across all discovered episode JSONs for target seeds
    ep_paths = [found[s]["ep_json"] for s in target_seeds if s in found and found[s]["ep_json"] is not None]
    draw_gate_ok, draw_gate_err = True, None
    if ep_paths:
        try:
            DG.require(ep_paths, False, -1.0, "v5b_visual")
        except Exception as err:  # noqa: BLE001
            draw_gate_ok, draw_gate_err = False, str(err)

    rows = []
    failed_seeds = []
    over_1e3_seeds = []

    for seed in target_seeds:
        orig_ep_p = Path(info["seed_to_orig_json"][str(seed)])
        orig_npz_p = Path(info["seed_to_orig_npz"][str(seed)])
        orig_ep = json.loads(orig_ep_p.read_text(encoding="utf-8"))

        entry = found.get(seed)
        if entry is None or entry["npz"] is None or entry["setup_json"] is None:
            row = {
                "seed": seed,
                "bg": bg,
                "pass": False,
                "fail_reasons": ["missing_new_episode"],
                "accept_state": "missing",
                "accept_reason": "missing_new_episode",
                "retried": False,
            }
            rows.append(row)
            failed_seeds.append(seed)
            continue

        new_ep = json.loads(entry["ep_json"].read_text(encoding="utf-8"))
        new_setup = json.loads(entry["setup_json"].read_text(encoding="utf-8"))

        # 1) Exact 7b9f741 demo_selection.judge()
        rec = {
            "kind": "episode",
            "seed": seed,
            "path": entry["ep_json"],
            "info": new_ep,
            "setup": new_setup,
            "npz": entry["npz"],
        }
        if new_ep.get("outcome", {}).get("sim_blown") is True:
            jrow = {"state": "rejected", "reason": "sim_blown", "safety": None, "n_cuts": None, "over_cuts": None, "npz_sha256": None}
        else:
            jrow = DS.judge(rec)

        # 2) Scene draw identity (PASS condition)
        draw_checks = {
            "draw": _approx_equal(orig_ep.get("draw"), new_ep.get("draw")),
            "food_params": _approx_equal(orig_ep.get("food_params"), new_ep.get("food_params")),
            "background_draw": _approx_equal(_bg_draw_fields(orig_ep), _bg_draw_fields(new_ep)),
            "start_grasp": orig_ep.get("start_grasp") == new_ep.get("start_grasp"),
        }
        draw_ok = all(draw_checks.values())

        # 3) Material read-back (PASS condition unless --self-test-orig)
        if self_test_orig:
            mat_ok, mat_errors = True, []
        else:
            mat_ok, mat_errors = _check_material_readback(new_setup, new_ep)

        # 4) Record-only trajectory & outcome metrics
        with np.load(orig_npz_p) as zo, np.load(entry["npz"]) as zn:
            jc_diff = _max_abs_diff(zo["joint_cmd"], zn["joint_cmd"])
            jcs_diff = _max_abs_diff(zo["joint_cmd_steps"], zn["joint_cmd_steps"])
            ticks_orig = int(len(zo["t"]))
            ticks_new = int(len(zn["t"]))

        k_orig = np.asarray(orig_ep.get("knife_in_eef", []), dtype=np.float64)
        k_new = np.asarray(new_ep.get("knife_in_eef", []), dtype=np.float64)
        knife_in_eef_diff = float(np.abs(k_orig - k_new).max()) if k_orig.shape == k_new.shape and k_orig.size else float("nan")

        bp_orig = np.asarray(orig_ep.get("board_pos0", []), dtype=np.float64)
        bp_new = np.asarray(new_ep.get("board_pos0", []), dtype=np.float64)
        board_pos0_diff_mm = 1e3 * float(np.abs(bp_orig - bp_new).max()) if bp_orig.shape == bp_new.shape and bp_orig.size else float("nan")

        o_new = new_ep.get("outcome") or {}
        d_new = o_new.get("dice") or {}

        fail_reasons = []
        if jrow["state"] != "accepted":
            fail_reasons.append(f"accept:{jrow['state']}:{jrow.get('reason')}")
        if not draw_ok:
            fail_reasons.extend(f"scene_mismatch:{k}" for k, v in draw_checks.items() if not v)
        if not mat_ok:
            fail_reasons.extend(f"material:{e}" for e in mat_errors)
        if not draw_gate_ok:
            fail_reasons.append(f"draw_gate:{draw_gate_err}")

        passed = len(fail_reasons) == 0
        if not passed:
            failed_seeds.append(seed)
        if (math.isfinite(jc_diff) and jc_diff > JOINT_DIFF_REPORT_RAD) or (
            math.isfinite(jcs_diff) and jcs_diff > JOINT_DIFF_REPORT_RAD
        ):
            over_1e3_seeds.append(seed)

        rows.append({
            "seed": seed,
            "bg": bg,
            "pass": passed,
            "fail_reasons": fail_reasons,
            "accept_state": jrow["state"],
            "accept_reason": jrow.get("reason"),
            "safety": jrow.get("safety"),
            "draw_ok": draw_ok,
            "mat_ok": mat_ok,
            "retried": entry["retried"],
            "ticks_orig": ticks_orig,
            "ticks_new": ticks_new,
            "joint_cmd_max_diff_rad": round(jc_diff, 6),
            "joint_cmd_steps_max_diff_rad": round(jcs_diff, 6),
            "knife_in_eef_max_diff": round(knife_in_eef_diff, 8),
            "board_pos0_max_diff_mm": round(board_pos0_diff_mm, 6),
            "n_cuts": d_new.get("n_cuts"),
            "connected_pieces": o_new.get("connected_pieces"),
            "pieces": d_new.get("pieces"),
            "dice_basic": o_new.get("dice_basic"),
            "held": o_new.get("held"),
            "sim_blown": o_new.get("sim_blown"),
            "order_in_process_orig": orig_ep.get("order_in_process"),
            "order_in_process_new": new_ep.get("order_in_process"),
            "ep_json": str(entry["ep_json"]),
            "npz": str(entry["npz"]),
            "npz_sha256": jrow.get("npz_sha256"),
            "over_cuts": jrow.get("over_cuts"),
        })

    summary = {
        "schema": "elrobot_mat_r1_compare/v1",
        "background": bg,
        "background_index": b_idx,
        "new_dir": str(new_dir),
        "self_test_orig": self_test_orig,
        "draw_gate_ok": draw_gate_ok,
        "draw_gate_err": draw_gate_err,
        "total_checked": len(rows),
        "passed": sum(1 for r in rows if r["pass"]),
        "failed": len(failed_seeds),
        "failed_seeds": failed_seeds,
        "joint_diff_over_1e3_rad_seeds": over_1e3_seeds,
        "joint_diff_threshold_rad": JOINT_DIFF_REPORT_RAD,
        "rows": rows,
    }
    return summary


def write_compare_reports(summary, out_prefix: Path):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_p = out_prefix.with_suffix(".json")
    tsv_p = out_prefix.with_suffix(".tsv")
    json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cols = [
        "seed", "bg", "pass", "accept_state", "accept_reason", "safety", "draw_ok", "mat_ok", "retried",
        "ticks_orig", "ticks_new", "joint_cmd_max_diff_rad", "joint_cmd_steps_max_diff_rad",
        "knife_in_eef_max_diff", "board_pos0_max_diff_mm", "n_cuts", "connected_pieces", "pieces",
        "dice_basic", "held", "sim_blown", "order_in_process_orig", "order_in_process_new", "fail_reasons",
    ]
    with tsv_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in summary["rows"]:
            row_out = dict(r)
            row_out["fail_reasons"] = ";".join(r.get("fail_reasons") or [])
            w.writerow(row_out)
    return json_p, tsv_p


def write_final_selection(seeds_doc, bg, new_dir: Path, summary, *, sel_out_dir: Path = None, allow_orig_commit=False):
    """Build final selection via unchanged 7b9f741 demo_selection.select(records, b, judge_fn=...) and write_selection().

    Regenerated seeds are judged by unchanged DS.judge(rec). Originally rejected/skipped seeds (not re-run per
    DECISIONS 2026-12-05 22:03:49) inherit their exact row from the original final selection JSON. If any regenerated
    seed is rejected, DS.select() produces status='provisional' and we stop without substituting.
    """
    DS, _ = _load_7b9f741_modules()
    info = seeds_doc["backgrounds"][bg]
    b_idx = info["background_index"]
    orig_sel_p = Path(info["orig_selection"])
    orig_sel_raw = orig_sel_p.read_bytes()
    orig_sel = json.loads(orig_sel_raw.decode("utf-8"))
    orig_sel_md5 = hashlib.md5(orig_sel_raw).hexdigest()
    orig_sel_sha256 = hashlib.sha256(orig_sel_raw).hexdigest()

    if summary["failed"] != 0 or summary["passed"] != 78:
        raise SystemExit(
            f"STOP(select): {bg} has passed={summary['passed']}/78 failed={summary['failed']} "
            f"(failed_seeds={summary['failed_seeds']}); never substitutes seeds"
        )

    found = _discover_new_episodes(new_dir)
    target_set = set(info["target_seeds"])
    records = {}
    for s in sorted(target_set):
        e = found[s]
        records[s] = {
            "kind": "episode",
            "seed": s,
            "path": e["ep_json"],
            "info": json.loads(e["ep_json"].read_text(encoding="utf-8")),
            "setup": json.loads(e["setup_json"].read_text(encoding="utf-8")),
            "npz": e["npz"],
        }

    # Inherit originally rejected/skipped rows from the original final selection JSON
    inherited_seeds = []
    for orig_row in orig_sel["rows"]:
        s = int(orig_row["seed"])
        if s not in target_set and orig_row.get("state") == "rejected":
            records[s] = {"kind": "inherited", "seed": s, "row": dict(orig_row)}
            inherited_seeds.append(s)

    def judge_fn(rec):
        if rec.get("kind") == "inherited":
            return dict(rec["row"])
        if rec["info"].get("outcome", {}).get("sim_blown") is True:
            return {"seed": rec["seed"], "state": "rejected", "reason": "sim_blown", "role": None,
                    "episode_json": str(rec["path"]), "npz": None, "npz_sha256": None,
                    "n_cuts": None, "over_cuts": None, "safety": None}
        return DS.judge(rec)

    doc = DS.select(records, b_idx, judge_fn=judge_fn)
    if doc["status"] != DS.STATUS_FINAL:
        raise SystemExit(f"STOP(select): {bg} status={doc['status']!r} (counts={doc['counts']}); expected 'final'")

    doc["inherited_from"] = {
        "path": str(orig_sel_p),
        "md5": orig_sel_md5,
        "sha256": orig_sel_sha256,
        "inherited_rejected_seeds": sorted(inherited_seeds),
    }
    doc["method"] = (
        "Regenerated accepted+holdout 78 seeds only with --knife-material realistic_stainless "
        "--robot-material white_painted; originally rejected seeds inherited verbatim from source selection "
        "via demo_selection.select(records, b, judge_fn=...)."
    )

    code = {
        "commit": orig_sel["code"]["commit"] if allow_orig_commit else seeds_doc["target_commit"],
        "dirty": False,
        "judge_source": "floor_plane 7b9f741 demo_selection.select + judge",
    }
    out_dir = sel_out_dir if sel_out_dir is not None else (new_dir / "selection")
    sel_json = DS.write_selection(out_dir, doc, code)
    stamp = sel_json.stem[len("selection_"):]
    return sel_json, out_dir / f"accepted_{stamp}.txt", out_dir / f"holdout_{stamp}.txt"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("compare", "select"), required=True)
    ap.add_argument("--background", choices=("kitchen_mesh", "kitchen_p1"), required=True)
    ap.add_argument("--new-dir", type=Path, required=True)
    ap.add_argument("--seeds-json", type=Path, default=SEEDS_JSON_DEFAULT)
    ap.add_argument("--seeds", default=None, help="comma-separated subset of seeds to check (compare mode only)")
    ap.add_argument("--out-prefix", type=Path, default=None, help="output prefix for .json/.tsv report")
    ap.add_argument("--sel-out-dir", type=Path, default=None, help="override selection output directory (e.g. for self-test)")
    ap.add_argument("--self-test-orig", action="store_true", help="compare original dir against itself (skip material check)")
    args = ap.parse_args(argv)

    seeds_doc = json.loads(args.seeds_json.read_text(encoding="utf-8"))
    subset = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds else None
    summary = compare_background(seeds_doc, args.background, args.new_dir, subset_seeds=subset, self_test_orig=args.self_test_orig)

    out_prefix = args.out_prefix or (args.new_dir / f"compare_{args.background}")
    json_p, tsv_p = write_compare_reports(summary, out_prefix)
    print(json.dumps({
        "mode": args.mode,
        "background": args.background,
        "passed": summary["passed"],
        "total_checked": summary["total_checked"],
        "failed": summary["failed"],
        "failed_seeds": summary["failed_seeds"],
        "joint_diff_over_1e3_rad_seeds": summary["joint_diff_over_1e3_rad_seeds"],
        "report_json": str(json_p),
        "report_tsv": str(tsv_p),
    }, indent=2))

    if args.mode == "select":
        sel_json, acc_txt, ho_txt = write_final_selection(
            seeds_doc, args.background, args.new_dir, summary,
            sel_out_dir=args.sel_out_dir, allow_orig_commit=args.self_test_orig,
        )
        print(f"SELECTION_WRITTEN: {sel_json} (accepted={acc_txt}, holdout={ho_txt})")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
