"""[12-10] Warp 닫힌 고리 시험 결과(result.json 들) → 표(summary.csv)·요약 글(summary.md).
사용: ${PYTHON:-python3} scripts/cutting/tofu_warp/summarize_cl_w.py reports/90_tofu_warp/closed_loop/w1_last
"""
import csv
import json
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    rows = []
    for f in sorted(root.glob("*/result.json")):
        r = json.load(open(f))
        w = r.get("warp") or {}
        rows.append({"run": f.parent.name, "scene": r["scene_kind"], "told": r["told"], "success": r["success"],
                     "first_cut_ok": r["first_cut_ok"], "through_lines": r["cut_through_lines"], "piece_cm": r["piece_cm"],
                     "range_cm": r["range_cm"], "data_lines_cm": r["data_cut_lines_cm"], "lines_all": len(r["lines"]),
                     "strokes": sum(ln["strokes"] for ln in r["lines"]), "stuck": r["stuck_frac_by_band"],
                     "warp_cuts": w.get("cuts"), "warp_complete": w.get("cut_complete"), "pieces": w.get("n_pieces"),
                     "force_max_N": r.get("knife_force_max_N"), "sec": r["sec"], "stop": r["stop"],
                     "pressed_board": r["knife_pressed_into_board_frames"], "clipped": r["joint_clipped_frames"],
                     "infer_ms": r["infer_ms_median"], "wall_s": r["time_s"]["wall"]})
    if not rows:
        print("결과 없음")
        return
    with open(root / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    lines = [f"# 닫힌 고리 시험 요약 — {root}", "",
             "| 판 | 장면 | 지시 | 성공 | 첫 편 범위 안 | 끝까지 썬 선 | 편 두께(cm) | 데이터 선(cm) | 칼질 | 붙음(띠별) | 끝난 까닭 | 초 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['scene']} | {r['told']} | {'O' if r['success'] else 'X'} | {'O' if r['first_cut_ok'] else 'X'} | "
                     f"{r['through_lines']} | {r['piece_cm']} | {r['data_lines_cm']} | {r['strokes']} | {r['stuck']} | {r['stop']} | {r['sec']} |")
    lines.append("")
    for kind in ("thick", "thin"):
        R = [r for r in rows if r["told"] == kind]
        if R:
            lines.append(f"- {kind}: 성공 {sum(r['success'] for r in R)}/{len(R)}, 첫 편 범위 안 {sum(r['first_cut_ok'] for r in R)}/{len(R)}, "
                         f"끝까지 썬 선 2개 {sum(r['through_lines'] == 2 for r in R)}/{len(R)}")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
