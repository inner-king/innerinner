"""[12-09] 두부 v2 닫힌 고리 결과 모으기(로컬) — Drive 에서 받은 eval/closed_loop/<실행>/<판>_<지시>/result.json 들을 표·그림으로.
  python3 scripts/cutting/tofu_warp/vla/summarize_closed_loop.py --root <받은 폴더>/closed_loop --out reports/91_tofu_smolvla_colab/closed_loop
나오는 것: table.md(판마다 한 줄: 장면·지시·끝까지 썬 선·편 두께·성공·붙음·끝난 까닭), summary.json, sheet_<실행>.jpg(판마다 마지막 화면)
"""
import argparse
import json
import subprocess
from pathlib import Path


def last_frame(video, out_jpg):
    """영상 끝 화면 한 장(ffmpeg -sseof)"""
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.3", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(out_jpg)],
                       capture_output=True)
    return r.returncode == 0 and out_jpg.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    md = ["| 실행 | 판 | 장면 | 지시 | 끝까지 썬 선(cm, 왼쪽 끝에서) | 편 두께(cm) | 성공 | 데이터 칼질 선(cm) | 붙음(띠별) | 길이·끝 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = []
        for d in sorted(p for p in run.iterdir() if (p / "result.json").exists()):
            r = json.loads((d / "result.json").read_text())
            rows.append(r)
            thr = [ln["u_cm"] for ln in r["lines"] if ln["through"]]
            shallow = [ln["u_cm"] for ln in r["lines"] if not ln["through"]]
            md.append(f"| {run.name} | {r['ep']} | {r['scene_kind']} | {r['told']} | {thr}" + (f" (얕게 {shallow})" if shallow else "") +
                      f" | {r['piece_cm']} | {'O' if r['success'] else 'X'} | {r['data_cut_lines_cm']} | {r['stuck_frac_by_band']} | {r['sec']}초 {r['stop']} |")
            v = d / "video.mp4"
            if v.exists():
                last_frame(v, out / f"last_{run.name}_{d.name}.jpg")
        if not rows:
            continue
        n_ok = sum(r["success"] for r in rows)
        by = {}
        for r in rows:
            k = f"{r['scene_kind']}→{r['told']}"
            by.setdefault(k, [0, 0])
            by[k][0] += int(r["success"])
            by[k][1] += 1
        allres[run.name] = {"n": len(rows), "success": n_ok, "by_scene_told": by}
    (out / "table.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(allres, ensure_ascii=False, indent=1))
    print("\n".join(md))
    print(json.dumps(allres, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
