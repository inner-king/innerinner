"""Colab 생성 진행·품질을 Drive 에서 바로 본다(10-24, MCP 없이도 됨). gdrive_rw: 로 작업 기록(jobs/*.json)·사진(previews/)만 받아
상태·빠른 점검(윤곽 재현 r3)·시간을 표로 낸다. 영상은 받지 않는다(받기는 after_cosmos_chain.sh).
  python3 scripts/cutting/cosmos/drive_status.py [--set v2_nano_edge480_s35] [--out outputs/colab_status] [--previews]
"""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v2_nano_edge480_s35")
    ap.add_argument("--out", default=str(ROOT / "outputs/colab_status"))
    ap.add_argument("--previews", action="store_true", help="previews/*.jpg 도 받기")
    a = ap.parse_args()
    out = Path(a.out) / a.set
    src = f"gdrive_rw:cutting-vla/cosmos/dataset/{a.set}"
    inc = ["--include", "jobs/*.json", "--include", "config.json"] + (["--include", "previews/*.jpg"] if a.previews else [])
    subprocess.run(["rclone", "copy", src, str(out)] + inc, check=False, stderr=subprocess.DEVNULL)
    recs = [json.loads(f.read_text()) for f in sorted((out / "jobs").glob("*.json"))]
    if not recs:
        print(f"{src}: 기록 없음")
        return
    by = defaultdict(list)
    for r in recs:
        by[r["status"]].append(r["name"])
    ok = [r for r in recs if r["status"] == "success"]
    mins = sum(r.get("minutes", 0) for r in ok)
    frames = sum(r["frames"] for r in ok)
    print(f"{a.set}: 작업 {len(recs)}개 — " + ", ".join(f"{k} {len(v)}" for k, v in by.items())
          + (f" | 성공한 것 생성 {mins:.0f}분, {60 * mins / max(frames, 1):.2f}초/프레임" if ok else ""))
    looks = defaultdict(list)
    for r in ok:
        looks[r["look"]].append(r)
    print("| 겉모습 | 개수 | r3 평균 | r3 최저 | 밝기 평균 | 판정 |")
    print("|---|---|---|---|---|---|")
    for lk, rs in looks.items():
        r3 = [x["qc"]["edge_recall_r3"] for x in rs if x.get("qc")]
        lum = [x["qc"]["lum_mean"] for x in rs if x.get("qc")]
        lab = defaultdict(int)
        for x in rs:
            lab[(x.get("qc") or {}).get("label", "?")] += 1
        print(f"| {lk} | {len(rs)} | {sum(r3) / max(len(r3), 1):.3f} | {min(r3) if r3 else float('nan'):.3f} | "
              f"{sum(lum) / max(len(lum), 1):.0f} | {dict(lab)} |")
    bad = [r for r in recs if r["status"] != "success" or (r.get("qc") or {}).get("label") in ("check", "fail")]
    for r in bad:
        print(f"  확인: {r['name']} {r['status']} {(r.get('qc') or {}).get('label')} r3={(r.get('qc') or {}).get('edge_recall_r3')} {r.get('msg', '')[:120]}")
    if a.previews:
        print("사진:", sorted(str(p) for p in (out / "previews").glob("*.jpg")))


if __name__ == "__main__":
    main()
