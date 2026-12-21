"""[ours] 12-11 학습용 데이터셋 정리: _rec/<id>/traj.json + 렌더 영상 → dataset_var/<id>/

입력  _rec/<id>/traj.json  (Q = 1/60 s 관절 7개 [rad], phases = [60 Hz 프레임, 이름], pieces = 30 fps 프레임마다 조각 수, rec = 녹화 정보)
      <id>/video/<id>_{top,wrist,oblique}.mp4 (scenview --record, 30 fps)
      tofu_var.json 시나리오(두부 크기 · 재질 · 자리 · 방향 · 칼질)
출력  dataset_var/<id>/
      joints_30fps.csv  frame, t_s, q1..q7 [rad], gripper [rad] — 영상 프레임 k ↔ Q[2k]
      joints_60hz.csv   step, t_s, q1..q7, gripper — 시뮬 제어 주기 그대로
      top.mp4 · wrist.mp4 · oblique.mp4 (있으면 복사)
      meta.json         시나리오 · 관절 이름 · 단계(30 fps 프레임) · 프레임별 조각 수 · 녹화 정보
"""
import csv, json, shutil, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
GRIP = 1.3540264336972008          # rev_motor_08 (집게), 칼 쥔 채 고정 — data/scene.json grip
NAMES = [f"rev_motor_{i:02d}" for i in range(1, 8)] + ["rev_motor_08 (gripper)"]


def export(sid, scen, out_root):
    tj = json.load(open(R / "_rec" / sid / "traj.json"))
    Q, fps = tj["Q"], tj["rec"]["fps"]
    nf = tj["rec"]["frames"]
    d = out_root / sid
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "joints_60hz.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["step", "t_s"] + [f"q{i}" for i in range(1, 8)] + ["gripper"])
        for i, q in enumerate(Q):
            w.writerow([i, round(i / 60, 5)] + q + [round(GRIP, 5)])
    step = 60 // fps
    with open(d / "joints_30fps.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "t_s"] + [f"q{i}" for i in range(1, 8)] + ["gripper", "pieces"])
        for k in range(nf):
            q = Q[min(k * step, len(Q) - 1)]        # 끝 0.5 s 멈춤은 마지막 자세 유지
            w.writerow([k, round(k / fps, 5)] + q + [round(GRIP, 5), tj["pieces"][k]])
    for v in ("top", "wrist", "oblique"):
        src = R / sid / "video" / f"{sid}_{v}.mp4"
        if src.exists():
            shutil.copy(src, d / f"{v}.mp4")
    meta = {"id": sid, "scenario": scen, "joint_names": NAMES, "joint_units": "rad",
            "fps_video": fps, "fps_joints": 60, "frames": nf,
            "phases_30fps": [[p[0] // step, p[1]] for p in tj["phases"]],
            "pieces_per_frame": tj["pieces"], "rec": tj["rec"], "ik_miss_m": tj["ik_miss_m"],
            "frames_note": "영상 프레임 k = 시각 k/30 s = joints_60hz step 2k. 녹화 끝 0.5 s(15 프레임)는 마지막 자세로 멈춤.",
            "coords_note": "centre = 로봇 베이스 좌표(m), centre_kitchen = 부엌(가우시안) 좌표. 로봇은 조리대 위 15 mm, 조리대 끝으로 y −1.57 cm."}
    json.dump(meta, open(d / "meta.json", "w"), ensure_ascii=False, indent=1)
    return {"id": sid, "frames": nf, "seconds": round(nf / fps, 2), "pieces_end": tj["rec"]["pieces_end"],
            "size_m": scen["size_m"], "shape": scen.get("shape"), "centre": scen["centre"], "yaw_deg": scen["yaw_deg"]}


if __name__ == "__main__":
    scen_file = Path(sys.argv[1]); out_root = R / (sys.argv[2] if len(sys.argv) > 2 else "dataset_var")
    S = json.load(open(scen_file))["scenarios"]
    rows = [export(s["id"], s, out_root) for s in S if (R / "_rec" / s["id"] / "traj.json").exists()]
    json.dump({"made": "2026-12-11", "scenarios": rows, "joint_names": NAMES}, open(out_root / "index.json", "w"), ensure_ascii=False, indent=1)
    for r in rows: print(r)
