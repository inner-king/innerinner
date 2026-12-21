"""2차·3차 시범 데이터셋: 1차 시범의 시연(merged/<판>/accepted.txt, 같은 19 판 짝)을 encoding.py 표현으로 다시 만든다(새 시뮬 없음).

  python scripts/cutting/adhesion_ablation/build_v2.py --src_adh Data/adh --out_adh Data/adh2 --arms A0 A1
→ Data/adh2/lerobot/adh_<판> (observation.state 10 = 9 + cuts_done, action 9, 자리 칸은 asinh 압축). 그 뒤 shared_stats.py 로 정규화 통계를 맞춘다.
  --encoding v3 --out_adh Data/adh3 (11-30 3차): observation.state 11 = 9(손 자리 압축) + cuts_done(문턱 155 mm) + 칼질 바닥에서 옮긴 y,
  action 9 = 절대 명령 그대로(m) — 상대 이동으로 바꾸는 것은 학습 때 rel_dataset.py(묶음 시작 손 자리 기준), 통계는 shared_stats.py --rel.
팀원 변환기(npz_to_lerobot.py)를 그대로 쓰고, np.load 를 감싸 상태·명령만 바꾼다(food_npz_to_lerobot.py 의 --gripper_action 과 같은 방식).
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import encoding as E  # noqa: E402


class _NpEncoded:
    """팀원 변환기 안의 np: np.load(ep_*.npz) 가 압축한 cmd·state(칼질 수 붙임)를 담은 dict 를 돌려줌(나머지는 numpy 그대로)."""

    def __init__(self, enc="v2"):
        self.enc = enc

    def __getattr__(self, n):
        return getattr(np, n)

    def load(self, p, *args, **kw):
        z = np.load(p, *args, **kw)
        if not str(p).endswith(".npz"):
            return z
        d = {k: z[k] for k in z.files}
        st = np.asarray(d["state"], float)
        st2 = st.copy()
        st2[:, 9:12] = E.encode_pos(st[:, 9:12])
        if self.enc == "v3":
            count, dy = E.tracker_series(st[:, 9:12])
            extra = np.stack([count, np.arcsinh(dy / E.DY_S_MM)], axis=1)  # 18 칸: …, 손 자리(압축), 사원수, cuts_done, 옮긴 y(압축)
            d["state"] = np.concatenate([st2, extra], axis=1).astype(np.float32)
            return d  # cmd 는 절대 그대로(상대 이동은 학습 때)
        count = E.cuts_done_series(st[:, 11])
        d["state"] = np.concatenate([st2, count[:, None]], axis=1).astype(np.float32)  # 17 칸: …, 손 자리(압축), 사원수, cuts_done
        d["cmd"] = E.encode_actions(d["cmd"])
        return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_adh", default="Data/adh")
    ap.add_argument("--out_adh", default="Data/adh2")
    ap.add_argument("--arms", nargs="+", default=["A0", "A1"])
    ap.add_argument("--team", default=str(Path(__file__).resolve().parents[3]), help="innerinner 저장소 뿌리(팀원 npz_to_lerobot.py 를 씀)")
    ap.add_argument("--encoding", default="v2", choices=["v2", "v3"])
    a = ap.parse_args()
    conv = Path(a.team) / "scripts" / "cutting" / "policy" / "npz_to_lerobot.py"
    for arm in a.arms:
        spec = importlib.util.spec_from_file_location(f"npz_to_lerobot_{arm}", conv)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        acc = Path(a.src_adh) / "merged" / arm / "accepted.txt"
        lst = [Path(l) for l in acc.read_text().split() if l]
        task = json.loads(lst[0].with_suffix(".json").read_text()).get("task")
        mod.TASK = task
        mod.STATE = E.STATE_NAMES_V3 if a.encoding == "v3" else E.STATE_NAMES
        mod.STATE_COLS = slice(7, 7 + len(mod.STATE))
        mod.np = _NpEncoded(a.encoding)
        out = Path(a.out_adh) / "lerobot"
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / f"_tmp_{arm}"
        shutil.rmtree(tmp, ignore_errors=True)
        dst = out / f"adh_{arm}"
        shutil.rmtree(dst, ignore_errors=True)
        sys.argv = [str(conv), "--list", str(acc), "--root", str(tmp), "--kinds", "image", "--vcodec", "h264"]
        print(f"[build_v2] {arm}: {len(lst)} 판, 과제 {task!r}, 표현 {a.encoding}", flush=True)
        mod.main()
        shutil.move(str(tmp / "tofu_image"), str(dst))
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copy(acc, dst / "meta" / "accepted_npz.txt")
        info = json.loads((dst / "meta" / "info.json").read_text())
        print(f"[build_v2] {arm}: {info['total_episodes']} 판 {info['total_frames']} 프레임, state {info['features']['observation.state']['shape']}", flush=True)


if __name__ == "__main__":
    main()
