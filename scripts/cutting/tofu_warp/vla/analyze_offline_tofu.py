"""[12-09] 두부 v2 SmolVLA 오프라인 시험 분석(로컬 CPU, 시뮬 파이썬) — offline_eval_tofu.py 가 낸 npz 를 관절 → 칼 자세(FK)로 풀어 본다.

  CUDA_VISIBLE_DEVICES= ${PYTHON:-python3} scripts/cutting/tofu_warp/vla/analyze_offline_tofu.py --npz <결과>.npz [<결과2>.npz …] --out <폴더>

(CUDA_VISIBLE_DEVICES= 로 GPU 를 가린다: FK 는 CPU 로 충분하고, 로컬 GPU 는 데이터 생성이 쓰는 때가 많다 — 12-09 밤 Warp 세션)

보는 것
  A 흉내 정확도: 관절 오차(도, 7 관절 평균)와 칼날 가운데 점 오차(실제 mm = FK mm / 1.35)를 지평(1·10·25·50 틱 = 0.1~5 초)·국면별로.
    기준선 '가만히' = 지금 관절을 묶음 내내 그대로 둠(움직임을 하나도 못 맞히는 정책).
  B 지시문을 보는가: 프레임마다 '겨눈 자리' = 예측 묶음에서 칼날이 가장 낮은 틱의 칼날이 두부 왼쪽 끝에서 떨어진 거리(실제 cm).
    같은 프레임·같은 잡음으로 두껍게/얇게 지시문을 각각 넣은 두 예측을 비교한다. 첫 칼질 전(다가가기·기울이기)은 화면에 썰 자리
    단서가 없어 지시문만이 단서 — 지시문을 보면 두껍게 ≈ 3.2 cm, 얇게 ≈ 0.8 cm 근처를 겨눠야 한다.
  C 그림: 판마다 시간에 따른 겨눈 자리(두 지시문) + 데이터의 칼질 선.
국면 이름(states.jsonl phase): approach·start = 다가가기, tilt·push·saw·rock = 칼질(기울이기·밀며 내리기·톱질·흔들기), up·lift·move·rest = 공중.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/cutting/tofu_gs"))
from robot import Kin  # noqa: E402
from gen_tofu_episode_v2 import knife_from_link2  # noqa: E402

L_BLADE = 0.245
GROUP = {"approach": "approach", "start": "approach", "tilt": "cut", "push": "cut", "saw": "cut", "rock": "cut",
         "up": "air", "lift": "air", "move": "air", "rest": "air"}
NOMINAL = {"thick": [3.2, 6.4], "thin": [0.8, 1.6]}     # 과제마다 칼질 선의 실제 cm(왼쪽 끝에서), 생성기 가운데 값


def ep_info(src):
    meta = json.load(open(src / "meta.json"))
    rows = [json.loads(l) for l in open(src / "states.jsonl")]
    ph = [r["phase"] for r in rows]
    base = [''.join(c for c in p if not c.isdigit()) for p in ph]
    pas = []                                   # 프레임마다 칼질 차례(국면 이름 끝 숫자), 다가가기 = 0, 쉬기 = 마지막
    cur = 0
    for p in ph:
        d = ''.join(c for c in p if c.isdigit())
        if d:
            cur = int(d)
        pas.append(cur)
    line_of_pass = []                          # 차례 → 칼질 선 번호(다시 썰기면 한 선에 차례 둘)
    for k, rc in enumerate(meta["recut"]):
        line_of_pass += [k, k] if rc else [k]
    lines = [line_of_pass[min(p, len(line_of_pass) - 1)] for p in pas]
    return meta, base, np.array(lines)


class KnifeGeo:
    def __init__(self, meta):
        self.kin = Kin()
        self.sag, self.roll = meta["sag_deg"], meta["roll_deg"]
        psi = np.radians(meta["tofu_yaw_deg"])
        self.u2 = np.array([np.cos(psi), np.sin(psi)])
        self.v2 = np.array([-self.u2[1], self.u2[0]])
        self.c = np.array(meta["tofu_centre"])
        self.sz = meta["tofu_size_m"]
        self.bz = meta["board_z"]
        self.fk_per_real = meta["fk_per_real"]
        self.s = np.linspace(0, L_BLADE, 13)

    def __call__(self, q_deg):
        """관절(도, 8) → (칼날 가운데 점 xyz, 겨눈 자리 u 실제 cm, 칼날의 가장 낮은 점의 도마 위 높이 실제 mm)"""
        R, p = knife_from_link2(self.kin.fk(np.radians(np.asarray(q_deg, float)[:7])), self.sag, self.roll)
        e = p[None] + self.s[:, None] * R[:, 1][None]
        rel = e[:, :2] - self.c
        u = rel @ self.u2 + self.sz[0] / 2
        v = rel @ self.v2
        inside = np.abs(v) < self.sz[1] / 2
        uu = float(u[inside].mean()) if inside.any() else float(u[np.argmin(np.abs(v))])
        return e[6], uu / self.fk_per_real * 100, (float(e[:, 2].min()) - self.bz) / self.fk_per_real * 1000


def chunk_geo(geo, chunk, ks):
    mids, us, hs = [], [], []
    for k in ks:
        m, u, h = geo(chunk[k])
        mids.append(m), us.append(u), hs.append(h)
    return np.array(mids), np.array(us), np.array(hs)


def analyse(npz_path, out, split, src_dir, ks):
    z = np.load(npz_path)
    info = json.loads(str(z["info"]))
    eps = {h["ds_index"]: h for h in split["heldout_info"]}
    H = z["gt"].shape[1]
    rows = []
    geos, epi = {}, {}
    for i in range(len(z["ds_ep"])):
        de = int(z["ds_ep"][i])
        if de not in geos:
            src = src_dir / eps[de]["ep"]
            meta, base, lines = ep_info(src)
            geos[de] = KnifeGeo(meta)
            epi[de] = (meta, base, lines)
        meta, base, lines = epi[de]
        geo = geos[de]
        f = int(z["frame"][i])
        pad = z["gt_pad"][i]
        gt = z["gt"][i]
        hold = np.repeat(z["state"][i][None], H, 0)
        g_m, g_u, g_h = chunk_geo(geo, gt, ks)
        r = {"ds_ep": de, "ep": eps[de]["ep"], "kind": meta["kind"], "frame": f, "phase": base[f], "group": GROUP.get(base[f], "air"),
             "line": int(lines[f]), "pad": pad[ks].tolist()}
        r["gt_aim"] = float(g_u[np.argmin(g_h)]) if g_h.min() < 25 else float(g_u[-1])
        r["gt_low_mm"] = float(g_h.min())
        m_hold = np.repeat(geo(z["state"][i])[0][None], len(ks), 0)      # 가만히: 칼이 지금 자리에 머묾
        for name, p in (("pred", z["pred"][i]), ("swap", z["pred_swap"][i]), ("hold", hold)):
            m_, u_, h_ = chunk_geo(geo, p, ks) if name != "hold" else (m_hold, None, None)
            jerr = np.abs(p[ks, :7] - gt[ks, :7]).mean(1)
            kerr = np.linalg.norm(m_ - g_m, axis=1) / geo.fk_per_real * 1000
            r[f"{name}_jerr"] = jerr.tolist()
            r[f"{name}_kerr_mm"] = kerr.tolist()
            if u_ is not None:
                r[f"{name}_aim"] = float(u_[np.argmin(h_)]) if h_.min() < 25 else float(u_[-1])
                r[f"{name}_low_mm"] = float(h_.min())
        rows.append(r)
    return info, rows


def summarise(rows, ks):
    import collections
    S = {}
    # A: 지평·국면별 오차
    for grp in ("approach", "cut", "air", "all"):
        sel = [r for r in rows if grp == "all" or r["group"] == grp]
        if not sel:
            continue
        d = {"n": len(sel)}
        for name in ("pred", "hold"):
            for kind_ in ("jerr", "kerr_mm"):
                arr = np.array([r[f"{name}_{kind_}"] for r in sel])
                ok = ~np.array([r["pad"] for r in sel])
                d[f"{name}_{kind_}"] = {f"h{k + 1}": round(float(arr[:, j][ok[:, j]].mean()), 2) for j, k in enumerate(ks) if ok[:, j].any()}
        S[f"A_{grp}"] = d
    # B: 겨눈 자리 — 장면(데이터 과제) × 넣은 지시문
    B = {}
    for scene in ("thick", "thin"):
        for stage, cond in (("first_cut_before_push", lambda r: r["line"] == 0 and r["phase"] in ("approach", "start", "tilt")),
                            ("second_cut_before_push", lambda r: r["line"] == 1 and r["phase"] in ("lift", "move", "tilt"))):
            sel = [r for r in rows if r["kind"] == scene and cond(r)]
            if not sel:
                continue
            own = np.array([r["pred_aim"] for r in sel])
            oth = np.array([r["swap_aim"] for r in sel])
            gt = np.array([r["gt_aim"] for r in sel])
            ins_thick, ins_thin = (own, oth) if scene == "thick" else (oth, own)
            tgt = NOMINAL["thick"][0 if stage.startswith("first") else 1], NOMINAL["thin"][0 if stage.startswith("first") else 1]
            thr = 0.5 * (tgt[0] + tgt[1])
            B[f"{scene}_scene/{stage}"] = {
                "n": len(sel), "gt_aim_cm": round(float(gt.mean()), 2),
                "aim_cm_if_told_thick": [round(float(ins_thick.mean()), 2), round(float(ins_thick.std()), 2)],
                "aim_cm_if_told_thin": [round(float(ins_thin.mean()), 2), round(float(ins_thin.std()), 2)],
                "follows_instruction_frac": {"told_thick": round(float((ins_thick > thr).mean()), 3),
                                             "told_thin": round(float((ins_thin < thr).mean()), 3)},
                "threshold_cm": thr, "nominal_cm": {"thick": tgt[0], "thin": tgt[1]}}
    S["B_aim"] = B
    # C: '정하는 순간'만 — 칼이 아직 어디에도 들어가지 않아 지금 자세가 썰 자리를 알려 주지 않는 때
    #    start0 = 첫 프레임(8판씩), start15 = 다가가기 첫 1.5 초, between = 첫 칼질 선을 끝내고 다음 자리로 옮기는 중(lift·move)
    C = {}
    for scene in ("thick", "thin"):
        for stage, cond, li in (("start0", lambda r: r["line"] == 0 and r["frame"] == 0, 0),
                                ("start15", lambda r: r["line"] == 0 and r["phase"] in ("approach", "start") and r["frame"] <= 15, 0),
                                ("between", lambda r: r["line"] == 1 and r["phase"] in ("lift", "move"), 1)):
            sel = [r for r in rows if r["kind"] == scene and cond(r)]
            if not sel:
                continue
            own = np.array([r["pred_aim"] for r in sel])
            oth = np.array([r["swap_aim"] for r in sel])
            ins_thick, ins_thin = (own, oth) if scene == "thick" else (oth, own)
            thr = 0.5 * (NOMINAL["thick"][li] + NOMINAL["thin"][li])
            C[f"{scene}_scene/{stage}"] = {
                "n": len(sel), "gt_aim_cm": round(float(np.mean([r["gt_aim"] for r in sel])), 2),
                "aim_cm_if_told_thick": [round(float(ins_thick.mean()), 2), round(float(ins_thick.std()), 2)],
                "aim_cm_if_told_thin": [round(float(ins_thin.mean()), 2), round(float(ins_thin.std()), 2)],
                "shift_cm_thick_minus_thin": round(float((ins_thick - ins_thin).mean()), 2),
                "follows_instruction_frac": {"told_thick": round(float((ins_thick > thr).mean()), 3),
                                             "told_thin": round(float((ins_thin < thr).mean()), 3)},
                "threshold_cm": thr, "nominal_cm": {"thick": NOMINAL["thick"][li], "thin": NOMINAL["thin"][li]}}
    S["C_decide"] = C
    S["phases"] = dict(collections.Counter(r["phase"] for r in rows))
    return S


def plot(rows, out, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    eps = sorted({(r["kind"], r["ep"]) for r in rows})
    n = len(eps)
    cols = 4
    fig, axs = plt.subplots((n + cols - 1) // cols, cols, figsize=(4.2 * cols, 2.6 * ((n + cols - 1) // cols)), squeeze=False)
    for ax, (kind, ep) in zip(axs.ravel(), eps):
        sel = sorted([r for r in rows if r["ep"] == ep], key=lambda r: r["frame"])
        t = np.array([r["frame"] for r in sel]) / 10
        told_thick = [r["pred_aim"] if kind == "thick" else r["swap_aim"] for r in sel]
        told_thin = [r["swap_aim"] if kind == "thick" else r["pred_aim"] for r in sel]
        ax.plot(t, [r["gt_aim"] for r in sel], color="0.3", lw=2.2, label="data")
        ax.plot(t, told_thick, color="#c0392b", lw=1, label="told thick")
        ax.plot(t, told_thin, color="#2471a3", lw=1, label="told thin")
        for y in NOMINAL["thick"]:
            ax.axhline(y, color="#c0392b", ls=":", lw=0.7)
        for y in NOMINAL["thin"]:
            ax.axhline(y, color="#2471a3", ls=":", lw=0.7)
        ax.set_ylim(-2, 10)
        ax.set_title(f"{ep} ({kind} scene)", fontsize=9)
        ax.set_xlabel("time (s)", fontsize=8)
        ax.set_ylabel("aim (cm from left end)", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    axs[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{tag}: where the predicted 5 s chunk aims (lowest blade point), per held-out episode", fontsize=10)
    fig.tight_layout()
    p = out / f"aim_{tag}.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--split", default=str(ROOT / "data/lerobot/tofu_gs_v2/split_v2.json"))
    ap.add_argument("--src", default=str(ROOT / "data/tofu_gs/episodes_v2_keep"))
    ap.add_argument("--every", type=int, default=3, help="묶음 50 틱 중 몇 틱마다 FK(0·…·49 와 9·24·49 포함)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(a.split).read_text())
    ks = sorted(set(range(0, 50, a.every)) | {0, 9, 24, 49})
    sp = out / "summary.json"
    allres = json.loads(sp.read_text()) if sp.exists() else {}      # 앞서 분석한 체크포인트는 남겨 둠
    for p in a.npz:
        tag = Path(p).stem
        info, rows = analyse(p, out, split, Path(a.src), ks)
        S = summarise(rows, ks)
        S["info"] = info
        allres[tag] = S
        (out / f"rows_{tag}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        fig = plot(rows, out, tag)
        print(json.dumps({tag: {k: v for k, v in S.items() if k != "phases"}}, ensure_ascii=False, indent=1))
        print("그림", fig)
    (out / "summary.json").write_text(json.dumps(allres, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
