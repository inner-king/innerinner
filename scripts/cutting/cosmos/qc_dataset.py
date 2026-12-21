"""Cosmos 학습 데이터 자세한 점검(10-15, 로컬). Colab 에서 받은 세트 폴더의 작업마다, 시뮬 물체 번호 지도(data/cosmos/epNNN/seg_ids.npz)로
칼자국(오이 조각 사이 경계)·칼·오이 윤곽·로봇의 재현율(r3 = 결과 윤곽이 3화소(960 폭) = 정책 화면 약 1mm 안)을 잰다.
check_outputs.py(1·2차 시험 점검)와 같은 계산이고, 비교 기준은 '해상도만 낮췄을 때의 상한'(같은 줄이기·자르기를 시뮬에 한 것)이다.

판정(제안, reports/15 숫자로 정함): 상한 대비 비율 = 결과 r3 / 상한 r3.
- 구조 지표 = 칼자국(경계 화소가 영상 전체 3000 이상일 때) 아니면 오이 윤곽(0.5cm 처럼 조각이 바로 떨어져 칼자국이 적은 시연).
- 구조 또는 칼 비율 < 0.75 → fail(학습에서 뺌), < 0.90 → check(눈으로), 그 밖 ok.
- 근거: Nano 윤곽만 1.00·1.05 / 2.5 480p 0.99·0.99 / 보정 전 입력 2.5 0.70(칼자국을 1~3mm 옆에 그림) / 256 판 0.67(깨짐).
지표가 보지 않는 것: 색·재질이 실물 같은지, 지어낸 물건이 해가 되는지 → sheet_check.jpg 를 눈으로.

  ~/miniconda3/envs/cutsim/bin/python -I scripts/cutting/cosmos/qc_dataset.py --gen data/cosmos_dataset/v2_nano_edge480_s35 [--every 2]
결과: <gen>/qc/qc.json(작업별 숫자·판정), qc_summary.md(표), sheet_check.jpg(check·fail 과 겉모습마다 하나)
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos_dataset as DS  # noqa: E402
from check_outputs import KINDS, boundary_masks, edge_dist  # noqa: E402

CUT_MIN_PX = 3000
FAIL, CHECK = 0.75, 0.90


def ceiling_frames(sim, cfg):
    """해상도만 낮춘 시뮬(생성 없이 화소만): Cosmos 3 = 등급 크기로 줄이고 가운데 자른 뒤 to_sim 으로 되돌림,
    2.5 = 내부 처리 크기(480 → 640×480, 720 → 960×704)로 줄였다가 입력 크기로 되돌림."""
    H, W = sim[0].shape[:2]
    out = []
    for f in sim:
        if cfg["model"] == "nano":
            w, h = DS.RES3[cfg["res"]]
            rw, rh, top, left = DS.cover_geometry((W, H), (w, h))
            g = cv2.resize(f, (rw, rh), interpolation=cv2.INTER_AREA)[top:top + h, left:left + w]
            out.append(DS.to_sim(g, (W, H)))
        else:
            w, h = {"480": (640, 480), "720": (960, 704)}[cfg["res"]]
            out.append(cv2.resize(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR))
    return out


def scores(frames, B, idx, shift=0):
    hit, tot = dict.fromkeys(KINDS, 0), dict.fromkeys(KINDS, 0)
    for fr, t in zip(frames, idx):
        d = edge_dist(np.roll(fr, shift, axis=1) if shift else fr)
        for k in KINDS:
            m = B[t][k]
            n = int(m.sum())
            if n:
                tot[k] += n
                hit[k] += int((d[m] <= 3).sum())
    return {k: (round(hit[k] / tot[k], 3) if tot[k] else None) for k in KINDS}, tot


def judge(g, c, px):
    """(판정, 구조 지표 이름, 구조 비율, 칼 비율, 이유)"""
    key = "cut" if px["cut"] >= CUT_MIN_PX else "cucumber"
    ratio = lambda k: round(g[k] / c[k], 3) if g.get(k) is not None and c.get(k) else None      # noqa: E731
    rs, rk = ratio(key), ratio("knife")
    worst = min(x for x in (rs, rk) if x is not None) if (rs or rk) else None
    if worst is None:
        return "check", key, rs, rk, "지표를 못 잼"
    label = "fail" if worst < FAIL else ("check" if worst < CHECK else "ok")
    why = "" if label == "ok" else f"{'구조(' + key + ')' if rs == worst else '칼'} 상한 대비 {worst}"
    return label, key, rs, rk, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="Colab 세트 폴더(videos/, jobs/, config.json)")
    ap.add_argument("--inputs", default=str(ROOT / "data/cosmos"), help="시뮬 입력(epNNN/rgb.mp4·seg_ids.npz·meta.json)")
    ap.add_argument("--every", type=int, default=2, help="몇 프레임마다 잴지")
    ap.add_argument("--only", default="", help="이 작업 이름만(쉼표)")
    args = ap.parse_args()
    gen, inp = Path(args.gen), Path(args.inputs)
    cfg = json.loads((gen / "config.json").read_text())
    recs = DS.load_records(gen)
    names = [n for n, r in sorted(recs.items()) if r["status"] == "success" and (not args.only or n in args.only.split(","))]
    out = gen / "qc"
    out.mkdir(exist_ok=True)
    old = json.loads((out / "qc.json").read_text()) if (out / "qc.json").exists() else {}
    res, cache = {}, {}
    for i, n in enumerate(names):
        r = recs[n]
        v = gen / "videos" / f"{n}.mp4"
        if n in old and old[n].get("video_bytes") == v.stat().st_size and old[n].get("every") == args.every:
            res[n] = old[n]
            continue
        ed = inp / f"ep{r['ep']:03d}"
        if not (ed / "seg_ids.npz").exists():
            res[n] = {"label": "check", "why": f"{ed}/seg_ids.npz 없음 — 점검 못 함"}
            continue
        if r["ep"] not in cache:                        # 시연마다 한 번: 경계·시뮬·상한
            meta = json.loads((ed / "meta.json").read_text())
            piece0 = min(int(k) for k, v_ in meta["classes"].items() if v_.startswith("cucumber"))
            ids = np.load(ed / "seg_ids.npz")["ids"]
            idx = list(range(0, len(ids), args.every))
            B = {t: boundary_masks(ids[t], piece0) for t in idx}
            sim, _ = DS.read_frames(ed / "rgb.mp4", args.every)
            sim_s, px = scores(sim, B, idx)
            ceil_s, _ = scores(ceiling_frames(sim, cfg), B, idx)
            cache = {r["ep"]: (idx, B, sim_s, ceil_s, px, (sim[0].shape[1], sim[0].shape[0]))}
        idx, B, sim_s, ceil_s, px, wh = cache[r["ep"]]
        g_raw, nframes = DS.read_frames(v, args.every)
        g = [DS.to_sim(f, wh) for f in g_raw[:len(idx)]]
        gen_s, _ = scores(g, B, idx)
        sh_s, _ = scores(g, B, idx, shift=10)
        label, key, rs, rk, why = judge(gen_s, ceil_s, px)
        if nframes < r["frames"]:
            label, why = "fail", f"프레임 {nframes} < {r['frames']}"
        res[n] = {"ep": r["ep"], "look": r["look"], "set": r["set"], "label": label, "why": why, "struct": key, "struct_ratio": rs,
                  "knife_ratio": rk, "gen": gen_s, "ceiling": ceil_s, "sim": sim_s, "shift10": sh_s, "px": px, "frames": nframes,
                  "quick": r.get("qc", {}).get("edge_recall_r3"), "video_bytes": v.stat().st_size, "every": args.every}
        print(f"[{i + 1}/{len(names)}] {n}: {label} {why} | 칼자국 {gen_s['cut']}(상한 {ceil_s['cut']}, 옮김 {sh_s['cut']}) "
              f"칼 {gen_s['knife']}({ceil_s['knife']}) 오이 {gen_s['cucumber']}({ceil_s['cucumber']})", flush=True)
        (out / "qc.json").write_text(json.dumps(res | {k: v_ for k, v_ in old.items() if k not in res and k in names}, indent=1, ensure_ascii=False))
    (out / "qc.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    cnt = Counter(x["label"] for x in res.values())
    lines = [f"# {gen.name} 점검 ({len(res)}개): {dict(cnt)}", "",
             f"판정: 구조(칼자국, 경계 {CUT_MIN_PX}화소 미만이면 오이 윤곽)·칼의 '해상도 상한 대비 비율'이 {FAIL} 미만 fail, {CHECK} 미만 check.", "",
             "| 겉모습 | 개수 | ok | check | fail | 구조 비율 중앙 | 칼 비율 중앙 |", "|---|---|---|---|---|---|---|"]
    for lk in sorted({x.get("look") for x in res.values() if x.get("look")}):
        xs = [x for x in res.values() if x.get("look") == lk]
        c = Counter(x["label"] for x in xs)
        med = lambda k: round(float(np.median([x[k] for x in xs if x.get(k) is not None])), 3) if any(x.get(k) for x in xs) else None  # noqa: E731
        lines.append(f"| {lk} | {len(xs)} | {c['ok']} | {c['check']} | {c['fail']} | {med('struct_ratio')} | {med('knife_ratio')} |")
    lines += ["", "| 작업 | 판정 | 이유 | 칼자국 r3(상한) | 칼 r3(상한) | 오이 r3(상한) | 빠른 점검 |", "|---|---|---|---|---|---|---|"]
    for n, x in sorted(res.items(), key=lambda kv: (kv[1]["label"] == "ok", kv[0])):
        if "gen" in x:
            lines.append(f"| {n} | {x['label']} | {x['why']} | {x['gen']['cut']}({x['ceiling']['cut']}) | {x['gen']['knife']}({x['ceiling']['knife']}) | "
                         f"{x['gen']['cucumber']}({x['ceiling']['cucumber']}) | {x['quick']} |")
    (out / "qc_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len({x.get('look') for x in res.values()}) + 2]))
    bad = [recs[n] | {"qc": {"edge_recall_r3": f"{res[n]['label']} {res[n].get('struct_ratio')}"}} for n in res if res[n]["label"] != "ok"]
    seen, one = set(), []
    for n in res:
        if res[n]["label"] == "ok" and recs[n]["look"] not in seen:
            seen.add(recs[n]["look"])
            one.append(recs[n] | {"qc": {"edge_recall_r3": f"ok {res[n].get('struct_ratio')}"}})
    p = DS.sheet(bad[:12] + one, gen, out / "sheet_check.jpg", {r["ep"]: inp / f"ep{r['ep']:03d}" for r in recs.values()})
    print(f"→ {out / 'qc.json'}, {out / 'qc_summary.md'}, {p}")


if __name__ == "__main__":
    main()
