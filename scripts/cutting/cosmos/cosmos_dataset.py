"""Colab 에서 Cosmos 로 VLA 학습 데이터(front 카메라 실사판)를 많이 만든다(10-15). 노트북 cosmos_dataset_colab.ipynb 가 부른다.

설치·실행 명령은 1·2차 시험(reports/15)에서 Colab A100 으로 확인한 cosmos_colab.py 를 그대로 쓰고, 여기서는 '많이·이어서·점검하며'를 더한다.
- 작업 = (시연, 겉모습) 하나, 이름 ep011_blue. 결과: Drive dataset/<세트>/videos/<작업>.mp4 + jobs/<작업>.json(설정·씨앗·시간·점검).
  <세트> = 모델·조건·해상도·단계(예: v2_nano_edge480_s35). 설정이 다른 결과는 다른 폴더라 섞이지 않는다.
- 이어 하기: Drive 에 영상과 성공 기록이 있으면 건너뛴다 → 런타임이 끊겨도 셀을 다시 돌리면 이어진다.
- 실패: Cosmos 3 는 --keep-going(하나가 실패해도 다음으로). 실패한 작업은 뒤로 미뤄 한 번 더, 두 번 실패하면 기록만 남기고 건너뛴다.
  20분 동안 로그가 한 줄도 없으면 멈춘 것으로 보고 프로세스를 끝낸다.
- 멈추기: Drive 세트 폴더에 STOP 파일을 만들면 지금 묶음이 끝난 뒤 멈춘다. max_hours 가 지나면 새 묶음을 시작하지 않는다.
- 빠른 점검(Colab): 시뮬 RGB 윤곽(Canny) 화소 가운데 결과 윤곽이 3화소(960 폭) 안에 있는 비율. 10-15 기존 결과로 잼:
  좋은 결과 0.89~0.92, 겉모습을 크게 바꾼 free_lab 0.79, 깨진 256 판 0.56, 10화소 옮김 0.50 → 0.80 이상 ok, 0.65~0.80 check(눈으로), 미만 fail.
  칼자국·칼 자리는 로컬 qc_dataset.py(물체 번호 지도 사용)에서 잰다.
- 안전 필터는 켠 채(필터 모델만 CPU 로). 라이선스: Transfer2.5 = NVIDIA Open Model License(2.1: 필터를 끄면 권리 종료),
  Cosmos 3 = OpenMDW-1.1(결과물 사용·공유에 제한 없음, 모델을 배포할 때만 고지 유지).
"""
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

import cosmos_colab as CC
import looks as LK

# 조건 묶음. 가중치는 1·2차 시험 그대로(nano edge = A3, nano multi = A1, t25 sim = sim_home, t25 auto = auto_home)
HINTS = {
    ("nano", "edge"): {"edge": {"weight": 1.0, "preset_edge_threshold": "medium"}},
    ("nano", "multi"): {"edge": {"weight": 1.0, "preset_edge_threshold": "medium"}, "blur": {"weight": 0.1, "preset_blur_strength": "medium"},
                        "depth": {"control_path": "depth.mp4", "weight": 0.2}, "seg": {"control_path": "seg.mp4", "weight": 0.3}},
    ("t25", "sim"): {"depth": {"control_path": "depth.mp4", "control_weight": 0.2}, "seg": {"control_path": "seg.mp4", "control_weight": 0.3},
                     "edge": {"control_weight": 1.0}, "vis": {"control_weight": 0.1}},
    ("t25", "auto"): {"edge": {"control_weight": 1.0}, "vis": {"control_weight": 0.5}},
}
RES3 = {"480": (736, 544), "720": (1104, 832)}          # Cosmos 3 의 4:3 등급별 생성 크기(make_specs3 와 같음)
# A100 80GB 실측(10-15, reports/15 4장): 영상 하나의 준비·저장까지 포함. ("frame", 초/프레임) 또는 ("chunk", 초/93프레임 묶음)
RATE = {("nano", "edge", "480", 35): ("frame", 1.31), ("nano", "multi", "480", 35): ("frame", 3.68),
        ("t25", "sim", "480", 35): ("chunk", 171), ("t25", "sim", "480", 20): ("chunk", 99),
        ("t25", "auto", "480", 35): ("chunk", 138), ("t25", "sim", "720", 35): ("chunk", 645)}
H100 = 0.6                                               # H100 은 A100 의 약 0.6배 시간(추정 — 공식 표·1차 실측 비교, H100 에서 잰 적 없음)
QC_OK, QC_CHECK = 0.80, 0.65
CONTENT = Path(os.environ.get("COSMOS_CONTENT", "/content"))   # Colab 작업 폴더(로컬 흐름 시험 때만 바꿈)
MIN_GPU = {"nano": 40, "t25": 70}                        # GB. Nano 공식 32GB(우리는 80GB 에서만 돌려 봄), 2.5 공식 65.4GB
NEED_ACCESS = {"nano": ["nvidia/Cosmos-Guardrail1"], "t25": list(CC.GATED)}   # 사용 동의가 필요한 저장소(Cosmos3-Nano 는 동의 불필요)


def check_gpu(model):
    """GPU 메모리 확인. Nano 는 40GB 이상이면 돌리되 80GB 가 아니면 경고(40GB 에서는 안 돌려 봄 — 긴 시연(211프레임)에서 모자랄 수 있음)."""
    g = CC.gpu_info()
    if g is None:
        raise RuntimeError("GPU 가 없습니다. 런타임 유형을 H100 또는 A100 으로 바꾸세요.")
    extra, py = CC.cuda_choice(g["driver"])
    print(f"GPU {g['name']} {g['mem_gb']}GB, 드라이버 {g['driver']} → 설치 판 {extra}·파이썬 {py}")
    if g["mem_gb"] < MIN_GPU[model]:
        raise RuntimeError(f"GPU 메모리 {g['mem_gb']}GB < {MIN_GPU[model]}GB ({model}). A100 80GB 또는 H100 으로 바꾸세요.")
    if g["mem_gb"] < 70:
        print("⚠️ 80GB 가 아닌 GPU 입니다. 1·2차 시험은 A100 80GB 에서만 했습니다. 메모리 부족(out of memory)이 나면 런타임을 바꾸세요.")
    return g


def check_access(token, model):
    """이 모델에 필요한 사용 동의 저장소에 토큰 계정이 접근할 수 있는지(파일 머리만 요청)."""
    import urllib.error
    import urllib.request
    ok = True
    for repo in NEED_ACCESS[model]:
        req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{CC.GATED[repo]}", method="HEAD",
                                     headers={"Authorization": f"Bearer {token}"})
        try:
            code = urllib.request.urlopen(req, timeout=30).status
        except urllib.error.HTTPError as e:
            code = e.code
        good = code in (200, 302, 307)
        ok &= good
        print(f"{'✅' if good else '🔴'} {repo} ({code})" + ("" if good else f" → https://huggingface.co/{repo} 에서 로그인 후 사용 동의"))
    return ok


def config(model="nano", control="edge", res="480", steps=None, src_tag="v2"):
    """세트 설정. 이름에 모델·조건·해상도·단계가 들어가 설정이 다른 결과가 섞이지 않는다."""
    if (model, control) not in HINTS:
        raise ValueError(f"없는 조합 {model}/{control}. 있는 것: {sorted(HINTS)}")
    if model == "nano" and res not in RES3:
        raise ValueError("Cosmos 3 해상도는 480 또는 720")
    steps = int(steps or (35 if model == "nano" else 20))
    c = {"name": f"{src_tag}_{model}_{control}{res}_s{steps}", "model": model, "control": control, "res": res, "steps": steps,
         "guidance": 3.0, "hints": HINTS[(model, control)], "src_tag": src_tag}
    if model == "nano":
        c |= {"checkpoint": "Cosmos3-Nano", "framework_commit": CC.FW_COMMIT, "control_guidance": 1.5, "shift": 10.0}
    else:
        c |= {"checkpoint": "Cosmos-Transfer2.5-2B", "commit": CC.COMMIT}
    return c


def gen_size(cfg, sim_wh=(960, 720)):
    """생성 영상 크기: Cosmos 3 = 등급 크기(가운데 자름), 2.5 = 입력 크기 그대로(keep_input_resolution)."""
    return RES3[cfg["res"]] if cfg["model"] == "nano" else tuple(sim_wh)


# ── 화면 좌표 되돌리기 ──────────────────────────────────────────────────────────────────────────────────────────────

def cover_geometry(src_wh, dst_wh):
    """cosmos_framework inference/vision._resize_and_center_crop 와 같은 계산(커밋 7cfaf78 에서 읽음): 비율 지켜 dst 를 덮게 키운 크기
    (올림)와 가운데 자르기 시작점(반올림). 960×720 → 480 등급 736×544: 736×552 로 줄인 뒤 위 4줄·아래 4줄을 자른다."""
    (sw, sh), (dw, dh) = src_wh, dst_wh
    s = max(dw / sw, dh / sh)
    rw, rh = math.ceil(s * sw), math.ceil(s * sh)
    return rw, rh, int(round((rh - dh) / 2.0)), int(round((rw - dw) / 2.0))


def to_sim(frame, sim_wh=(960, 720)):
    """생성 영상 한 장 → 시뮬 화면 좌표(sim_wh). Cosmos 3 의 '줄이고 가운데 자르기'를 화소 중심 기준으로 정확히 거꾸로 한다
    (check_outputs.fit_to_sim 은 반올림 때문에 최대 0.5화소 어긋남). 잘려 나간 위아래(480 등급: 960×720 기준 약 5화소 = 정책 화면 약 2줄)는
    가장자리를 늘여 채운다. 비율이 같으면 크기만 바꾼다(2.5 는 이미 입력 크기라 그대로)."""
    import cv2
    h, w = frame.shape[:2]
    sw, sh = sim_wh
    if (w, h) == (sw, sh):
        return frame
    if abs(w / h - sw / sh) < 1e-3:
        return cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA if w > sw else cv2.INTER_LINEAR)
    rw, rh, top, left = cover_geometry((sw, sh), (w, h))
    ax, ay = rw / sw, rh / sh
    M = np.array([[ax, 0, 0.5 * ax - 0.5 - left], [0, ay, 0.5 * ay - 0.5 - top]], np.float32)   # 시뮬 화소 → 생성 화소
    return cv2.warpAffine(frame, M, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def read_frames(path, every=1, limit=None):
    """RGB 프레임 목록(every 번째마다). limit 프레임까지."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    out, i = [], 0
    while limit is None or i < limit:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return out, i


def _edges(rgb):
    import cv2
    return cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0), 50, 150) > 0


def quick_qc(sim_path, gen_path, frames, every=5, r=3):
    """빠른 점검: 프레임 수, 시뮬 윤곽 재현율(r 화소, 시뮬 960×720 좌표), 밝기 평균·표준편차(검은 화면·한 색 화면 잡기)."""
    import cv2
    sim, _ = read_frames(sim_path, every)
    gen, n = read_frames(gen_path, every)
    if not gen:
        return {"label": "fail", "why": "영상을 못 읽음", "frames": 0}
    sh, sw = sim[0].shape[:2]
    gsize = list(gen[0].shape[1::-1])
    hit = tot = 0
    for s, g in zip(sim, gen):
        e = _edges(s)
        d = cv2.distanceTransform((~_edges(to_sim(g, (sw, sh)))).astype(np.uint8), cv2.DIST_L2, 3)
        tot, hit = tot + int(e.sum()), hit + int((d[e] <= r).sum())
    rec = round(hit / max(tot, 1), 3)
    lum = np.stack([cv2.cvtColor(g, cv2.COLOR_RGB2GRAY) for g in gen]).astype(np.float32)
    q = {"frames": n, "size": gsize, "edge_recall_r3": rec, "lum_mean": round(float(lum.mean()), 1), "lum_std": round(float(lum.std()), 1)}
    if n < frames:
        q |= {"label": "fail", "why": f"프레임 {n} < 시뮬 {frames}"}
    elif q["lum_std"] < 8:
        q |= {"label": "fail", "why": "거의 한 색 화면"}
    else:
        q["label"] = "ok" if rec >= QC_OK else ("check" if rec >= QC_CHECK else "fail")
    return q


# ── 입력·작업 목록 ─────────────────────────────────────────────────────────────────────────────────────────────────

def unpack_inputs(src_dir, dst=None):
    """Drive 의 cosmos_ds_*.zip 을 모두 푼다(이미 푼 시연은 건너뜀). 도우미 코드 묶음(cosmos_ds_code.zip)은 노트북이 먼저 푼다."""
    import zipfile
    src_dir, dst = Path(src_dir), Path(dst or CONTENT / "cosmos_ds_in")
    dst.mkdir(parents=True, exist_ok=True)
    zips = sorted(src_dir.glob("cosmos_ds_inputs_*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as f:
            names = f.namelist()
            eps = sorted({n.split("/")[0] for n in names if n.startswith("ep")})
            todo = [e for e in eps if not (dst / e / "meta.json").exists()]
            if todo:
                f.extractall(dst, [n for n in names if n.split("/")[0] in todo])
            print(f"{z.name}: 시연 {len(eps)}개(새로 푼 것 {len(todo)})")
    found = {int(p.name[2:5]): p for p in sorted(dst.glob("ep[0-9][0-9][0-9]")) if (p / "meta.json").exists() and (p / "rgb.mp4").exists()}
    print(f"입력 시연 {len(found)}개: {sorted(found)[:12]}{' …' if len(found) > 12 else ''}")
    return found


def load_episodes(path):
    """episodes.json(로컬 dataset_inputs.py pack 이 만듦): 2판 시연 목록·나눔(train/held)·프레임·지시문."""
    d = json.loads(Path(path).read_text())
    return {int(e["ep"]): e for e in d["episodes"]}, d


def _job(cfg, e, look, in_dir, steps=None):
    n = int(e["frames"])
    return {"name": f"ep{e['ep']:03d}_{look}", "ep": int(e["ep"]), "look": look, "seed": LK.seed_of(e["ep"], look), "frames": n,
            "fps": float(e.get("fps", 25.0)), "set": e["set"], "task": e.get("task"), "in_dir": str(in_dir), "cfg": cfg["name"]}


def make_jobs(cfg, episodes, inputs, sets=("train", "held"), looks=LK.TRAIN_LOOKS, k=1, held_extra=()):
    """나눔(set)마다 따로 고르게 배정(looks.assign_table) → 작업 목록. 입력이 아직 없는 시연은 빼고 알려 준다.
    held_extra: 시험용(held) 시연마다 배정 겉모습에 더해 이 겉모습들로도 만든다(학습에 없는 겉모습 시험, 10-24)."""
    jobs, missing = [], []
    for s in sets:
        eps = sorted(ep for ep, e in episodes.items() if e["set"] == s)
        table = LK.assign_table(looks, eps, k)
        for ep in eps:
            if ep not in inputs:
                missing.append(ep)
                continue
            extra = [lk for lk in held_extra if lk not in table[ep]] if s == "held" else []
            jobs += [_job(cfg, episodes[ep], lk, inputs[ep]) for lk in table[ep] + extra]
    if missing:
        print(f"⚠️ 입력이 아직 없는 시연 {len(missing)}개는 뺐다(올린 뒤 2번 셀부터 다시): {missing[:15]}{' …' if len(missing) > 15 else ''}")
    return jobs


def pilot_eps(episodes):
    """시험 묶음 시연: ep011(2cm, 1·2차 시험과 같은 시연) + 학습용 첫 0.5cm·첫 사선·가장 긴 시연. 2판 = 11, 0, 36, 51(211프레임).
    로컬 dataset_inputs.py 가 이 시연들을 먼저 만든다."""
    train = sorted(ep for ep, e in episodes.items() if e["set"] == "train")
    first = lambda f: next((ep for ep in train if f(episodes[ep])), None)      # noqa: E731
    eps = [11, first(lambda e: "0.5 cm" in (e.get("task") or "")), first(lambda e: e.get("diagonal")),
           max(train, key=lambda ep: episodes[ep]["frames"])]
    return [ep for i, ep in enumerate(eps) if ep is not None and ep in episodes and ep not in eps[:i]]


def pilot_jobs(cfg, episodes, inputs, looks=LK.TRAIN_LOOKS, k=1, held_extra=()):
    """시험 묶음 작업: ep011 × 겉모습 전부(held_extra 포함 — 시험용에만 쓰는 겉모습도 사진으로 먼저 본다) + 나머지 시험 시연은 배정된 겉모습 하나.
    배정된 겉모습 작업은 본 실행과 이름이 같아 본 실행에서 다시 만들지 않는다. 입력이 없는 시연은 뺀다."""
    train = sorted(ep for ep, e in episodes.items() if e["set"] == "train")
    table = LK.assign_table(looks, train, k)
    picks = []
    for ep in pilot_eps(episodes):
        if ep not in inputs:
            print(f"⚠️ 시험 묶음 시연 ep{ep:03d} 입력이 없어 뺐다")
            continue
        picks += [(ep, lk) for lk in (list(looks) + [x for x in held_extra if x not in looks] if ep == 11 else table[ep][:1])]
    return [_job(cfg, episodes[ep], lk, inputs[ep]) for ep, lk in picks]


def plan(stage, model, control, res, steps, episodes, inputs, looks=LK.TRAIN_LOOKS, k=1, sets=("train", "held"), steps_test=None, tag="v2",
         held_extra=()):
    """[(세트 설정, 작업 목록), …]. pilot: 시험 묶음 + (steps_test 를 주면) ep011 배정 겉모습을 그 단계 수로 한 번 더(다른 세트 폴더).
    full: 나눔별 전체."""
    cfg = config(model, control, res, steps, tag)
    if stage == "pilot":
        out = [(cfg, pilot_jobs(cfg, episodes, inputs, looks, k, held_extra))]
        if steps_test and int(steps_test) != cfg["steps"] and 11 in inputs:
            cs = config(model, control, res, steps_test, tag)
            train = sorted(ep for ep, e in episodes.items() if e["set"] == "train")
            out.append((cs, [_job(cs, episodes[11], LK.assign_table(looks, train, k)[11][0], inputs[11])]))
        return out
    if stage == "full":
        return [(cfg, make_jobs(cfg, episodes, inputs, sets, looks, k, held_extra))]
    raise ValueError("stage 는 pilot 또는 full")


def estimate_min(cfg, jobs, gpu_name=""):
    """(예상 생성 시간(분), 실측 조합인지). 잰 적 없는 조합은 같은 조건의 35단계·480 실측에서 단계 수(비례)·720(3.6배, 2.5 실측 비율)로 늘린 추정."""
    m, c, res, steps = key = (cfg["model"], cfg["control"], cfg["res"], cfg["steps"])
    if key in RATE:
        kind, v = RATE[key]
    else:
        kind, v = RATE.get((m, c, res, 35)) or RATE.get((m, c, "480", 35)) or ("frame", 1.31)
        v *= steps / 35 * (3.6 if res == "720" and (m, c, "720", 35) not in RATE else 1.0)
    units = sum(j["frames"] for j in jobs) if kind == "frame" else sum(max(1, math.ceil((j["frames"] - 1) / 92)) for j in jobs)
    return units * v * (H100 if "H100" in (gpu_name or "") else 1.0) / 60, key in RATE


# ── 기록(Drive) ────────────────────────────────────────────────────────────────────────────────────────────────────

def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def _copy(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def ds_dir(drive_root, cfg):
    return Path(drive_root) / "dataset" / cfg["name"]


def prepare_ds(drive_root, cfg, looks, k, stage=None, held_extra=()):
    """Drive 세트 폴더 + config.json. 같은 이름 폴더에 다른 설정이 있으면 멈춘다(섞임 방지). looks·k·stage 는 실행 기록(runs)에 남긴다 —
    로컬 build_lerobot_cosmos.py 가 마지막 full 실행의 looks·k 로 배정표를 다시 만들어, 배정된 작업만 데이터셋에 넣는다."""
    d = ds_dir(drive_root, cfg)
    f = d / "config.json"
    keys = ("model", "control", "res", "steps", "guidance", "hints", "checkpoint")
    if f.exists():
        old = json.loads(f.read_text())
        diff = [k_ for k_ in keys if old.get(k_) != cfg.get(k_)]
        if diff:
            raise RuntimeError(f"{d} 에 설정이 다른 결과가 있습니다({diff}). 세트 이름을 바꾸거나 폴더를 옮기세요.")
        runs = old.get("runs", [])
    else:
        runs = []
    runs.append({"utc": time.strftime("%Y-%m-%d %H:%M"), "stage": stage, "looks": list(looks), "k": k, "held_extra": list(held_extra),
                 "gpu": CC.gpu_info()})
    _write_json(f, cfg | {"looks_ref": {lk: LK.LOOKS[lk] for lk in list(looks) + list(held_extra)}, "runs": runs})
    return d


def load_records(d):
    recs = {}
    for p in sorted((Path(d) / "jobs").glob("*.json")):
        try:
            recs[p.stem] = json.loads(p.read_text())
        except Exception:
            pass
    return recs


def todo(jobs, d, retry_failed=False, max_attempts=2):
    """Drive 기록을 보고 아직 안 된 작업만. 두 번 실패한 것은 retry_failed 가 아니면 뺀다."""
    recs = load_records(d)
    out, done, gave_up = [], 0, []
    for j in jobs:
        r = recs.get(j["name"])
        if r and r.get("status") == "success" and (Path(d) / "videos" / f"{j['name']}.mp4").exists():
            done += 1
        elif r and r.get("status") == "error" and r.get("attempts", 0) >= max_attempts and not retry_failed:
            gave_up.append(j["name"])
        else:
            out.append(j | {"attempts": (r or {}).get("attempts", 0) if (r or {}).get("status") == "error" else 0})
    print(f"작업 {len(jobs)}개: 끝남 {done}, 남음 {len(out)}, 두 번 실패해 뺀 것 {len(gave_up)}{' ' + str(gave_up[:6]) if gave_up else ''}")
    return out


# ── 설정 파일(spec) ────────────────────────────────────────────────────────────────────────────────────────────────

def write_spec(cfg, j):
    """입력 폴더 안에 spec 을 쓴다(경로는 spec 파일 기준 상대 경로 — 1·2차와 같은 방식). 돌려주는 값: (spec 경로, spec, 글 설명)."""
    d = Path(j["in_dir"])
    base = f"ds_{cfg['name']}_{j['name']}"
    if cfg["model"] == "nano":
        prompt = LK.prompt3(j["look"], j["frames"], j["fps"], RES3[cfg["res"]], j.get("task"))
        (d / f"{base}_prompt.json").write_text(json.dumps(prompt, indent=1, ensure_ascii=False))
        spec = {"name": j["name"], "model_mode": "video2video", "resolution": cfg["res"], "aspect_ratio": "4,3",
                "num_frames": j["frames"], "fps": j["fps"], "num_steps": cfg["steps"], "seed": j["seed"], "guidance": cfg["guidance"],
                "control_guidance": cfg["control_guidance"], "shift": cfg["shift"],
                "num_video_frames_per_chunk": j["frames"], "num_conditional_frames": 1, "num_first_chunk_conditional_frames": 0,
                "share_vision_temporal_positions": True, "negative_metadata_mode": "none", "negative_prompt_keep_metadata": False,
                "prompt_path": f"{base}_prompt.json", "vision_path": "rgb.mp4", **cfg["hints"], "emphasize_control_in_prompt": False}
    else:
        prompt = LK.prompt25(j["look"], j.get("task"))
        spec = {"name": j["name"], "prompt": prompt, "video_path": "rgb.mp4", "guidance": int(cfg["guidance"]), "seed": j["seed"],
                **cfg["hints"], "resolution": cfg["res"], "num_steps": cfg["steps"]}
    p = d / f"{base}.json"
    p.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    return p, spec, prompt


# ── 실행 ───────────────────────────────────────────────────────────────────────────────────────────────────────────

START = {"nano": re.compile(r"Saved sample args to '.*/([^/']+)/sample_args\.json'"), "t25": re.compile(r"Processing sample (\S+)")}
SAVED25 = re.compile(r"Generated video saved to (.+)\.mp4")
FAILED3 = re.compile(r"Error generating sample '([^']+)': (.*)")     # --keep-going 일 때 실패한 영상(이때 sample_outputs.json 은 안 생김)
SHOW = ("rror", "Traceback", "out of memory", "uardrail blocked", "Loading checkpoint", "Loaded ", "ownload")


def _command(cfg, inst, spec_files, out_dir, token, hf_home):
    env = os.environ | {"HF_TOKEN": token, "HF_HOME": hf_home, "PYTHONUNBUFFERED": "1"}
    if cfg["model"] == "nano":
        cmd = [inst["py"], "-m", "cosmos_framework.scripts.inference", "--parallelism-preset=latency", "-i", *map(str, spec_files),
               "-o", str(out_dir), "--checkpoint-path", cfg["checkpoint"], "--offload-guardrail-models", "--keep-going"]
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        if inst.get("ld_clear"):
            env["LD_LIBRARY_PATH"] = ""
    else:
        cmd = [inst["py"], "examples/inference.py", "-i", *map(str, spec_files), "-o", str(out_dir)]
        fl = CC._flag(inst["py"], inst["repo"], "offload_guardrail_models")
        cmd += [fl] if fl else []
    return cmd, env


def _finished(cfg, out_dir, name, saved25, errors):
    """(상태, 결과 영상 경로, 메시지). 상태: None(아직) / success / error."""
    out_dir = Path(out_dir)
    if cfg["model"] == "nano":
        so, v = out_dir / name / "sample_outputs.json", out_dir / name / "vision.mp4"
        if not so.exists():
            return ("error", None, errors[name][-400:]) if name in errors else (None, None, None)
        try:
            r = json.loads(so.read_text())
        except Exception:
            return None, None, None                    # 쓰는 중
        if r.get("status", "success") == "success" and v.exists():
            return "success", v, None
        return "error", None, (r.get("message") or "")[-400:]
    v = out_dir / f"{name}.mp4"
    if v.exists() and name in saved25:                 # 저장 완료 줄(Generated video saved to)이 있어야 — 도중에 죽은 반쪽 영상 제외
        return "success", v, None
    return None, None, None


def run(cfg, jobs, inst, token, drive_root, local_root=None, hf_home=None, batch=40,
        max_hours=20.0, max_attempts=2, stall_min=20, sim_wh=(960, 720)):
    """작업을 묶음(batch 개씩 프로세스 하나 — 모델 올리기·첫 영상 준비 약 4분이 묶음마다 듦)으로 돌린다. 끝난 작업은 바로 Drive 로.
    돌려주는 값: 이번에 끝낸(성공·실패) 작업 기록 목록."""
    d = ds_dir(drive_root, cfg)
    local_root, hf_home = Path(local_root or CONTENT / "cosmos_ds_out"), str(hf_home or CONTENT / "hf_cache")
    queue = list(jobs)
    st = {"t0": time.time(), "done": [], "rate": [], "n_all": len(queue)}       # rate: (프레임, 초) — 남은 시간 계산
    est, measured = estimate_min(cfg, queue, (CC.gpu_info() or {}).get("name", ""))
    print(f"=== {cfg['name']}: 작업 {len(queue)}개, 예상 생성 {est / 60:.1f}시간({'실측 기반' if measured else '추정'}) + 묶음마다 약 4분")
    b, fails, stuck = 0, {}, 0                         # fails: 이번 실행에서 작업마다 실패한 횟수
    while queue:
        if (d / "STOP").exists():
            print(f"STOP 파일이 있어 멈춤({d / 'STOP'}). 지우고 다시 돌리면 이어진다.")
            break
        if (time.time() - st["t0"]) / 3600 > max_hours:
            print(f"max_hours {max_hours} 지남 → 새 묶음을 시작하지 않음. 셀을 다시 돌리면 이어진다.")
            break
        cur, queue = queue[:batch], queue[batch:]
        b += 1
        out_dir = Path(local_root) / f"{cfg['name']}_b{b:03d}_{time.strftime('%m%d_%H%M%S')}"
        failed, unstarted = _run_batch(cfg, cur, queue, inst, token, d, out_dir, hf_home, st, stall_min, sim_wh)
        stuck = stuck + 1 if len(unstarted) == len(cur) else 0
        queue = unstarted + queue                      # 시작도 못 한 작업은 순서 그대로 앞에
        for j in failed:
            fails[j["name"]] = fails.get(j["name"], 0) + 1
            if fails[j["name"]] < max_attempts:
                queue.append(j)                        # 한 번 더(뒤로 미룸)
            else:
                print(f"⛔ {j['name']}: 이번 실행에서 {fails[j['name']]}번 실패 → 건너뜀(Drive jobs/{j['name']}.json 에 메시지). "
                      "다시 하려면 RETRY_FAILED = True")
        if stuck >= 2:
            print("⛔ 두 묶음 연속 작업을 하나도 시작하지 못함 → 멈춤. 설치·모델 내려받기·메모리 문제일 수 있다: "
                  f"Drive {d / 'logs'} 의 마지막 로그를 보내 주세요.")
            break
    ok = sum(r["status"] == "success" for r in st["done"])
    print(f"=== 끝: 이번에 {ok}개 성공·{len(st['done']) - ok}개 실패 기록, {(time.time() - st['t0']) / 3600:.2f}시간. 남은 작업 {len(queue)}개")
    return st["done"]


def _run_batch(cfg, cur, rest, inst, token, d, out_dir, hf_home, st, stall_min, sim_wh):
    """묶음 하나: spec 쓰기 → 프로세스 하나로 차례로 생성 → 10초마다 끝난 작업을 찾아 Drive 로 복사·점검·기록.
    돌려주는 값: (실패한 작업, 시작하지 못한 작업)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {}
    for j in cur:
        sp, spec, prompt = write_spec(cfg, j)
        specs[j["name"]] = sp
        _write_json(d / "specs" / f"{j['name']}.json", {"spec": spec, "prompt": prompt})
    cmd, env = _command(cfg, inst, [specs[j["name"]] for j in cur], out_dir, token, hf_home)
    print(f"\n--- 묶음 {out_dir.name}: {len(cur)}개 ({cur[0]['name']} … {cur[-1]['name']})", flush=True)
    log_path = out_dir / "run.log"
    started, saved25, errors, last = {}, set(), {}, [time.time(), ""]
    p = subprocess.Popen(list(map(str, cmd)), cwd=inst["repo"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, start_new_session=True)

    def reader():
        with open(log_path, "w") as log:
            for line in p.stdout:
                log.write(line)
                log.flush()
                last[0], last[1] = time.time(), line.rstrip()
                if m := START[cfg["model"]].search(line):
                    started[m.group(1)] = time.time()
                if m := SAVED25.search(line):
                    saved25.add(Path(m.group(1)).name)
                if m := FAILED3.search(line):
                    errors[m.group(1)] = m.group(2)
                if any(k in line for k in SHOW):
                    print(f"    [{(time.time() - st['t0']) / 60:6.1f}분] {line.rstrip()[:200]}", flush=True)
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    pending = {j["name"]: j for j in cur}
    retry, t_show, t_log, prev_end = [], time.time(), time.time(), time.time()
    try:
        while True:
            exited = p.poll() is not None
            if exited:
                th.join(timeout=30)
            for name in list(pending):
                status, video, msg = _finished(cfg, out_dir, name, saved25, errors)
                if status is None:
                    continue
                j = pending.pop(name)
                sec = time.time() - started.get(name, prev_end)
                prev_end = time.time()
                rec = _record(cfg, j, status, video, msg, sec, d)
                st["done"].append(rec)
                if status == "success":
                    st["rate"].append((j["frames"], sec))
                else:
                    retry.append(j | {"attempts": rec["attempts"]})
                _progress(rec, st, list(pending.values()) + list(rest))
            if exited:
                break
            if time.time() - last[0] > stall_min * 60:
                print(f"⚠️ {stall_min}분 동안 로그가 없어 멈춘 것으로 보고 끝냄. 마지막 줄: {last[1][:160]}")
                _kill(p)
                continue
            if time.time() - t_show > 180:
                print(f"    [{(time.time() - st['t0']) / 60:6.1f}분] … {last[1][:140]}", flush=True)
                t_show = time.time()
            if time.time() - t_log > 300:
                _copy(log_path, d / "logs" / f"{out_dir.name}.log")
                t_log = time.time()
            time.sleep(10)
    except KeyboardInterrupt:
        print("중지 버튼 → Cosmos 프로세스를 끝냄(끝난 작업은 이미 Drive 에 있음). 셀을 다시 돌리면 이어진다.")
        _kill(p)
        raise
    finally:
        if log_path.exists():
            _copy(log_path, d / "logs" / f"{out_dir.name}.log")
    if p.returncode != 0:
        print(f"⚠️ 프로세스 종료 코드 {p.returncode}. 마지막 로그:\n" + "".join(open(log_path).readlines()[-15:]))
    unstarted = []
    for name, j in pending.items():                     # 시작했는데 못 끝낸 작업만 실패로 셈, 시작도 안 한 것은 그대로 다시
        if name in started:
            rec = _record(cfg, j, "error", None, f"이 작업 도중 프로세스가 끝남(종료 코드 {p.returncode}). 로그 logs/{out_dir.name}.log", 0, d)
            st["done"].append(rec)
            retry.append(j | {"attempts": rec["attempts"]})
        else:
            unstarted.append(j)
    return retry, unstarted


def _kill(p):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        p.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass


def _record(cfg, j, status, video, msg, sec, d):
    rec = {k: j[k] for k in ("name", "ep", "look", "seed", "frames", "fps", "set", "task")} | {
        "cfg": cfg["name"], "status": status, "minutes": round(sec / 60, 2), "utc": time.strftime("%Y-%m-%d %H:%M:%S"),
        "attempts": j.get("attempts", 0) + (status != "success"), "gpu": (CC.gpu_info() or {}).get("name")}
    if status == "success":
        _copy(video, Path(d) / "videos" / f"{j['name']}.mp4")
        try:
            rec["qc"] = quick_qc(Path(j["in_dir"]) / "rgb.mp4", video, j["frames"])
        except Exception as e:                          # 점검이 실패해도 결과는 남긴다
            rec["qc"] = {"label": "check", "why": f"점검 오류 {e}"}
    else:
        rec["message"] = msg
    _write_json(Path(d) / "jobs" / f"{j['name']}.json", rec)
    return rec


def _progress(rec, st, left_jobs):
    el = (time.time() - st["t0"]) / 60
    if rec["status"] == "success":
        q = rec.get("qc", {})
        mark = {"ok": "✅", "check": "🟡", "fail": "🔴"}.get(q.get("label"), "✅")
        s = f"{mark} {rec['name']} ({rec['frames']}f, {rec['minutes']:.1f}분, 윤곽 재현 {q.get('edge_recall_r3')} {q.get('label')})"
    else:
        s = f"❌ {rec['name']} 실패({rec['attempts']}번째): {(rec.get('message') or '')[:120]}"
    ok = sum(r["status"] == "success" for r in st["done"])
    eta = ""
    if st["rate"] and left_jobs:
        spf = sum(t for _, t in st["rate"]) / sum(f for f, _ in st["rate"])
        eta = f" · 남은 {len(left_jobs)}개 약 {spf * sum(j['frames'] for j in left_jobs) / 3600:.1f}시간(이번 실측 {spf:.2f}초/프레임)"
    print(f"[{el:6.1f}분] {s} — 성공 {ok}/{st['n_all']}{eta}", flush=True)


# ── 보기 ───────────────────────────────────────────────────────────────────────────────────────────────────────────

def sheet(recs, d, out_path, inputs=None, at=(0.25, 0.55, 0.85), tile=(360, 270), max_rows=16):
    """줄 = 작업, 칸 = 시뮬(가운데 시점) | 결과 3시점(시뮬 좌표로 되돌림). 이름·점검 값을 적는다. inputs = {ep: 입력 폴더}."""
    import cv2
    rows = []
    for r in recs[:max_rows]:
        v = Path(d) / "videos" / f"{r['name']}.mp4"
        if r.get("status") != "success" or not v.exists():
            continue
        n = r["frames"]
        idx = [min(n - 1, int(a * (n - 1))) for a in at]
        gen, _ = read_frames(v, 1, n)
        sim_rgb = Path((inputs or {}).get(r["ep"], "/nonexistent")) / "rgb.mp4"
        sim, _ = read_frames(sim_rgb, 1, n) if sim_rgb.exists() else ([], 0)
        tiles = []
        if sim:
            tiles.append(_label(cv2.resize(sim[idx[1]], tile), f"sim f{idx[1]}"))
        for i in idx:
            g = to_sim(gen[min(i, len(gen) - 1)], (sim[0].shape[1], sim[0].shape[0]) if sim else (960, 720))
            tiles.append(_label(cv2.resize(g, tile), f"{r['name']} f{i}" + (f"  {r['qc'].get('edge_recall_r3')}" if r.get("qc") else "")))
        rows.append(np.concatenate(tiles, 1))
    if not rows:
        print("보일 결과가 없습니다")
        return None
    w = max(x.shape[1] for x in rows)
    rows = [np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0))) for x in rows]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path


def _label(img, text):
    import cv2
    im = np.ascontiguousarray(img)
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return im


def summary(d, jobs=None):
    """세트 폴더의 기록 요약: 상태·점검 값별 개수, 겉모습·나눔별 개수, 확인할 것 목록. 돌려주는 값: 기록 목록."""
    recs = load_records(d)
    if jobs is not None:
        names = {j["name"] for j in jobs}
        recs = {k: v for k, v in recs.items() if k in names}
    rs = list(recs.values())
    from collections import Counter
    st = Counter(r["status"] for r in rs)
    lab = Counter(r.get("qc", {}).get("label") for r in rs if r["status"] == "success")
    print(f"{d.name}: 기록 {len(rs)}개 — 상태 {dict(st)}, 빠른 점검 {dict(lab)}")
    print("나눔×겉모습(성공):", dict(Counter((r["set"], r["look"]) for r in rs if r["status"] == "success")))
    ok = [r for r in rs if r["status"] == "success"]
    if ok:
        mins = sum(r["minutes"] for r in ok)
        frames = sum(r["frames"] for r in ok)
        rec = [r["qc"]["edge_recall_r3"] for r in ok if r.get("qc", {}).get("edge_recall_r3") is not None]
        print(f"생성 시간 합 {mins / 60:.2f}시간, 프레임당 {mins * 60 / max(frames, 1):.2f}초 | 윤곽 재현율 중앙 {np.median(rec) if rec else None}, "
              f"최소 {min(rec) if rec else None}")
    bad = [r for r in rs if r["status"] != "success" or r.get("qc", {}).get("label") in ("check", "fail")]
    for r in bad[:30]:
        print(f"  확인: {r['name']} {r['status']} {r.get('qc', {}).get('label')} {r.get('qc', {}).get('edge_recall_r3')} "
              f"{r.get('qc', {}).get('why', '') or (r.get('message') or '')[:100]}")
    return rs
