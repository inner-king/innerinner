"""닫힌 고리 실사 화면 서버(10-25, Colab): Cosmos3-Nano 를 한 번 올려 두고, 로컬 롤아웃(rollout_cucumber.py --screen cosmos)이
결정할 때마다 보낸 '직전 25프레임 시뮬 front 영상'을 데이터셋(v2nh_nano_edge480_s35)과 같은 설정으로 실사화해,
마지막 프레임을 정책 화면(320×240 PNG)으로 돌려준다.

왜 이렇게: 데이터셋은 시연 하나를 통째로 한 묶음으로 만들었다. 닫힌 고리에서는 정책이 움직인 뒤의 화면이 0.4초마다 새로 생기므로
지난 프레임만으로 짧은 영상을 만든다. 25프레임(1초) = Cosmos 3 영상 모드의 권장 최소 길이(args.MIN_NUM_FRAMES 24 → 4k+1 로 올림).
- 같은 것: 모델·커밋, CLI 인자(cosmos_dataset._command 와 같음), spec(씨앗·35단계·guidance 3·윤곽 medium 1.0·control_guidance 1.5·shift 10),
  입력 압축(libx264 CRF 12 — export_inputs.encode), 결과 처리(vision.mp4 → cosmos_dataset.to_sim → LANCZOS 320×240 = build_lerobot_cosmos.cosmos_front).
- 다른 것: 영상 길이(시연 전체 → 직전 25프레임, 모자란 앞은 첫 프레임 반복), 미래 프레임이 없음, 글 설명의 길이 항목(1초 — 프레임워크도 덮어씀).
  이 차이가 정책에 주는 영향은 cl_validate.py 로 잰다(녹화 시연에서 같은 방식으로 만든 화면 vs 데이터셋 화면, 같은 잡음 열린 고리).
주고받기(같은 런타임 안, 파일): 노트북 요청 셀(cl_client.request_code)이 <root>/req/<rid>.mp4 + <rid>.json 을 쓰면
여기서 만들어 <root>/res/<rid>.json(PNG base64·시간·윤곽 재현율)을 쓴다. 요청은 들어온 차례로 하나씩.
  /content/cosmos-framework/.venv/bin/python cl_server.py --root /content/cl       (Colab: cl_client.setup_cells 의 서버 셀이 띄움)
  python cl_server.py --root <폴더> --fake                                           (로컬 흐름 시험: Cosmos 대신 480 등급으로 자르고 색만 바꿈)
멈추기: <root>/STOP 파일, 또는 --idle_min 분 동안 요청이 없으면 끝난다(런타임 반납은 노트북 반납 셀).
"""
import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cosmos_dataset as DS  # noqa: E402

W, H = 320, 240
SIM_WH = (960, 720)
CLI_ARGS = ["--parallelism-preset=latency", "--offload-guardrail-models", "--keep-going"]    # cosmos_dataset._command 와 같음


def load_pipe(root, ckpt):
    """CLI(cosmos_framework.scripts.inference)와 같은 인자 해석·설정으로 모델을 한 번 올린다. -i 는 해석에만 쓰고 읽지 않는다."""
    import tyro
    import cosmos_framework.scripts.inference as CLI           # import 때 init_script()(CLI 와 같음)
    from cosmos_framework.inference.common.init import init_output_dir
    argv = CLI_ARGS + ["--checkpoint-path", ckpt, "-i", str(root / "none.json"), "-o", str(root / "out")]
    args = CLI.tyro_cli(CLI.InferenceArgs, args=argv,
                        config=(tyro.conf.OmitArgPrefixes, tyro.conf.CascadeSubcommandArgs, tyro.conf.OmitSubcommandPrefixes))
    setup = args.setup.build_setup()
    init_output_dir(setup.output_dir)
    return setup, setup.get_inference_cls().create(setup)


def generate(setup, pipe, spec_path):
    """spec 하나 → <out>/<이름>/vision.mp4. CLI 의 inference() 와 같은 순서(from_files → download → build_sample → generate)."""
    ovs = setup.get_sample_overrides_cls().from_files([spec_path], overrides=setup.sample_overrides)
    for o in ovs:
        o.output_dir = setup.output_dir / o.name
        o.download(o.output_dir / "inputs")
    outs = pipe.generate([o.build_sample(model_config=pipe.model_config) for o in ovs])
    bad = [o for o in outs if getattr(o, "status", "success") != "success"]
    if bad or not outs:
        raise RuntimeError(f"생성 실패: {(getattr(bad[0], 'message', '') or '') if bad else '결과 없음'}"[-800:])
    return setup.output_dir / ovs[0].name / "vision.mp4"


def fake_generate(work):
    """로컬 흐름 시험: Cosmos 3 처럼 480 등급(736×544)으로 줄이고 가운데 자른 뒤 빨강·파랑만 바꾼 영상."""
    import av
    import cv2
    frames, _ = DS.read_frames(work / "rgb.mp4")
    gw, gh = DS.RES3["480"]
    rw, rh, top, left = DS.cover_geometry(SIM_WH, (gw, gh))
    out = work / "fake_out" / "vision.mp4"
    out.parent.mkdir(exist_ok=True)
    with av.open(str(out), "w") as o:
        st = o.add_stream("libx264", rate=25)
        st.height, st.width, st.pix_fmt = gh, gw, "yuv420p"
        for f in frames:
            g = cv2.resize(f, (rw, rh), interpolation=cv2.INTER_AREA)[top:top + gh, left:left + gw, ::-1]
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(g), format="rgb24")):
                o.mux(pk)
        for pk in st.encode():
            o.mux(pk)
    return out


def edge_recall(sim, gen_sim, r=3):
    """시뮬 윤곽 화소 가운데 결과 윤곽이 r 화소(960×720) 안에 있는 비율 — cosmos_dataset.quick_qc 와 같은 식, 프레임 하나."""
    import cv2
    e = DS._edges(sim)
    d = cv2.distanceTransform((~DS._edges(gen_sim)).astype(np.uint8), cv2.DIST_L2, 3)
    return round(float((d[e] <= r).sum()) / max(int(e.sum()), 1), 3)


def handle(root, req_f, setup, pipe, fake, keep):
    rid = req_f.stem
    r = json.loads(req_f.read_text())
    work = root / "work" / rid
    work.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root / "req" / f"{rid}.mp4"), work / "rgb.mp4")
    (work / "prompt.json").write_text(json.dumps(r["prompt"], indent=1, ensure_ascii=False))
    n = int(r["frames"])
    spec = r["spec"] | {"name": rid, "num_frames": n, "num_video_frames_per_chunk": n, "vision_path": "rgb.mp4", "prompt_path": "prompt.json"}
    (work / "spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    t0 = time.time()
    video = fake_generate(work) if fake else generate(setup, pipe, work / "spec.json")
    gen_s = time.time() - t0
    frames, n_out = DS.read_frames(video)
    take = int(r.get("take", -1))                      # 꺼낼 프레임(기본 마지막). 끝에 지금 프레임을 반복해 붙였으면 그 앞(cl_client pad_end)
    sim_last = DS.read_frames(work / "rgb.mp4")[0][take]
    last = DS.to_sim(frames[take], SIM_WH)
    small = np.asarray(Image.fromarray(last).resize((W, H), Image.LANCZOS))
    buf = io.BytesIO()
    Image.fromarray(small).save(buf, format="PNG")
    res = {"rid": rid, "png": base64.b64encode(buf.getvalue()).decode(), "gen_s": round(gen_s, 2), "frames_in": n, "frames_out": n_out,
           "gen_size": list(frames[-1].shape[1::-1]), "r3": edge_recall(sim_last, last), "lum_mean": round(float(small.mean()), 1),
           "seed": spec.get("seed"), "steps": spec.get("num_steps"), "take": take}
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
        if setup is not None:
            shutil.rmtree(setup.output_dir / rid, ignore_errors=True)
    return res


def write_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/cl")
    ap.add_argument("--ckpt", default="Cosmos3-Nano")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--keep", action="store_true", help="입력·결과 영상을 지우지 않음(점검용)")
    ap.add_argument("--idle_min", type=float, default=90)
    a = ap.parse_args()
    root = Path(a.root)
    for d in ("req", "res", "work"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "ready").unlink(missing_ok=True)

    def log(msg):
        print(f"[cl {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    setup = pipe = None
    t0 = time.time()
    if not a.fake:
        setup, pipe = load_pipe(root, a.ckpt)
    log(f"준비 {time.time() - t0:.0f}s ({'가짜' if a.fake else a.ckpt})")
    (root / "ready").write_text(json.dumps({"fake": a.fake, "load_s": round(time.time() - t0, 1), "pid": os.getpid()}))
    last, done, gens = time.time(), 0, []
    while not (root / "STOP").exists():
        reqs = sorted((root / "req").glob("*.json"), key=lambda p: p.stat().st_mtime)
        if not reqs:
            if time.time() - last > a.idle_min * 60:
                log(f"{a.idle_min:g}분 동안 요청이 없어 끝냄")
                break
            time.sleep(0.05)
            continue
        for f in reqs:
            t1 = time.time()
            try:
                res = handle(root, f, setup, pipe, a.fake, a.keep)
                gens.append(res["gen_s"])
            except Exception as e:
                res = {"rid": f.stem, "error": f"{type(e).__name__}: {e}"[-800:], "trace": traceback.format_exc()[-2000:]}
            res["server_s"] = round(time.time() - t1, 2)
            write_json(root / "res" / f"{f.stem}.json", res)
            f.unlink(missing_ok=True)
            last, done = time.time(), done + 1
            log(f"{f.stem}: " + (f"오류 {res['error'][:200]}" if "error" in res else f"생성 {res['gen_s']}s r3 {res['r3']}"))
            write_json(root / "status.json", {"done": done, "gen_s_median": float(np.median(gens)) if gens else None, "last": f.stem,
                                              "utc": time.strftime("%H:%M:%S")})
    log("끝")


if __name__ == "__main__":
    main()
