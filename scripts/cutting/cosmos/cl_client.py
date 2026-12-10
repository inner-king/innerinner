"""닫힌 고리 실사 화면 로컬 쪽(10-25): 결정할 때마다 직전 25프레임 시뮬 front(960×720)를 데이터셋 입력과 같이 묶어(libx264 CRF 12)
Colab 의 cl_server.py 에 보내고 정책 화면(320×240)을 받는다. 길 = Colab MCP 다리(scripts/vla/colab/mcp_bridge.py serve)의
요청 셀 하나를 고쳐 실행하고 출력(JSON 한 줄)을 읽는 것. 한 번에 1MB 한도(10-24) → 입력 약 0.4MB·출력 약 0.2MB.
- 장면마다 데이터셋 spec(씨앗·단계·윤곽)을 그대로 쓰고, 글 설명은 looks.prompt3 로 '25프레임 영상'에 맞춰 다시 쓴다
  (시연 길이로 쓰면 저장된 글과 글자까지 같은지 먼저 확인).
- --bridge fake: 같은 셀 코드를 이 컴퓨터에서 exec 하고 cl_server.py --fake 가 받는다(Colab 없이 흐름 시험).
  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/cl_client.py cells                 # Colab 준비 셀 코드 → outputs/colab_mcp_cl/cells/
  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/cl_client.py ping --ep 3 --t 60     # 녹화 시연 클립 하나로 왕복 시간 재기
  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/cl_client.py fake-test             # 가짜 다리·가짜 서버로 흐름·좌표 시험
"""
import argparse
import base64
import io
import json
import socket
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import looks as LK  # noqa: E402

FPS, N_CLIP = 25, 25
REMOTE = "/content/cl"
BRIDGE = ROOT / "outputs/colab_mcp_cl"
GEN = ROOT / "data/cosmos_dataset/v2nh_nano_edge480_s35"
RES480 = (736, 544)                                   # cosmos_dataset.RES3["480"]
CODE_FILES = ["cl_server.py", "cosmos_dataset.py", "cosmos_colab.py", "looks.py"]


def encode_clip(frames, crf=12):
    """export_inputs.encode 와 같은 설정(libx264, yuv420p, preset slow, 25fps)으로 mp4 바이트."""
    import av
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        st = out.add_stream("libx264", rate=FPS)
        st.height, st.width = frames[0].shape[:2]
        st.pix_fmt, st.options = "yuv420p", {"crf": str(crf), "preset": "slow"}
        for fr in frames:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                out.mux(pk)
        for pk in st.encode():
            out.mux(pk)
    return buf.getvalue()


def pad_window(window, n=N_CLIP, pad_end=0):
    """직전 프레임 목록 → 정확히 n 장(모자라면 첫 프레임을 앞에 반복 — 에피소드 처음 1초).
    pad_end > 0: 지금 프레임을 끝에 pad_end 장 더 붙인다(결정 프레임이 영상 끝 묶음에 오지 않게 — 그 자리 = n − 1 − pad_end)."""
    w = list(window)[-(n - pad_end):]
    return [w[0]] * (n - pad_end - len(w)) + w + [w[-1]] * pad_end


def job_for(ep, look_set="assigned", gen=GEN):
    """데이터셋에서 이 시연을 만든 작업(spec·글 설명). assigned = 배정 주방, extra = 학습에 없는 주방(looks.HELD_EXTRA)."""
    cands = []
    for f in sorted((Path(gen) / "specs").glob(f"ep{ep:03d}_*.json")):
        look = f.stem.split("_", 1)[1]
        if (look in LK.HELD_EXTRA) == (look_set == "extra"):
            cands.append((f, look))
    if len(cands) != 1:
        raise ValueError(f"ep{ep:03d} {look_set}: 작업이 {len(cands)}개({[c[1] for c in cands]}) — 하나여야 함")
    f, look = cands[0]
    d = json.loads(f.read_text())
    rec = json.loads((Path(gen) / "jobs" / f"{f.stem}.json").read_text())
    return {"job": f.stem, "look": look, "spec": d["spec"], "saved_prompt": d["prompt"], "task": rec.get("task"), "frames": rec["frames"]}


def clip_prompt(job, n=N_CLIP):
    """저장된 글 설명을 만든 설정(HAND)을 찾아(시연 길이로 다시 쓰면 글자까지 같아야 함) n 프레임 영상용으로 다시 쓴다."""
    for hand in (False, True):
        LK.HAND = hand
        if LK.prompt3(job["look"], job["frames"], FPS, RES480, job["task"]) == job["saved_prompt"]:
            return LK.prompt3(job["look"], n, FPS, RES480, job["task"]), hand
    raise ValueError(f"{job['job']}: looks.prompt3 로 저장된 글 설명이 재현되지 않음(looks.py 가 바뀜?) — 확인 필요")


def request_code(rid, clip, meta, root=REMOTE, timeout=900):
    """요청 셀 코드: 입력·설정을 req/ 에 쓰고 서버 응답(res/<rid>.json)을 기다려 한 줄로 출력(표준 라이브러리만)."""
    b64 = base64.b64encode(clip).decode()
    m = json.dumps(meta, ensure_ascii=False)
    return (f"# 닫힌 고리 실사 화면 요청 — cl_client.py 가 매번 덮어써서 돌린다(손으로 고치지 않음)\n"
            f"import base64 as _b, json as _j, os as _o, time as _t\nfrom pathlib import Path as _P\n"
            f"_q, _rid = _P({str(root)!r}), {rid!r}\n"
            f"(_q / 'req' / f'{{_rid}}.mp4').write_bytes(_b.b64decode({b64!r}))\n"
            f"_w = _q / 'req' / f'{{_rid}}.json.tmp'\n_w.write_text({m!r})\n_o.replace(_w, _q / 'req' / f'{{_rid}}.json')\n"
            f"_f, _t0 = _q / 'res' / f'{{_rid}}.json', _t.time()\n"
            f"while not _f.exists() and _t.time() - _t0 < {timeout}:\n    _t.sleep(0.05)\n"
            f"print(_f.read_text() if _f.exists() else _j.dumps({{'rid': _rid, 'error': '응답 시간 초과 {timeout}s'}}))\n"
            f"_f.unlink(missing_ok=True)\n")


def parse_outputs(structured):
    """run_code_cell 결과 {"outputs": [...]} → 출력의 마지막 JSON 줄. 셀 오류는 예외로."""
    text = []
    for o in structured.get("outputs", []):
        if o.get("output_type") == "error":
            raise RuntimeError(f"셀 오류 {o.get('ename')}: {o.get('evalue')}")
        t = o.get("text", "")
        text.append("".join(t) if isinstance(t, list) else str(t))
    for line in reversed("".join(text).splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"출력에 JSON 이 없음: {''.join(text)[-300:]!r}")


class Bridge:
    """mcp_bridge.py serve 의 유닉스 소켓(표준 라이브러리만). 요청 셀 하나를 고쳐 실행한다."""

    def __init__(self, d=BRIDGE, cell=None):
        self.d = Path(d)
        self.cell = cell or json.loads((self.d / "cells.json").read_text())["cl_req"]
        self.root = REMOTE
        self._lock = None

    def _hold(self):
        """요청 셀은 한 번에 한 프로세스만(둘이 같은 셀을 고쳐 쓰면 나중 것이 빈 출력을 받음 — 10-25 겪음). 잠금은 프로세스가 끝나면 풀린다."""
        import fcntl
        if self._lock is None:
            self._lock = open(self.d / f"req_{self.cell}.lock", "w")
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"⛔ 다른 프로세스가 요청 셀({self.cell})을 쓰는 중 — 끝난 뒤 다시(lsof {self._lock.name})")

    def rpc(self, req, timeout):
        s = socket.socket(socket.AF_UNIX)
        s.settimeout(timeout + 60)
        try:
            s.connect(str(self.d / "bridge.sock"))
            s.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode())
            line = s.makefile("r", encoding="utf-8").readline()
        finally:
            s.close()
        return json.loads(line)

    def connected(self):
        try:
            return bool(self.rpc({"op": "status"}, 10).get("connected"))
        except OSError:
            return False

    def call(self, tool, args, timeout):
        out = self.rpc({"op": "call", "tool": tool, "args": args, "timeout": timeout}, timeout)
        if "error" in out:
            raise ConnectionError(out["error"])
        r = out["result"]
        if r.get("isError"):
            raise ConnectionError(f"{tool}: {json.dumps(r['content'], ensure_ascii=False)[:300]}")
        return r.get("structured") if r.get("structured") is not None else json.loads(r["content"][0]["text"])

    def run(self, code, timeout):
        self._hold()
        self.call("update_cell", {"cellId": self.cell, "content": code}, 60)
        return parse_outputs(self.call("run_code_cell", {"cellId": self.cell}, timeout + 60))


class FakeBridge:
    """흐름 시험: 셀 코드를 이 프로세스에서 exec(출력 가로채기). 받는 쪽은 로컬 cl_server.py --fake."""

    def __init__(self, root):
        self.root = str(root)

    def connected(self):
        return True

    def run(self, code, timeout):
        import contextlib
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<cl_req>", "exec"), {})
        return parse_outputs({"outputs": [{"output_type": "stream", "text": out.getvalue()}]})


class Screen:
    """롤아웃 한 번(정책 하나) 동안 쓰는 실사 화면 만들기. start(시연) → frame(직전 프레임들, t) → (320×240, 기록)."""

    def __init__(self, bridge, look_set="assigned", gen=GEN, n_clip=N_CLIP, tag="cl", timeout=900, wait_min=20, verbose=False, pad_end=0):
        self.bridge, self.look_set, self.gen, self.n, self.tag = bridge, look_set, Path(gen), n_clip, tag
        self.timeout, self.wait_min, self.verbose, self.pad_end, self.cur = timeout, wait_min, verbose, pad_end, None

    def start(self, ep):
        j = job_for(ep, self.look_set, self.gen)
        prompt, hand = clip_prompt(j, self.n)
        self.cur = j | {"ep": ep, "prompt": prompt, "hand": hand}
        return {"job": j["job"], "look": j["look"], "seed": j["spec"]["seed"], "clip": self.n, "pad_end": self.pad_end, "hand": hand}

    def _wait_bridge(self):
        t0 = time.time()
        print(f"⚠️ Colab 다리가 끊김 — 다시 붙기를 기다림(최대 {self.wait_min}분): "
              f"python3 scripts/vla/colab/mcp_bridge.py open --dir {getattr(self.bridge, 'd', '')} 후 Colab 탭에서 허용", flush=True)
        while time.time() - t0 < self.wait_min * 60:
            if self.bridge.connected():
                print("  다리 다시 붙음", flush=True)
                return True
            time.sleep(10)
        return False

    def frame(self, window, t, tries=3):
        c = self.cur
        clip = encode_clip(pad_window(window, self.n, self.pad_end))
        meta = {"frames": self.n, "spec": c["spec"], "prompt": c["prompt"], "ep": c["ep"], "t": int(t), "look": c["look"],
                "take": self.n - 1 - self.pad_end}
        last = None
        for k in range(tries):
            rid = f"{self.tag}_ep{c['ep']:03d}_t{int(t):03d}_{uuid.uuid4().hex[:6]}"
            t0 = time.time()
            try:
                res = self.bridge.run(request_code(rid, clip, meta, self.bridge.root, self.timeout), self.timeout)
            except (ConnectionError, OSError, RuntimeError) as e:
                last = f"{type(e).__name__}: {e}"
                print(f"  ep{c['ep']} t={t} 요청 실패({k + 1}/{tries}): {last[:200]}", flush=True)
                if not self.bridge.connected() and not self._wait_bridge():
                    break
                continue
            if "error" in res:
                last = res["error"]
                print(f"  ep{c['ep']} t={t} 서버 오류({k + 1}/{tries}): {last[:300]}", flush=True)
                continue
            img = np.asarray(Image.open(io.BytesIO(base64.b64decode(res["png"]))).convert("RGB"))
            m = {"t": int(t), "rid": rid, "gen_s": res["gen_s"], "server_s": res.get("server_s"), "rt_s": round(time.time() - t0, 2),
                 "r3": res["r3"], "lum_mean": res["lum_mean"], "clip_kb": round(len(clip) / 1024), "frames_out": res["frames_out"]}
            if self.verbose:
                print(f"    실사 ep{c['ep']} t={t}: 생성 {m['gen_s']}s 왕복 {m['rt_s']}s 윤곽 {m['r3']}", flush=True)
            return img, m
        raise RuntimeError(f"실사 화면을 못 만듦(ep{c['ep']} t={t}): {last}")


# ── Colab 준비 셀 ──────────────────────────────────────────────────────────────────────────────────────────────────

def code_zip_b64():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE_FILES:
            z.write(HERE / f, f)
    return base64.b64encode(buf.getvalue()).decode()


def setup_cells():
    """{이름: 셀 코드}. 1 코드·설치 → 2 서버 띄우기 → 3 상태(여러 번) … 요청 셀(cl_req, 매번 덮어씀) … 4 끝(반납)."""
    c1 = ("# ── 닫힌 고리 실사 화면 1 (10-25): 코드 풀기 → GPU·토큰 확인 → Cosmos 3 설치(같은 런타임이면 확인만, 첫 회 약 2분) ──\n"
          "import base64, importlib, io, os, sys, zipfile\nfrom pathlib import Path\n"
          "CODE = Path('/content/cl_code'); CODE.mkdir(exist_ok=True)\n"
          f"zipfile.ZipFile(io.BytesIO(base64.b64decode({code_zip_b64()!r}))).extractall(CODE)\n"
          "if str(CODE) not in sys.path:\n    sys.path.insert(0, str(CODE))\n"
          "import cosmos_colab as CC\nimportlib.reload(CC)\n"
          "G = CC.gpu_info(); print(G)\nTOKEN = CC.hf_token()\n"
          "INST = CC.install3(driver=G['driver']) | {'repo': '/content/cosmos-framework'}\n"
          "print(INST, '남은 디스크', CC.disk_free_gb(), 'GB')\n")
    c2 = ("# ── 닫힌 고리 실사 화면 2: 서버 띄우기(뒤에서 돎 — 모델 내려받기·올리기 첫 회 약 5분, 3번 셀로 확인) ──\n"
          "import subprocess\nR = Path('/content/cl'); R.mkdir(exist_ok=True); (R / 'STOP').unlink(missing_ok=True)\n"
          "env = os.environ | {'HF_TOKEN': TOKEN, 'HF_HOME': '/content/hf_cache', 'PYTHONUNBUFFERED': '1',\n"
          "                    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'}\n"
          "if INST.get('ld_clear'):\n    env['LD_LIBRARY_PATH'] = ''\n"
          "SRV = subprocess.Popen([INST['py'], str(CODE / 'cl_server.py'), '--root', str(R)], cwd=INST['repo'], env=env,\n"
          "                       stdout=open(R / 'server.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True)\n"
          "print('서버 pid', SRV.pid)\n")
    c3 = ("# ── 닫힌 고리 실사 화면 3: 상태(준비·처리 수·로그 꼬리·GPU) ──\n"
          "import subprocess\nR = Path('/content/cl')\n"
          "print('준비됨' if (R / 'ready').exists() else '준비 중', (R / 'ready').read_text() if (R / 'ready').exists() else '')\n"
          "print((R / 'status.json').read_text() if (R / 'status.json').exists() else '처리 0')\n"
          "print('서버 돎' if SRV.poll() is None else f'서버 끝남 {SRV.returncode}')\n"
          "print('\\n'.join(x[:240] for x in (R / 'server.log').read_text(errors='replace').splitlines()[-12:]))\n"
          "print(subprocess.run('nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader', shell=True,\n"
          "                     capture_output=True, text=True).stdout)\n")
    c4 = ("# ── 닫힌 고리 실사 화면 4: 끝 — 서버 멈추고 런타임 반납(GPU 비용 멈춤) ──\n"
          "(Path('/content/cl') / 'STOP').write_text('x')\nfrom google.colab import runtime\nruntime.unassign()\n")
    return {"cl1": c1, "cl2": c2, "cl3": c3, "cl_req": "# 닫힌 고리 실사 화면 요청 자리 — cl_client.py 가 덮어쓴다\n", "cl4": c4}


# ── 시험 ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def dataset_window(ep, t, n=N_CLIP):
    """녹화 시연(data/cosmos_nh/epNNN/rgb.mp4 — 데이터셋 입력)에서 t 까지의 직전 n 프레임."""
    sys.path.insert(0, str(HERE))
    import cosmos_dataset as DS
    frames, total = DS.read_frames(ROOT / f"data/cosmos_nh/ep{ep:03d}/rgb.mp4", 1, t + 1)
    return frames[max(0, t + 1 - n):], total


def fake_test(n_req=3):
    """가짜 서버(cl_server.py --fake)·가짜 다리로 요청 n 개: 응답·좌표(480 등급으로 잘랐다가 되돌린 화면 = 시뮬 화면의 색만 바꾼 것)."""
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="cl_fake_", dir=ROOT / "outputs"))
    srv = subprocess.Popen([sys.executable, str(HERE / "cl_server.py"), "--root", str(root), "--fake", "--idle_min", "5"],
                           stdout=open(root / "server.log", "w"), stderr=subprocess.STDOUT)
    try:
        while not (root / "ready").exists():
            time.sleep(0.2)
            if srv.poll() is not None:
                raise RuntimeError((root / "server.log").read_text()[-1500:])
        sc = Screen(FakeBridge(root), tag="fake")
        ep = 3
        print("작업:", sc.start(ep))
        for t in [0, 40, 80][:n_req]:
            win, _ = dataset_window(ep, t)
            img, info = sc.frame(win, t)
            ref = np.asarray(Image.fromarray(np.ascontiguousarray(win[-1][..., ::-1])).resize((320, 240), Image.LANCZOS)).astype(float)
            inner = np.abs(img.astype(float) - ref)[4:-4]          # 잘려 나간 위아래(정책 화면 약 2줄)는 빼고
            print(f"t={t}: 창 {len(win)}장 → {img.shape} {info}, 기대 화면과 차이 평균 {inner.mean():.2f}/255(99% {np.percentile(inner, 99):.1f})")
    finally:
        (root / "STOP").write_text("x")
        srv.wait(timeout=30)
    print("서버 로그 꼬리:\n" + "\n".join((root / "server.log").read_text().splitlines()[-4:]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cells")
    c.add_argument("--out", default=str(BRIDGE / "cells"))
    p = sub.add_parser("ping")
    p.add_argument("--ep", type=int, default=3)
    p.add_argument("--t", type=int, default=60)
    p.add_argument("--look_set", default="assigned")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--bridge", default=str(BRIDGE))
    sub.add_parser("fake-test")
    a = ap.parse_args()
    if a.cmd == "cells":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for k, v in setup_cells().items():
            (out / f"{k}.py").write_text(v)
            print(f"{out / f'{k}.py'}: {len(v)}자")
    elif a.cmd == "ping":
        sc = Screen(Bridge(a.bridge), a.look_set, tag="ping")
        print("작업:", sc.start(a.ep))
        win, _ = dataset_window(a.ep, a.t)
        for i in range(a.n):
            img, info = sc.frame(win, a.t)
            print(info, flush=True)
        Image.fromarray(img).save(BRIDGE / f"ping_ep{a.ep:03d}_t{a.t:03d}.png")
    elif a.cmd == "fake-test":
        fake_test()


if __name__ == "__main__":
    main()
