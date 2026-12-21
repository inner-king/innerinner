"""[12-10 09:40] Colab 런타임이 '쉬는 동안' 회수되는 것을 막고, Drive 로 명령을 받는다 (reports/92).

Colab 은 노트북에 실행 중인 셀이 없으면(뒤에서 도는 프로세스·스레드는 안 셈) 약 90분 뒤 VM 을 회수한다.
12-10 Untitled11 은 06:33 마지막 셀 뒤 08:05 쯤 VM 이 새로 시작돼 생성 중이던 판이 사라졌다.
노트북 마지막 셀에서 `import food_keepalive as KA; KA.run()` 을 돌려 두면 그 셀이 계속 실행 중이다(뒤 학습·생성은 그대로).
  - Drive colab_food/control/<일꾼 이름>/cmd_*.py 를 두면 노트북 전역(F 포함)에서 이름 차례로 실행하고, 출력은 같은 이름 .out 에 남긴다.
  - 같은 폴더에 STOP 파일을 두면 셀이 끝난다(그 노트북에서 MCP 로 다른 셀을 돌리려면 먼저 STOP — 셀은 한 번에 하나만 돈다).
  - HEARTBEAT 파일에 마지막 확인 시각과 뒤 작업 상태를 쓴다(로컬: rclone cat …/control/<일꾼>/HEARTBEAT).
food_colab(F)을 다시 불러오지 않는다 — 다시 불러오면 F._W 가 비워져 돌고 있는 chain 스레드가 학습 프로세스를 잃는다.
로컬에서 올린 파일은 Colab 의 Drive 연결에 약 1분 뒤 보인다.
"""
import contextlib
import io
import os
import sys
import time
import traceback
from pathlib import Path

DRIVE = Path(os.environ.get("FOOD_DRIVE", "/content/drive/MyDrive/colab_food"))


def _brief(F):
    w = getattr(F, "_W", {})
    procs = [(nm, p.poll()) for nm, p in w.get("procs", [])]
    alive = [nm for nm, rc in procs if rc is None]
    tr = w.get("train")
    ch = w.get("chain")
    return (f"생성 프로세스 {len(alive)}/{len(procs)} 돎 {alive} · 학습 {'돎' if tr is not None and tr.poll() is None else ('끝 rc %s' % tr.poll() if tr is not None else '없음')}"
            f" · chain 스레드 {'돎' if ch is not None and ch.is_alive() else ('끝' if ch is not None else '없음')}")


def run(max_h=20.0, poll=20, beat=300):
    F = sys.modules["food_colab"]
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except ImportError:
        ip = None
    g = ip.user_ns if ip is not None else vars(sys.modules["__main__"])
    name = F.worker_name()
    ctl = DRIVE / "control" / name
    ctl.mkdir(parents=True, exist_ok=True)
    if (ctl / "STOP").exists():
        (ctl / "STOP").unlink()
    F.log(f"keepalive 시작(최대 {max_h} 시간) — 명령 {ctl}/cmd_*.py, 멈춤 {ctl}/STOP")
    t0, last = time.time(), 0.0
    while time.time() - t0 < max_h * 3600:
        if (ctl / "STOP").exists():
            (ctl / "STOP").unlink()
            F.log("keepalive 끝(STOP)")
            return
        for f in sorted(ctl.glob("cmd_*.py")):
            running = f.with_name(f.stem + ".running")
            try:
                f.rename(running)
            except FileNotFoundError:
                continue
            buf, st = io.StringIO(), "ok"
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    exec(compile(running.read_text(), f.name, "exec"), g)
            except (Exception, SystemExit):
                st = "error"
                buf.write(traceback.format_exc())
            (ctl / (f.stem + ".out")).write_text(f"[{st}] {time.strftime('%m-%d %H:%M:%S')}\n{buf.getvalue()[-20000:]}")
            running.rename(f.with_name(f.stem + ".done"))
            F.log(f"keepalive 명령 {f.name}: {st}")
        if time.time() - last >= beat:
            line = f"{time.strftime('%m-%d %H:%M:%S')} {_brief(F)}"
            (ctl / "HEARTBEAT").write_text(line + "\n")
            print(line, flush=True)
            last = time.time()
        time.sleep(poll)
    F.log("keepalive 끝(최대 시간)")
