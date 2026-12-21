# Colab VM 에서 nohup 으로 도는 전체 차례(12-11): colab exec 웹소켓이 끊겨도 계속 돈다.
#   python3 st_job.py all|install|download|run [이름...]   로그 /content/st_out/job.log 에 남김
import sys, time
sys.path.insert(0, "/content/st_r1")
import st_colab as ST
step = sys.argv[1] if len(sys.argv) > 1 else "all"
names = sys.argv[2:] or None
t0 = time.time()
if step in ("all", "install"):
    inst = ST.install(); print("INSTALL_OK", inst.get("group"), str(inst.get("commit"))[:9], f"{time.time()-t0:.0f}s", flush=True)
if step in ("all", "download"):
    p = ST.download(); print("DOWNLOAD_OK", p.get("minutes"), "min", flush=True)
if step in ("all", "run"):
    ST.run(names); print("RUN_DONE", f"{time.time()-t0:.0f}s", flush=True)
print("JOB_END", step, flush=True)
