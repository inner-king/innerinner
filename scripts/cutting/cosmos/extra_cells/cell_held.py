# ── 학습에 안 쓴 시험 시연 3개(10-15): ep004 0.5cm·ep031 2cm·ep121 1.5cm(오이 13cm) — '실사 같은 시험 화면' ──
import json, zipfile
RES = "480"                                                # 480p 결과가 나쁘면 "720"
zipfile.ZipFile(Path(DRIVE_DIR) / "heldout3_cosmos_inputs.zip").extractall(IN)
specs = []
for ep in ("ep004", "ep031", "ep121"):
    base = json.loads((IN / ep / "spec_sim_home.json").read_text())
    q = IN / ep / f"spec_sim_home_{RES}.json"
    q.write_text(json.dumps({**base, "resolution": RES, "name": f'{base["name"]}_{RES}'}, indent=1, ensure_ascii=False))
    specs.append(q)
RUN = time.strftime("%m%d_%H%M") + "_held"
OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
info = CC.run(PY, "/content/cosmos-transfer2.5", specs, OUT_LOCAL, OUT_DRIVE, TOKEN)
