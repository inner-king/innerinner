# ── 낮은 설정 묶음(10-15): sim_home 과 같은 조건에서 해상도·단계만 바꿔, 모델을 한 번만 올리고 차례로 ──
# (480p 35단계는 따로 돌렸다: 1014_1610_480. 다시 하려면 ("480", {"resolution": "480"}) 를 넣는다)
import json
VARIANTS = [                                               # (이름 꼬리표, 바꿀 설정)
    ("256", {"resolution": "256"}),                        # 320×256 — 정책 화면(320×240)과 거의 같은 크기
    ("480_s20", {"resolution": "480", "num_steps": 20}),   # 480p + 다듬는 단계 35 → 20
]
base = json.loads((INPUTS / "spec_sim_home.json").read_text())
specs = []
for tag, change in VARIANTS:
    q = INPUTS / f"spec_sim_home_{tag}.json"
    q.write_text(json.dumps({**base, **change, "name": f'{base["name"]}_{tag}'}, indent=1, ensure_ascii=False))
    specs.append(q)
RUN = time.strftime("%m%d_%H%M") + "_low"
OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
info = CC.run(PY, "/content/cosmos-transfer2.5", specs, OUT_LOCAL, OUT_DRIVE, TOKEN)
