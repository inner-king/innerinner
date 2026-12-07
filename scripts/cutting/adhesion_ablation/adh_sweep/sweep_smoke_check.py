"""접착 세기 넓히기(12-07) 시험 판 자동 점검 — sweep_chain.sh 가 부름. 통과하면 0, 아니면 1.

시험 판 = A1 s1 · L200(아주 셈) · 놓임 1000, 12-07 투명 조각 고침 코드.
본다: 끝까지 돎(.done) · 시뮬 안 터짐 · 접착 세기가 2.0 으로 들어감 · 강체로 넘김 · 넘기기 기록에 새 칸(unbound_visible, hide_all_rigid_visuals 0)
      · 칼에 편이 1장 이상 붙음(L200 이면 붙어야 함).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # 저장소 뿌리(scripts/cutting/adhesion_ablation/adh_sweep/ 에서 넷 위)
D = ROOT / "Data/adh_main/eval/A1_smolvla_s1_vf_smoke/L200"
seed = 1000
f, done = D / f"ep_{seed:05d}.json", D / f"ep_{seed:05d}.done"
ok = True


def check(cond, msg):
    global ok
    print(("  OK  " if cond else "  !!  ") + msg)
    ok &= bool(cond)


check(f.exists() and done.exists(), f"판 끝남: {f.relative_to(ROOT)}")
if f.exists():
    oc = json.loads(f.read_text())["outcome"]
    c, ho, af, lv = oc.get("cut") or {}, oc.get("handoff") or {}, oc.get("after") or {}, oc.get("level") or {}
    check(not c.get("sim_blown"), f"시뮬 안 터짐 (sim_blown={c.get('sim_blown')})")
    check(abs(float(lv.get("wet") or 0) - 2.0) < 1e-6, f"접착 세기 wet={lv.get('wet')} glue={lv.get('glue')}")
    check(bool(ho.get("done")), f"강체로 넘김 (reason={ho.get('reason')}, 칼질 {c.get('cuts_begun')}/{c.get('cuts_planned')})")
    check("unbound_visible" in ho and ho.get("hide_all_rigid_visuals") == 0,
          f"투명 조각 고침 작동 기록 (hide_all_rigid_visuals={ho.get('hide_all_rigid_visuals')}, 칸 못 받아 보이게 둔 조각={ho.get('unbound_visible')})")
    check(len(ho.get("glued") or []) >= 1, f"칼에 붙은 편 {len(ho.get('glued') or [])}장 (break_N {ho.get('break_N')})")
    print(f"  참고: 썰기(원래 칸)={oc.get('success_cut')} 칼 깨끗={oc.get('success_clean')} 도마 친 횟수={af.get('taps')} "
          f"끝에 붙은 편={af.get('attached_end')} 손 안 칼 밀림 최대={oc.get('hand_drift_mm_max')} mm 걸린 시간={oc.get('wall_s')} s")
print("통과" if ok else "실패")
sys.exit(0 if ok else 1)
