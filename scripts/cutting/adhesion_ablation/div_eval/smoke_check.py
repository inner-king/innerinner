"""시험 환경 넓히기(12-05) 시험 판 점검 — div_chain.sh 의 div_smoke 단계가 부른다. 하나라도 어긋나면 종료 코드 1(체인이 멈춤).

시험 판(모델 이름 뒤 _smoke 폴더): L084q 1017(A0 s2, 칼 방향 튐이 났던 판 → 이제 안 튀어야), L084cam 1000, L084wide 1010, L084dia 1009·1015, L200 1000.
"""
import sys

from div_common import EVAL, episode

CHECKS = [("A0_smolvla_s2_smoke", "L084q", 1017), ("A0_smolvla_s1_smoke", "L084cam", 1000), ("A0_smolvla_s1_smoke", "L084wide", 1010),
          ("A0_smolvla_s1_smoke", "L084dia", 1009), ("A0_smolvla_s1_smoke", "L084dia", 1015), ("A0_smolvla_s1_smoke", "L200", 1000)]


def main():
    bad = []
    for model, lv, seed in CHECKS:
        r = episode(EVAL / model / lv, seed)
        if r is None:
            bad.append(f"{lv} {seed}: 기록 없음")
            print(f"[smoke] {lv} {seed}: 기록 없음")
            continue
        msg = (f"[smoke] {lv} {seed}: 썰기 시작 {r['cuts_begun']}번, 계획 없는 썰기 {'O' if r['cut_free'] else 'X'}, 편 {r['th4']}, 터짐 {r['blown']}, "
               f"튐 {r.get('yaw_jumps')}, 부호 고침 {r.get('qfix_calls')}번, 카메라 {r['cam_dpos_mm']}/{r['cam_dlook_mm']} mm, "
               f"놓임 yaw {r['place_yaw']} 옮김 {r['shift_mm']}, 지름 {r['D_mm']} mm, wet {r['wet']}, 걸린 시간 {r['wall_s']} s")
        print(msg, flush=True)
        if r["blown"] or r["cuts_begun"] < 1:
            bad.append(f"{lv} {seed}: 터짐 또는 칼질 0")
        if lv == "L084q" and (r.get("yaw_jumps") or 0) > 0:
            bad.append(f"{lv} {seed}: 부호 고쳤는데도 칼 방향 튐 {r['yaw_jumps']}")
        if lv == "L084cam" and not any(abs(v) > 0.5 for v in r["cam_dpos_mm"] + r["cam_dlook_mm"]):
            bad.append(f"{lv} {seed}: 카메라가 안 움직임")
        if lv == "L084wide" and (r["place_yaw"] is None or abs(r["place_yaw"]) < 15.5):
            bad.append(f"{lv} {seed}: 놓임 yaw {r['place_yaw']} (±25° 범위로 넓힌 값이어야)")
        if lv == "L084dia" and (r["D_mm"] is None or abs(r["D_mm"] - 30.0) < 2.0):
            bad.append(f"{lv} {seed}: 지름 {r['D_mm']} (30 mm 에서 벗어나야)")
        if lv == "L200" and (r["wet"] is None or abs(float(r["wet"]) - 2.0) > 1e-6):
            bad.append(f"{lv} {seed}: wet {r['wet']}")
    print("[smoke] " + ("모두 통과" if not bad else "어긋남: " + " / ".join(bad)), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
