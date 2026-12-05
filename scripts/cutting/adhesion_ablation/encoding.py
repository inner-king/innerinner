"""접착 실험 2차 시범(pilot2, 2026-11-29)의 입력·출력 표현 — 데이터 만들기(build_v2.py)·정책 서버(--encoding v2)·진단이 같은 것을 쓴다.

까닭(1차 시범, reports/87_adhesion_ablation/README.md 5-6~5-8절)
  ① 정책이 칼질 횟수를 못 셈(화면에서 3 mm 는 약 1 픽셀) → 상태 끝에 '지금까지 끝낸 칼질 수'.
     손 높이 z 만으로 센다: Z_LOW 아래로 갔다가 Z_HIGH 위로 돌아오면 +1. 실물 로봇 제어기도 자기 손 높이로 알 수 있는 값이고,
     데이터와 평가에서 같은 코드로 세므로 어긋나지 않는다. (시연은 모든 판에서 정확히 4 — 칼질 바닥 손 z ≤ 116.9 mm, 사이 157.8 mm)
     도마에 못 미친 얕은 칼질(바닥 > Z_LOW)은 세지 않는다 → 다시 썰게 된다.
  ② A1 데이터의 떼기 동작(높이 270 mm, 옆 +60 mm) 때문에 A1 의 행동 표준편차가 커져(z 50 대 15 mm) 칼질이 얕았음(같은 정규화 오차가 mm 로 4배)
     → 손 자리 x·y·z(행동·상태)를 asinh 로 눌러 담는다: t = asinh((mm − c) / s). c 근처(썰기 자리)는 거의 그대로(1 단위 ≈ s mm),
       멀리(떼기 자리)는 로그처럼 눌려 값이 커지지 않는다. 그리고 모든 판이 같은 정규화 통계를 쓴다(shared_stats.py).
"""
import numpy as np

POS_C_MM = np.array([520.0, 2.0, 115.0])   # 썰기 자리 가운데(x 날 방향 · y 써는 방향 · z 칼질 바닥 근처), 로봇 받침 틀
POS_S_MM = np.array([15.0, 30.0, 15.0])    # 이 정도까지는 거의 선형
T_MIN, T_MAX = np.array([-2.0, -2.0, -0.35]), np.array([3.0, 2.5, 3.5])  # 풀 때 자르는 범위(데이터의 압축 값 x·y −1~2.2, z −0.11~3.1)
# → 손 목표가 엉뚱하게 멀리 가거나 도마(손 z ≈ 113 mm) 3 mm 아래보다 깊이 가지 않게(z 하한 ≈ 110 mm)
Z_LOW_M, Z_HIGH_M = 0.118, 0.140           # 손 z: 이 아래로 = 칼질 바닥 근처, 이 위로 돌아오면 칼질 하나 끝
STATE_NAMES = ["finger0", "finger1", "ex", "ey", "ez", "eqx", "eqy", "eqz", "eqw", "cuts_done"]


def encode_pos(xyz_m):
    return np.arcsinh((np.asarray(xyz_m, float) * 1000.0 - POS_C_MM) / POS_S_MM)


def decode_pos(t):
    return (POS_C_MM + POS_S_MM * np.sinh(np.asarray(t, float))) / 1000.0


class CutCounter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.count, self.low = 0, False

    def update(self, z_m):
        z = float(z_m)
        if z < Z_LOW_M:
            self.low = True
        elif self.low and z > Z_HIGH_M:
            self.count += 1
            self.low = False
        return self.count


def cuts_done_series(z_m):
    """틱마다 손 z [m] → 그 틱까지 끝낸 칼질 수(그 틱의 상태까지 반영 — 정책 서버가 행동을 낼 때와 같음)."""
    c = CutCounter()
    return np.array([c.update(v) for v in np.asarray(z_m, float)], np.float32)


def encode_state9(st9, count):
    """상태 9(손가락 2 · 손 자리 3 · 사원수 xyzw 4) + 칼질 수 → 10 칸."""
    s = np.asarray(st9, float)
    return np.concatenate([s[:2], encode_pos(s[2:5]), s[5:9], [float(count)]]).astype(np.float32)


def encode_actions(a):
    """행동(T, 9) 또는 (9,) — 자리 3 칸만 압축, 회전 두 열은 그대로."""
    a = np.asarray(a, float).copy()
    a[..., :3] = encode_pos(a[..., :3])
    return a.astype(np.float32)


def decode_actions(a):
    a = np.asarray(a, float).copy()
    a[..., :3] = decode_pos(np.clip(a[..., :3], T_MIN, T_MAX))
    return a.astype(np.float32)


# ======================================================================================================
# v3 (2026-11-30, 3차 시범 pilot3) — 2차 시범 결과(reports/87 6-8절)로 바꾼 표현. v2 는 위에 그대로 둔다(2차 체크포인트용).
#   ① 행동의 손 자리 = '묶음(chunk)을 예측한 틱의 손 자리'에 대한 상대 이동(UMI·π0 식 chunk-relative).
#      까닭: 2차 정책은 학습 놓임에서는 다음 칼로 3.2 mm 옮기는데(전문가 3.1) 처음 보는 놓임에서는 1.7~1.9 mm 만 옮김
#      = 놓임 19개의 절대 자리를 외움. 상대 이동이면 '3 mm 옮기기'가 놓임과 상관없이 같은 값이 된다.
#      걸음마다의 차이(delta)가 아니라 묶음 시작 한 점이 기준이라 오차가 쌓이지 않는다.
#   ② 상태 끝에 '마지막 칼질 바닥에서 옮긴 y'(손 자리 기록으로 셈, 로봇이 스스로 아는 값) — 묶음이 옮기는 도중에 시작해도 남은 거리를 앎.
#   ③ 칼질 수 문턱 Z_HIGH 140 → 155 mm: 시뮬은 날이 오이 윗면 + 10 mm(손 z ≈ 153 mm, 평가 40판에서 잰 중앙값)를 넘어야
#      새 칼질을 받는데, 140 mm 는 날이 아직 오이 속이라 얕은 헛칼질도 세어져 일찍 멈춤(2차 A0 3판).
# ======================================================================================================
Z_HIGH_V3_M = 0.155
REL_S_MM = np.array([10.0, 6.0, 15.0])     # 상대 이동 압축 asinh(Δ/s): x 날 방향 · y 써는 방향(3 mm 옮기기가 0.5 단위) · z
DY_S_MM = 5.0                              # '옮긴 y' 압축(떼기 자리 +60 mm 가 커지지 않게)
TR_MIN, TR_MAX = np.array([-4.5, -4.5, -4.0]), np.array([4.5, 4.5, 4.5])  # 풀 때 자르는 범위(압축 단위) — 데이터 범위 확인 뒤 build_v3 가 출력
STATE_NAMES_V3 = STATE_NAMES + ["dy_since_cut"]
ABS_MIN_M, ABS_MAX_M = None, None          # 아래에서 채움: v2 와 같은 절대 상자(풀 때 손 자리를 가둠 — 손 z 하한 ≈ 110 mm = 도마 3 mm 아래)


class CutTracker:
    """손 자리(x, y, z [m])를 틱마다 받아 (끝낸 칼질 수, 마지막 칼질 바닥에서 옮긴 y [mm]) — 데이터 변환과 정책 서버가 같은 것을 쓴다.
    칼질 수 = Z_LOW 아래로 갔다가 z_high 위로 돌아온 횟수(v2 CutCounter 와 같은 규칙, 문턱만 다름).
    옮긴 y = 지금 y − (Z_LOW 아래에 있던 마지막 틱의 y). 첫 칼질 전에는 0."""

    def __init__(self, z_low=Z_LOW_M, z_high=Z_HIGH_V3_M):
        self.z_low, self.z_high = float(z_low), float(z_high)
        self.reset()

    def reset(self):
        self.count, self.low, self.ref_y = 0, False, None

    def update(self, xyz_m):
        x, y, z = (float(v) for v in np.asarray(xyz_m, float).reshape(-1)[:3])
        if z < self.z_low:
            self.low, self.ref_y = True, y
        elif self.low and z > self.z_high:
            self.count += 1
            self.low = False
        dy = 0.0 if self.ref_y is None else 1000.0 * (y - self.ref_y)
        return self.count, dy


def tracker_series(xyz_m, **kw):
    """틱마다 손 자리 (T, 3) [m] → (칼질 수 (T,), 옮긴 y mm (T,)) — 그 틱의 상태까지 반영."""
    t = CutTracker(**kw)
    out = [t.update(p) for p in np.asarray(xyz_m, float)]
    return (np.array([o[0] for o in out], np.float32), np.array([o[1] for o in out], np.float32))


def encode_state_v3(st9, count, dy_mm):
    """상태 9(손가락 2 · 손 자리 3 · 사원수 4) + 칼질 수 + 옮긴 y → 11 칸(손 자리는 v2 와 같은 절대 asinh, 옮긴 y 는 asinh(dy/5 mm))."""
    s = np.asarray(st9, float)
    return np.concatenate([s[:2], encode_pos(s[2:5]), s[5:9], [float(count)], [np.arcsinh(float(dy_mm) / DY_S_MM)]]).astype(np.float32)


def encode_rel(delta_m):
    """상대 이동 [m] (…, 3) → 압축 단위."""
    return np.arcsinh(np.asarray(delta_m, float) * 1000.0 / REL_S_MM)


def decode_rel(r):
    """압축 단위 (…, 3) → 상대 이동 [m] (자르는 범위 TR_MIN~TR_MAX 적용)."""
    return REL_S_MM * np.sinh(np.clip(np.asarray(r, float), TR_MIN, TR_MAX)) / 1000.0


def actions_to_rel(act_abs, ref_xyz_m):
    """절대 행동 (…, 9) [m · 회전 두 열] + 기준 손 자리 (3,) → 상대 표현 (…, 9). 학습 데이터(rel_dataset.py)와 통계가 쓴다."""
    a = np.asarray(act_abs, float).copy()
    a[..., :3] = encode_rel(a[..., :3] - np.asarray(ref_xyz_m, float))
    return a.astype(np.float32)


def rel_to_actions(a_rel, ref_xyz_m):
    """정책이 낸 상대 표현 (…, 9) + 묶음을 예측한 틱의 손 자리 → 절대 행동 (…, 9). 절대 자리는 v2 와 같은 상자 안으로 자른다."""
    a = np.asarray(a_rel, float).copy()
    a[..., :3] = np.clip(np.asarray(ref_xyz_m, float) + decode_rel(a[..., :3]), ABS_MIN_M, ABS_MAX_M)
    return a.astype(np.float32)


ABS_MIN_M, ABS_MAX_M = decode_pos(T_MIN), decode_pos(T_MAX)
