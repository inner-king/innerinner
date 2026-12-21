"""[사후] 두부 한 번 썰기: 두부를 보지 않는 규칙이라면 합격선을 넘는가. episodes.json(position 분석, 11-03)만 읽는다.
v0 = 두부 틀에서 자른 줄이 중심에서 벗어난 거리. 합격은 작은 조각 >= 20 %, 즉 |v0| <= 0.3 * W_y."""
import json, numpy as np
d = json.load(open("<LOGS>/final_veg/policy_design/position/episodes.json"))
R = [r for r in d if r["setting"] == "기준 s0"]
sy, jy, W, v = (np.array([r[k] for r in R]) for k in ("s_y_mm", "j_y_mm", "W_y_mm", "v0_mm"))
ok = lambda v0: int((0.5 - np.abs(v0) / W >= 0.2).sum())
print("판", len(R), "두부 폭", W[0], "합격 여유 mm", 0.3 * W[0], "두부 이동 최대", abs(sy).max(), "출발 흔들림 최대", abs(jy).max())
print("실제 합격", sum(r["basic"] for r in R), " 실제 자른 줄로 계산한 합격", ok(v))
print("늘 기준 자리를 썰면", ok(-sy), "/50;  출발 자리에서 그대로 내리면", ok(jy - sy), "/50")
for k in ("기준 s0","기준 s1","기준 s2"):
    q=[r for r in d if r["setting"]==k]; print(k, sum(r["basic"] for r in q))
