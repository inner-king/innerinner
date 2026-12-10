"""[12-09] 두부 v2 LeRobot 데이터(160판)를 학습 144판 / 시험 16판(과제마다 8판: DART 4 + DART 없음 4)으로 나눈다.

lerobot 0.6.1 의 `--dataset.eval_split` 은 '넘긴 판 목록(--dataset.episodes)에서 과제마다 맨 뒤 ceil(n×비율) 판'을 떼어
`--eval_steps` 마다 검증 손실을 잰다. 그래서 160판 전부를 넘기되 시험 판을 과제마다 맨 뒤에 두고 eval_split=0.1(80판 → 8판)로 하면
학습 중 검증 손실과 학습 뒤 오프라인·닫힌 고리 시험이 같은 16판을 쓴다.
출력: data/lerobot/tofu_gs_v2/split_v2.json
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DS = ROOT / "data/lerobot/tofu_gs_v2"
src = json.load(open(DS / "source_episodes.json"))["episodes"]
rows = {r["ep"]: r for r in csv.DictReader(open(ROOT / "reports/89_tofu_gs/episode_v2/episodes_v2.csv"))}
rng = np.random.default_rng(20261209)
train, held, info = {}, {}, {}
for i, e in enumerate(src):
    ep = Path(e["src"]).name
    r = rows[ep]
    m = json.load(open(ROOT / e["src"] / "meta.json"))
    info[i] = dict(ds_index=i, ep=ep, seed=m["seed"], kind=e["kind"], dart=r["dart"] == "True", recut=[r["recut1"] == "True", r["recut2"] == "True"],
                   new_code="ik_fix" in m, frames=e["frames"])
for kind in ("thick", "thin"):
    idx = [i for i in info if info[i]["kind"] == kind]
    pick = []
    for dart in (True, False):
        pool = [i for i in idx if info[i]["dart"] == dart]
        pick += sorted(rng.choice(pool, 4, replace=False).tolist())
    held[kind] = sorted(pick)
    train[kind] = [i for i in idx if i not in pick]
order = train["thick"] + train["thin"] + held["thick"] + held["thin"]
assert sorted(order) == list(range(len(src)))
out = dict(note="학습 = 앞 144판, 시험 = 과제마다 맨 뒤 8판(eval_split 0.1). ds_index = LeRobot episode_index",
           episodes_ordered=order, eval_split=0.1, train=train["thick"] + train["thin"], heldout=held["thick"] + held["thin"],
           heldout_info=[info[i] for i in held["thick"] + held["thin"]])
(DS / "split_v2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
for h in out["heldout_info"]:
    print(h)
print("학습", len(out["train"]), "시험", len(out["heldout"]), "→", DS / "split_v2.json")
