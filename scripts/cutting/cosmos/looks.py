"""Cosmos 학습 데이터용 겉모습(글 설명) 목록(10-15). Colab(cosmos_dataset.py)과 로컬이 같이 쓴다.

왜: 윤곽 조건(Canny)에는 물체 테두리만 들어가고 도마 나뭇결·벽·조명은 비어 있다(10-15 control_edge.mp4 확인).
그래서 모양·위치는 시뮬 그대로 두고, 글 설명으로 장소·도마·조명·손 피부색·칼 손잡이 색을 바꿔 '실사 쪽 겉모습 무작위화'를 한다.
- 바꾸지 않는 것: 로봇(실물 ElRobot 모양 — 흰 몸체 + 검은 서보), 칼날(스테인리스), 오이, 왼손이 오이 끝을 잡는 배치.
- "home" 은 10-15 시험(make_specs3.prompt_home, reports/15 3-7절)과 글자까지 같다 → 시험 결과와 바로 비교된다.
- 나머지 5개는 시험하지 않은 글 설명이다 → Colab 시험 묶음(pilot)에서 눈으로 먼저 본다.
- 10-24: 일곱째 "brick" 은 학습에 쓰지 않고 시험용 12개에만 한 벌 더 만든다(HELD_EXTRA) — "처음 보는 실사 주방" 시험
  (docs/analysis_2026-10-24_2x2_vision_encoder.md 2-4).
- 장면에 없는 물건을 작업 자리(오이·칼 둘레)에 적지 않는다(지어낸다). 배경(벽 쪽)에만 적는다.
"""
import json

# 순서가 씨앗 번호를 정한다(seed_of) → 새 겉모습은 끝에 붙인다
LOOKS = {
    "home": dict(place="a home kitchen", counter="A home kitchen counter", board="a light wooden cutting board",
                 board_short="a wooden cutting board", background="a tiled wall and a bright window",
                 light=("Soft natural daylight from a window", "From the upper left", "Soft realistic shadows under the cucumber, knife and hand"),
                 light_short="soft daylight", colors="Natural wood browns, green cucumber, white and steel tones",
                 mood="Calm, practical kitchen task", skin="Natural skin tone", sleeve=None, handle="a dark handle"),
    "lab": dict(place="a bright laboratory kitchen", counter="A grey laboratory countertop", board="a white plastic cutting board",
                board_short="a white plastic cutting board", background="white cabinets, a steel sink and lab shelves",
                light=("Even cool fluorescent ceiling lighting", "From directly above", "Faint soft shadows"),
                light_short="even cool fluorescent light", colors="Cool greys and white, green cucumber, steel tones",
                mood="Clean, clinical workspace", skin="Light skin tone", sleeve="the white sleeve of a lab coat at the wrist",
                handle="a black handle"),
    "marble": dict(place="a modern home kitchen in the evening", counter="A white marble countertop", board="a dark walnut cutting board",
                   board_short="a dark walnut cutting board", background="warm wooden cabinets and a stove hood",
                   light=("Warm evening light from pendant lamps", "From above and slightly behind", "Warm soft shadows"),
                   light_short="warm pendant lamp light", colors="Warm walnut browns, white marble, green cucumber",
                   mood="Cozy evening home cooking", skin="Medium tan skin tone", sleeve="a rolled-up beige sweater sleeve",
                   handle="a black handle"),
    "steel": dict(place="a restaurant kitchen", counter="A brushed stainless steel prep table", board="a white polyethylene cutting board",
                  board_short="a white polyethylene cutting board", background="commercial kitchen shelves with stacked pots and containers",
                  light=("Bright cool overhead commercial lighting", "From above", "Crisp short shadows"),
                  light_short="bright overhead light", colors="Silver steel, white board, green cucumber",
                  mood="Busy professional kitchen", skin="Dark brown skin tone", sleeve="the white sleeve of a chef jacket",
                  handle="a black plastic handle"),
    "slate": dict(place="a dimly lit kitchen", counter="A dark slate countertop", board="a bamboo cutting board",
                  board_short="a bamboo cutting board", background="a dark charcoal wall with open wooden shelves and glass jars",
                  light=("A single warm spotlight from above", "From the upper right", "Strong, well-defined shadows"),
                  light_short="a single warm spotlight", colors="Dark charcoal, golden bamboo, green cucumber",
                  mood="Moody, dramatic lighting", skin="Olive skin tone", sleeve="a dark denim shirt sleeve", handle="a light wooden handle"),
    "blue": dict(place="a family kitchen", counter="A beige laminate countertop", board="a light blue plastic cutting board",
                 board_short="a light blue plastic cutting board", background="pale cabinets, a fridge and a window with potted plants",
                 light=("Mixed daylight and warm ceiling light", "From the left", "Soft shadows"),
                 light_short="mixed daylight and ceiling light", colors="Beige and pale blue, green cucumber, steel tones",
                 mood="Bright, casual family kitchen", skin="Light skin tone with freckles", sleeve="a striped cotton sleeve",
                 handle="a red handle"),
    # 10-24: 시험용 12개에만 쓰는 '처음 보는 주방'(HELD_EXTRA). 학습 6가지와 벽·조리대·도마 색·빛 방향·손(장갑)이 모두 다르게.
    "brick": dict(place="a rustic farmhouse kitchen", counter="A sage green tiled countertop", board="a yellow plastic cutting board",
                  board_short="a yellow plastic cutting board", background="a red brick wall with hanging copper pans and a small side window",
                  light=("Warm late-afternoon sunlight through a side window", "From the right", "Long warm shadows"),
                  light_short="warm late-afternoon sunlight", colors="Red brick, sage green tiles, yellow board, green cucumber",
                  mood="Warm rustic home kitchen", skin="A blue nitrile glove on the hand", sleeve="a grey knitted sleeve",
                  handle="an orange handle"),
    # 10-24 시험 묶음(reports/16 pilot_1024) 고침: marble 은 '짙은 호두나무 도마' 갈색이 오이 뒤쪽 절반에 칠해졌고,
    # brick 은 '주황 손잡이'가 손 밑 오이 끝에 주황 막대로 생겼다 → 도마는 밝은 색, 손잡이는 검정으로. 옛 이름은 기록용으로 남긴다(씨앗 순서 유지).
    "marble2": dict(place="a modern home kitchen in the evening", counter="A white marble countertop", board="a large light maple cutting board",
                    board_short="a light maple cutting board", background="warm wooden cabinets and a stove hood",
                    light=("Warm evening light from pendant lamps", "From above and slightly behind", "Warm soft shadows"),
                    light_short="warm pendant lamp light", colors="Light maple, white marble, green cucumber, warm tones",
                    mood="Cozy evening home cooking", skin="Medium tan skin tone", sleeve="a rolled-up beige sweater sleeve",
                    handle="a black handle"),
    "brick2": dict(place="a rustic farmhouse kitchen", counter="A sage green tiled countertop", board="a yellow plastic cutting board",
                   board_short="a yellow plastic cutting board", background="a red brick wall with hanging copper pans and a small side window",
                   light=("Warm late-afternoon sunlight through a side window", "From the right", "Long warm shadows"),
                   light_short="warm late-afternoon sunlight", colors="Red brick, sage green tiles, yellow board, green cucumber",
                   mood="Warm rustic home kitchen", skin="A blue nitrile glove on the hand", sleeve="a grey knitted sleeve",
                   handle="a black handle"),
}
ORDER = list(LOOKS)
HAND = True                 # 왼손을 글에 넣을지. 10-24 손 없음 판(입력에 손 그림이 없음)은 False — 노트북이 episodes.json 의 hand 로 정한다
# 오이 껍질(10-24 사용자 "시뮬 오이처럼 반짝·클레이 같다" → 무광·골·돌기·색 얼룩을 적는다. 속은 괜찮다고 해 그대로)
SKIN = ("Matte, slightly dull dark green skin with fine lengthwise ridges, small bumps and natural light-green streaks, "
        "not glossy, not waxy; the cut faces show pale green flesh with small seeds")
TRAIN_LOOKS = ["home", "lab", "marble2", "steel", "slate", "blue"]   # 학습용에 고르게 배정(10-15, 10-24 marble → marble2 같은 자리)
HELD_EXTRA = ["brick2"]     # 시험용 시연마다 배정 겉모습에 더해 한 벌 더 만드는 '학습에 없는 겉모습'(10-24 사용자 결정, brick → brick2)


def seed_of(ep, look):
    """시연·겉모습마다 다른 씨앗(고정 규칙, 겉모습 일부만 골라도 바뀌지 않게 전체 순서 번호를 쓴다)."""
    return 10000 + int(ep) * 100 + ORDER.index(look)


def assign_table(looks, eps, k=1, rigs=3):
    """시연 목록(ep = KIT 시도*3 + 받침 자리) → {ep: 겉모습 k 개}. 같은 시도(같은 사람 동작)의 자리들은 되도록 서로 다른 겉모습,
    목록 전체로는 겉모습마다 개수가 고르게(가장 적게 쓴 것부터), 동점은 시도마다 한 칸씩 돌린 순서로.
    학습용·시험용 목록을 따로 넣어 각각 고르게 한다. 목록·looks·k 가 같으면 Colab 과 로컬이 같은 표를 낸다."""
    looks = list(looks)
    if not 1 <= k <= len(looks):
        raise ValueError(f"k={k} 는 1~{len(looks)} 여야 합니다")
    counts, table = dict.fromkeys(looks, 0), {}
    for ep in sorted(int(e) for e in eps):
        t = ep // rigs
        in_trial = {x for e, v in table.items() if e // rigs == t for x in v}
        rot = {x: (i - t) % len(looks) for i, x in enumerate(looks)}
        pick = sorted(looks, key=lambda x: (x in in_trial, counts[x], rot[x]))[:k]
        for x in pick:
            counts[x] += 1
        table[ep] = pick
    return table


def _shape(task):
    return "oval, angled" if task and "diagonal" in task else "round"


def prompt3(look, frames, fps, res_wh, task=None):
    """Cosmos 3 구조화 글 설명(cosmos_framework/inference/structured_caption.py 형식). look == "home", 둥근 조각이면 10-15 시험과 같다."""
    L = LOOKS[look]
    W, H = res_wh
    dur = frames / fps
    shape = _shape(task)
    hand = f"{L['skin']}, fingers resting on top of the cucumber" + (f"; {L['sleeve']}" if L["sleeve"] else "")
    hand_subj = [{"description": "A person's left hand holding the far end of the cucumber",
                  "appearance_details": hand,
                  "relationship": "Keeps the cucumber still while the robot cuts",
                  "location": "Right side of the frame",
                  "relative_size": "Medium within frame",
                  "pose": "Fingers on top of the cucumber",
                  "number_of_subjects": 1}] if HAND else []
    return {
        "subjects": [
            {"description": f"A small white robot arm with black servo motors holding a stainless steel kitchen knife with {L['handle']}",
             "appearance_details": "Compact desktop robot arm with white plastic links and black servo joints; the knife has a flat rectangular "
                                   "brushed stainless steel blade",
             "relationship": "Slices the cucumber on the cutting board",
             "location": "Upper center, above the cutting board",
             "relative_size": "Medium within frame",
             "orientation": "Reaching down toward the board",
             "pose": "Gripping the knife handle with the blade vertical",
             "action": f"Moving the knife straight down through the cucumber and up again, cutting {shape} slices"},
            {"description": f"A fresh green cucumber lying on {L['board']}",
             "appearance_details": SKIN if not HAND else "Thin dark green skin with small bumps; the cut faces show pale green flesh with small seeds",
             "relationship": ("Being sliced by the robot's knife and held by a person's hand" if HAND
                              else "Being sliced by the robot's knife; it lies still on the board with nothing else touching it"),
             "location": "Center of the frame on the board",
             "relative_size": "Medium within frame",
             "state_changes": f"After each cut a {shape} slice separates from the near end and rests on the board"},
        ] + hand_subj,
        "background_setting": f"{L['counter']} with {L['board']}, {L['background']} in the background",
        "lighting": {"conditions": L["light"][0], "direction": L["light"][1], "shadows": L["light"][2]},
        "aesthetics": {"composition": "Counter-height view centered on the knife and the cucumber",
                       "color_scheme": L["colors"], "mood_atmosphere": L["mood"]},
        "cinematography": {"camera_motion": "Static", "framing": "Medium close-up",
                           "camera_angle": "Slightly above counter height looking down at the board",
                           "depth_of_field": "Moderate, background slightly soft", "focus": "Sharp on the knife and the cucumber"},
        "style_medium": "Live-action video",
        "artistic_style": "Realistic robotics demonstration",
        "context": f"A robot arm slices a cucumber into {shape} pieces in {L['place']}",
        "actions": [{"time": f"0-{dur:.0f}s", "description": "The knife repeatedly moves down through the cucumber and back up; "
                                                            f"{shape} slices separate and rest on the board"}],
        "temporal_caption": f"A white robot arm holds a stainless steel kitchen knife above a green cucumber on {L['board_short']}"
                            + (" while a person's left hand holds the far end." if HAND else "; the cucumber has a matte, ridged dark green skin.")
                            + " The knife moves straight down through the cucumber to the board and lifts "
                            f"again, repeating several times; each cut leaves a {shape} slice with pale green flesh and small seeds. The camera "
                            f"stays still and the lighting is {L['light_short']}.",
        "resolution": {"W": W, "H": H},
        "aspect_ratio": "4,3",
        "duration": f"{dur:.1f}s",
        "fps": round(fps),
    }


def prompt25(look, task=None):
    """Cosmos-Transfer2.5 글 설명(문장). look == "home", 둥근 조각이면 10-14 시험(export_inputs.PROMPTS["home"])과 같다.
    다른 겉모습은 조리대·배경 구절을 더한다(home 은 시험 문장 그대로 두려고 뺐다)."""
    L = LOOKS[look]
    scene = "" if look == "home" else f" on {L['counter'][0].lower() + L['counter'][1:]}, with {L['background']} in the background"
    sleeve = f" ({L['sleeve']})" if L["sleeve"] else ""
    held = f", while a person's left hand{sleeve} holds the far end of the cucumber" if HAND else ""
    return (f"A realistic video filmed at counter height in {L['place']}. A small white robot arm with black servo motors holds a "
            f"stainless steel kitchen knife with {L['handle']} and slices a fresh green cucumber into {_shape(task)} pieces on {L['board']}"
            f"{scene}{held}. The knife moves down through the cucumber and "
            "up again; the cut slices show pale green flesh with small seeds inside a thin dark green skin. "
            f"{L['light'][0]}, realistic shadows and reflections, sharp focus, natural colors.")


if __name__ == "__main__":      # 글 설명·배정 보기: python3 looks.py
    from collections import Counter
    for k in ORDER:
        print(f"== {k} (ep011 seed {seed_of(11, k)})\n{prompt25(k)}\n")
    tab = assign_table(TRAIN_LOOKS, range(126))
    print("배정(K=1, 126개) 개수:", Counter(v[0] for v in tab.values()), "| ep0~5:", [tab[e] for e in range(6)])
    print(json.dumps(prompt3("home", 135, 25.0, (736, 544)), indent=1)[:600], "…")
