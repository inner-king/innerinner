"""12-11 사용자 "고기로도 해봐": reports/93 생 돼지(pork_v2) 한빈 주방 영상의 위(top)·칼 가까이(face) 카메라로 Sim-Transfer 작업 4개를
outputs/sim_transfer_r1/jobs.json 에 덧붙이고 입력·글을 만든다(씨앗 2025, edge·blur). 정답 알파 없음 → 눈 비교·윤곽 재현율만.
  python scripts/cutting/cosmos/sim_transfer/prep_pork.py
"""
import json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "outputs/sim_transfer_r1"
SRC = ROOT / "reports/93_kitchen_ten_foods/pork_v2/og_mesh"
FR, FPS = 585, 25.0


def prompt(view):
    dur = FR / FPS
    arm = {"description": "A small white robot arm holding a rectangular stainless steel kitchen knife",
           "appearance_details": "Matte white plastic gripper and links; the knife has a wide flat brushed steel blade",
           "relationship": "Slices the raw pork on the cutting board",
           "action": "Moving the knife down through the pork and up again, cutting thin slices, then moving the slices and cutting them into strips"}
    meat = {"description": "A slab of raw pork loin on a light wooden cutting board",
            "appearance_details": "Pink-red lean meat with a thin white fat rim along one edge; the cut faces are moist pink meat",
            "state_changes": "Each cut separates a thin slice; the slices are stacked and cut again into thin strips"}
    if view == "top":
        arm |= {"location": "Lower left, reaching toward the board", "relative_size": "Medium within frame", "orientation": "Seen from above"}
        meat |= {"location": "Center-left on the wooden board", "relative_size": "Small within frame"}
        bg = ("A home kitchen counter with pale speckled stone; a steel sink with a faucet on the left, a beige tray holding a whole "
              "cucumber and an onion, a black induction cooktop with a steel saucepan of brown soup and a lidded pot, and a row of sauce "
              "bottles along the back wall")
        cine = {"camera_motion": "Static", "framing": "Wide top-down view", "camera_angle": "Directly overhead looking down at the counter",
                "depth_of_field": "Deep, everything in focus", "focus": "Sharp across the counter"}
        comp = "Top-down view of the whole counter with the wooden cutting board in the lower left"
        temporal = ("Seen from directly above, a white robot arm enters from the lower left and moves a kitchen knife over a small slab of raw "
                    "pink pork on a wooden cutting board, slicing it, moving the slices and cutting them into strips, next to a sink, a tray "
                    "with a cucumber and an onion, and a cooktop with a saucepan. The camera stays still.")
    else:
        arm |= {"location": "Upper right, the white gripper and the wide blade fill the upper middle of the frame",
                "relative_size": "Large within frame", "orientation": "Seen from the side, slightly above"}
        meat |= {"location": "Center, just under the blade", "relative_size": "Medium within frame"}
        bg = ("A light wooden cutting board on a white stone counter, the edge of a black cooktop and a steel frying pan in the back, "
              "and a pale sky-blue wall")
        cine = {"camera_motion": "Static", "framing": "Close-up", "camera_angle": "Low angle from the side of the board, slightly above",
                "depth_of_field": "Moderate", "focus": "Sharp on the knife and the pork"}
        comp = "Close view of the knife and the pork on the board, the board filling the lower part of the frame"
        temporal = ("Close to a wooden cutting board, a white robot gripper holds a wide steel kitchen knife and slices a slab of raw pink pork "
                    "with a white fat rim into thin slices, moves the slices aside and cuts them into thin strips. The camera stays still.")
    return {"subjects": [arm, meat], "background_setting": bg,
            "lighting": {"conditions": "Soft indoor kitchen light", "direction": "From above", "shadows": "Soft, faint shadows"},
            "aesthetics": {"composition": comp, "color_scheme": "Warm wood, white, pink and steel tones", "mood_atmosphere": "Calm, everyday"},
            "cinematography": cine, "style_medium": "Live-action video", "artistic_style": "Realistic robotics demonstration",
            "context": "A robot arm slices raw pork on a cutting board in a home kitchen",
            "actions": [{"time": f"0-{dur:.0f}s", "description": "The knife repeatedly moves down through the pork and back up"}],
            "temporal_caption": temporal, "resolution": {"W": 736, "H": 544}, "aspect_ratio": "4,3",
            "duration": f"{dur:.1f}s", "fps": round(FPS)}


jobs = [j for j in json.loads((R / "jobs.json").read_text()) if j["test"] != "PORK"]
for view in ("top", "face"):
    shutil.copy2(SRC / f"{view}.mp4", R / "inputs" / f"pork_{view}.mp4")
    (R / "prompts" / f"pork_{view}.json").write_text(json.dumps(prompt(view), ensure_ascii=False, indent=1))
    for c in ("edge", "blur"):
        jobs.append({"name": f"pork_{view}_{c}_s2025", "test": "PORK", "vision": f"inputs/pork_{view}.mp4", "prompt": f"prompts/pork_{view}.json",
                     "control": c, "seed": 2025, "fps": FPS, "frames": FR, "aspect": "4,3"})
(R / "jobs.json").write_text(json.dumps(jobs, indent=1))
print(len(jobs), "jobs;", [j["name"] for j in jobs if j["test"] == "PORK"])
