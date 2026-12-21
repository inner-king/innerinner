"""이슈 inner-king/innerinner#2 (12-11): Cosmos3-Nano-Sim-Transfer 시험 입력 묶기(로컬).

T1 = ep011(2판, 손 있음) front 960×720·25 fps·135장 + 10-24 Nano 35단계와 같은 'home' 글 설명(prompt3).
T2 = 한빈 님 D 화면(복원 오이 end60, 탑 304×224·손목 224×224, 10 Hz·121장), r2b 기본(r1 도 같이 넣어 둠) + 새로 쓴 글 설명.
나오는 것: outputs/sim_transfer_r1/ (inputs/, prompts/, jobs.json) → Drive cutting-vla/cosmos/sim_transfer_r1/ 로 올려 Colab 이 읽는다.
  python scripts/cutting/cosmos/sim_transfer/prep_r1.py
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import looks as LK  # noqa: E402

OUT = ROOT / "outputs/sim_transfer_r1"
T2IN = ROOT / "data/team_drive/cosmos_sim_transfer_r1/inputs"
SEEDS = [2025, 2026]


def t2_prompt(view, frames=121, fps=10.0):
    """D 화면 글 설명(구조화). 화면은 lab 이 탑·손목 프레임 4장씩 보고 썼다(12-11)."""
    dur = frames / fps
    arm = {"description": "A small white robot arm holding a thin stainless steel kitchen knife",
           "appearance_details": "Compact desktop robot arm with matte white plastic links; the knife has a thin flat brushed steel blade",
           "relationship": "Cuts the cucumber on the cutting board",
           "action": "Moving the knife down through the cucumber and up again, cutting it into small pieces"}
    cuc = {"description": "A short piece of fresh green cucumber on a white plastic cutting board",
           "appearance_details": "Dark green skin; the cut faces show pale green to light yellow flesh",
           "state_changes": "Each cut separates a thin slice that stays next to the remaining piece"}
    if view == "top":
        arm |= {"location": "Lower left, reaching toward the board", "relative_size": "Medium within frame", "orientation": "Seen from above"}
        cuc |= {"location": "Center-left on the board", "relative_size": "Small within frame"}
        bg = ("A home kitchen counter with pale pink speckled stone; a steel sink with a faucet on the left, a beige tray holding a whole "
              "cucumber and an onion, a black induction cooktop with a steel saucepan of brown soup and a lidded pot, and a row of sauce "
              "bottles along the back wall")
        cine = {"camera_motion": "Static", "framing": "Wide top-down view", "camera_angle": "Directly overhead looking down at the counter",
                "depth_of_field": "Deep, everything in focus", "focus": "Sharp across the counter"}
        comp = "Top-down view of the whole counter with the cutting board in the lower left"
        temporal = ("Seen from directly above, a white robot arm enters from the lower left and moves a thin kitchen knife over a small green "
                    "cucumber piece on a white cutting board, cutting it into small pieces, next to a sink, a tray with a cucumber and an onion, "
                    "and a cooktop with a saucepan. The camera stays still.")
    else:
        arm |= {"location": "Bottom center, the white gripper and the knife spine fill the lower part of the frame",
                "relative_size": "Large within frame", "orientation": "Camera mounted on the wrist looking down along the blade"}
        cuc |= {"location": "Upper center, just beyond the blade", "relative_size": "Medium within frame"}
        bg = "A white plastic cutting board and a pale pink speckled kitchen counter seen close up"
        cine = {"camera_motion": "Moves with the robot wrist", "framing": "Close-up", "camera_angle": "Wrist camera looking down along the knife",
                "depth_of_field": "Moderate", "focus": "Sharp on the blade and the cucumber"}
        comp = "First-person view from the robot wrist with the knife blade as a vertical line in the center"
        temporal = ("A camera on the robot wrist looks down along a thin knife blade held by a white gripper. The knife moves down over a "
                    "white cutting board onto a green cucumber piece and cuts it into slices with pale yellow-green flesh, then lifts and repeats.")
    return {"subjects": [arm, cuc], "background_setting": bg,
            "lighting": {"conditions": "Soft indoor kitchen light", "direction": "From above", "shadows": "Soft, faint shadows"},
            "aesthetics": {"composition": comp, "color_scheme": "Pale pink, white, green and steel tones", "mood_atmosphere": "Calm, everyday"},
            "cinematography": cine, "style_medium": "Live-action video", "artistic_style": "Realistic robotics demonstration",
            "context": "A robot arm dices a cucumber on a cutting board in a home kitchen",
            "actions": [{"time": f"0-{dur:.0f}s", "description": "The knife repeatedly moves down through the cucumber and back up"}],
            "temporal_caption": temporal,
            "resolution": {"W": 736 if view == "top" else 640, "H": 544 if view == "top" else 640},
            "aspect_ratio": "4,3" if view == "top" else "1,1", "duration": f"{dur:.1f}s", "fps": round(fps)}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "inputs").mkdir(parents=True)
    (OUT / "prompts").mkdir()
    jobs = []
    # T1
    shutil.copy2(ROOT / "data/cosmos/ep011/rgb.mp4", OUT / "inputs/t1_ep011_rgb.mp4")
    LK.HAND = True
    p = LK.prompt3("home", 135, 25.0, (736, 544), "slice the cucumber into 2 cm pieces")
    (OUT / "prompts/t1_ep011_home.json").write_text(json.dumps(p, indent=1))
    for s in SEEDS:
        jobs.append({"name": f"t1_ep011_edge_s{s}", "test": "T1", "vision": "inputs/t1_ep011_rgb.mp4", "prompt": "prompts/t1_ep011_home.json",
                     "control": "edge", "seed": s, "fps": 25.0, "frames": 135, "aspect": "4,3"})
    # T2
    for f in sorted(T2IN.glob("*.mp4")):
        shutil.copy2(f, OUT / "inputs" / f.name)
    shutil.copy2(T2IN / "README_ko.md", OUT / "inputs/README_ko.md")
    for view in ("top", "wrist"):
        (OUT / f"prompts/t2_{view}.json").write_text(json.dumps(t2_prompt(view), indent=1))
        for ctrl in ("edge", "blur"):
            for s in SEEDS:
                jobs.append({"name": f"t2_r2b_{view}_{ctrl}_s{s}", "test": "T2", "vision": f"inputs/ep0_r2b_{view}_D_t009-129_10hz.mp4",
                             "alpha": f"inputs/ep0_r2b_{view}_D_alpha_t009-129_10hz.mp4", "prompt": f"prompts/t2_{view}.json",
                             "control": ctrl, "seed": s, "fps": 10.0, "frames": 121, "aspect": "4,3" if view == "top" else "1,1"})
    (OUT / "jobs.json").write_text(json.dumps(jobs, indent=1))
    shutil.copy2(HERE / "st_colab.py", OUT / "st_colab.py")
    print(f"{len(jobs)} jobs → {OUT}")


if __name__ == "__main__":
    main()
