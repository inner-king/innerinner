"""Cosmos 3(cosmos-framework transfer) 설정 파일 만들기(10-15). export_inputs.py 가 만든 data/cosmos/<이름>/ 에 spec3_*.json 과 글 설명을 더한다.

2.5 설정(spec_*.json)과 같은 입력(rgb·depth·seg mp4)을 쓰고, 다른 점만 Cosmos 3 형식으로 바꾼다.
- 조건 이름: vis → blur, control_weight → weight. 윤곽·흐림은 vision_path(우리 RGB)에서 그 자리에서 계산(preset "medium").
- 깊이·구분 규칙은 2.5 와 같다(공식 예시 영상으로 확인: 가까울수록 밝게 / 물체마다 단색, 없는 곳 검정).
- 글 설명: Cosmos 3 가 학습한 구조화 JSON(cosmos_framework/inference/structured_caption.py)으로. JSON 문자열 그대로 모델에 들어간다.
- 크기: resolution 은 '등급'. 4:3 의 480 = 736×544, 720 = 1104×832 — 입력을 비율 지켜 키운 뒤 가운데를 자르고 되돌리지 않는다
  (점검은 check_outputs.fit_to_sim 이 거꾸로 맞춘다).
- 길이: 묶음 하나로 전부(num_video_frames_per_chunk = 프레임 수) → 2.5 의 93프레임 이음매가 없다. 프레임 수는 내부에서 4k+1 로 올림(135 → 137).
- 단계 35(2.5 와 같게 — 공식 transfer 예시는 50), guidance 3, control_guidance 1.5, shift 10(공식 예시값).
검사: scratchpad 의 프레임워크 사본 + 인자 검사기(OmniSampleOverrides)로 확인했다(make_specs3 출력 전부 통과, 10-15).

  python3 scripts/cutting/cosmos/make_specs3.py data/cosmos/ep011 data/cosmos/ep004 ...
"""
import json
import sys
from pathlib import Path

VARIANTS3 = {
    # 2.5 sim_home 과 같은 조건·가중치(윤곽 1.0, 흐림 0.1, 깊이 0.2, 구분 0.3)
    "multi": {"edge": {"weight": 1.0, "preset_edge_threshold": "medium"}, "blur": {"weight": 0.1, "preset_blur_strength": "medium"},
              "depth": {"control_path": "depth.mp4", "weight": 0.2}, "seg": {"control_path": "seg.mp4", "weight": 0.3}},
    # 조건 하나(가장 싸다): 윤곽만
    "edge": {"edge": {"weight": 1.0, "preset_edge_threshold": "medium"}},
}
RES = {"480": (736, 544), "720": (1104, 832)}


def prompt_home(frames, fps, res):
    W, H = RES[res]
    dur = frames / fps
    return {
        "subjects": [
            {"description": "A small white robot arm with black servo motors holding a stainless steel kitchen knife with a dark handle",
             "appearance_details": "Compact desktop robot arm with white plastic links and black servo joints; the knife has a flat rectangular "
                                   "brushed stainless steel blade",
             "relationship": "Slices the cucumber on the cutting board",
             "location": "Upper center, above the cutting board",
             "relative_size": "Medium within frame",
             "orientation": "Reaching down toward the board",
             "pose": "Gripping the knife handle with the blade vertical",
             "action": "Moving the knife straight down through the cucumber and up again, cutting round slices"},
            {"description": "A fresh green cucumber lying on a light wooden cutting board",
             "appearance_details": "Thin dark green skin with small bumps; the cut faces show pale green flesh with small seeds",
             "relationship": "Being sliced by the robot's knife and held by a person's hand",
             "location": "Center of the frame on the board",
             "relative_size": "Medium within frame",
             "state_changes": "After each cut a round slice separates from the near end and rests on the board"},
            {"description": "A person's left hand holding the far end of the cucumber",
             "appearance_details": "Natural skin tone, fingers resting on top of the cucumber",
             "relationship": "Keeps the cucumber still while the robot cuts",
             "location": "Right side of the frame",
             "relative_size": "Medium within frame",
             "pose": "Fingers on top of the cucumber",
             "number_of_subjects": 1},
        ],
        "background_setting": "A home kitchen counter with a light wooden cutting board, a tiled wall and a bright window in the background",
        "lighting": {"conditions": "Soft natural daylight from a window", "direction": "From the upper left",
                     "shadows": "Soft realistic shadows under the cucumber, knife and hand"},
        "aesthetics": {"composition": "Counter-height view centered on the knife and the cucumber",
                       "color_scheme": "Natural wood browns, green cucumber, white and steel tones",
                       "mood_atmosphere": "Calm, practical kitchen task"},
        "cinematography": {"camera_motion": "Static", "framing": "Medium close-up",
                           "camera_angle": "Slightly above counter height looking down at the board",
                           "depth_of_field": "Moderate, background slightly soft", "focus": "Sharp on the knife and the cucumber"},
        "style_medium": "Live-action video",
        "artistic_style": "Realistic robotics demonstration",
        "context": "A robot arm slices a cucumber into round pieces in a home kitchen",
        "actions": [{"time": f"0-{dur:.0f}s", "description": "The knife repeatedly moves down through the cucumber and back up; "
                                                            "round slices separate and rest on the board"}],
        "temporal_caption": "A white robot arm holds a stainless steel kitchen knife above a green cucumber on a wooden cutting board while a "
                            "person's left hand holds the far end. The knife moves straight down through the cucumber to the board and lifts "
                            "again, repeating several times; each cut leaves a round slice with pale green flesh and small seeds. The camera "
                            "stays still and the lighting is soft daylight.",
        "resolution": {"W": W, "H": H},
        "aspect_ratio": "4,3",
        "duration": f"{dur:.1f}s",
        "fps": round(fps),
    }


def write(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    tag = f"ep{meta['episode']:03d}{meta.get('tag', '')}"
    n, fps = int(meta["frames"]), float(meta["fps"])
    names = []
    for res in RES:
        pf = f"prompt3_home_{res}.json"
        (folder / pf).write_text(json.dumps(prompt_home(n, fps, res), indent=1, ensure_ascii=False))
        names.append(pf)
        for var, hints in VARIANTS3.items():
            spec = {"name": f"{tag}_c3_{var}_{res}", "model_mode": "video2video", "resolution": res, "aspect_ratio": "4,3",
                    "num_frames": n, "fps": fps, "num_steps": 35, "seed": 2025, "guidance": 3.0, "control_guidance": 1.5, "shift": 10.0,
                    "num_video_frames_per_chunk": n, "num_conditional_frames": 1, "num_first_chunk_conditional_frames": 0,
                    "share_vision_temporal_positions": True, "negative_metadata_mode": "none", "negative_prompt_keep_metadata": False,
                    "prompt_path": pf, "vision_path": "rgb.mp4", **hints, "emphasize_control_in_prompt": False}
            f = f"spec3_{var}_{res}.json"
            (folder / f).write_text(json.dumps(spec, indent=1, ensure_ascii=False))
            names.append(f)
    meta["specs3"] = names
    meta["specs25x"] = write25(folder, meta)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(folder, names, meta["specs25x"])


def write25(folder, meta):
    """Cosmos-Transfer2.5 추가 설정(10-15 2차 시험): 480p(정책 화면의 두 배, 720p 의 3.7배 빠름), 256, 480p 20단계, 증류 윤곽판(ep011 만)."""
    out = []
    for var in ("sim_home", "auto_home"):
        f = folder / f"spec_{var}.json"
        if not f.exists():
            continue
        base = json.loads(f.read_text())
        extra = [("480", {"resolution": "480"})]
        if var == "sim_home" and meta["episode"] == 11 and not meta.get("tag"):
            extra += [("256", {"resolution": "256"}), ("480_s20", {"resolution": "480", "num_steps": 20})]
        for tag, change in extra:
            g = f"spec_{var}_{tag}.json"
            (folder / g).write_text(json.dumps({**base, **change, "name": f"{base['name']}_{tag}"}, indent=1, ensure_ascii=False))
            out.append(g)
    if meta["episode"] == 11 and not meta.get("tag"):
        base = json.loads((folder / "spec_sim_home.json").read_text())
        d = {"name": f"ep{meta['episode']:03d}_edge_distilled_f93", "prompt": base["prompt"], "video_path": "rgb.mp4", "guidance": 3,
             "seed": 2025, "num_steps": 4, "max_frames": 93, "edge": {"control_weight": 1.0}}       # 증류판: 4단계, 93프레임 전용
        (folder / "spec_edge_distilled.json").write_text(json.dumps(d, indent=1, ensure_ascii=False))
        out.append("spec_edge_distilled.json")
    return out


if __name__ == "__main__":
    for f in sys.argv[1:]:
        write(f)
