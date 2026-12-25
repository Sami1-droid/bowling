"""Video in, annotated video + CSV + JSON report out."""
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import pandas as pd

from .analysis import IDX, NAMES, analyse, feedback, fill_gaps
from .action import back_knee, classify, planted_start, weak_points
from .pose import extract_keypoints

BONES = [(f"{s}_{a}", f"{s}_{b}") for s in "lr" for a, b in
         [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"), ("knee", "ankle")]]
BONES += [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip")]


def draw(frame, kp, i, ffc, br, bfc=-1):
    img = frame.copy()
    for a, b in BONES:
        cv2.line(img, tuple(map(int, kp[IDX[a]])), tuple(map(int, kp[IDX[b]])), (0, 220, 255), 2)
    for point in kp:
        cv2.circle(img, tuple(map(int, point)), 4, (40, 40, 230), -1)
    label = "BALL RELEASE" if i == br else "FRONT FOOT CONTACT" if i == ffc else "BACK FOOT CONTACT" if i == bfc else ""
    cv2.putText(img, f"frame {i} {label}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def run(video_path, out_dir="outputs", arm="r", ffc=None, br=None, start=0.0, end=None):
    if arm not in ("l", "r"):
        raise ValueError("arm must be 'l' or 'r'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames, raw, fps = extract_keypoints(video_path, start=start, end=end)
    kp = fill_gaps(raw)
    result = analyse(kp, fps, arm, ffc, br)
    result["fps"] = round(fps, 2)
    result["feedback"] = feedback(result["metrics"])
    ffc, br = result["ffc_frame"], result["release_frame"]
    back = "r" if arm == "r" else "l"
    bfc = planted_start(kp, fps, back, max(0, ffc - 1), 0.6)
    result["bfc_frame"] = bfc
    result["metrics"]["back_knee_at_back_foot_contact_deg"] = round(back_knee(kp, arm, bfc), 2)
    result["metrics"]["back_to_front_contact_s"] = round((ffc - bfc) / fps, 2)
    result["action"] = classify(kp, bfc)
    result["weak_points"] = weak_points(result["metrics"], result["action"])

    with imageio.get_writer(out / "annotated.mp4", fps=fps, codec="libx264", macro_block_size=2) as writer:
        for i, frame in enumerate(frames):
            writer.append_data(cv2.cvtColor(draw(frame, kp[i], i, ffc, br, bfc), cv2.COLOR_BGR2RGB))
    cv2.imwrite(str(out / "release.jpg"), draw(frames[br], kp[br], br, ffc, br))
    cv2.imwrite(str(out / "front_foot_contact.jpg"), draw(frames[ffc], kp[ffc], ffc, ffc, br))
    cv2.imwrite(str(out / "back_foot_contact.jpg"), draw(frames[bfc], kp[bfc], bfc, ffc, br, bfc))
    cols = [f"{n}_{c}" for n in NAMES for c in "xy"]
    pd.DataFrame(kp.reshape(len(kp), -1), columns=cols).to_csv(out / "keypoints.csv", index_label="frame")
    (out / "report.json").write_text(json.dumps(result, indent=2))
    return result
