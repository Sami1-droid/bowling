"""2D biomechanics from side-on pose keypoints (pixel coordinates, y points down)."""
import numpy as np

NAMES = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
         "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
IDX = {n: i for i, n in enumerate(NAMES)}


def angle(a, b, c):
    """Angle ABC in degrees (180 = straight limb)."""
    u, v = np.asarray(a) - b, np.asarray(c) - b
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / n, -1, 1)))) if n else float("nan")


def fill_gaps(kp):
    """Interpolate missing values (NaN) and smooth with a 5-frame average. kp: (frames, 13, 2)."""
    out = kp.astype(float).copy()
    t = np.arange(len(out))
    for j in range(out.shape[1]):
        for k in range(2):
            col = out[:, j, k]
            ok = ~np.isnan(col)
            if not ok.any():
                raise ValueError(f"Body point '{NAMES[j]}' was never detected. Use a clear, full-body video.")
            filled = np.interp(t, t[ok], col[ok])
            out[:, j, k] = np.convolve(np.pad(filled, 2, mode="edge"), np.ones(5) / 5, "valid")
    return out


def body_height(kp):
    """Robust standing-height estimate in pixels: torso + thigh + shin, plus head allowance."""
    def seg(a, b):
        return np.linalg.norm(kp[:, IDX[a]] - kp[:, IDX[b]], axis=1)
    total = sum((seg(f"{s}_shoulder", f"{s}_hip") + seg(f"{s}_hip", f"{s}_knee")
                 + seg(f"{s}_knee", f"{s}_ankle")) / 2 for s in "lr")
    return float(np.percentile(total, 75) * 1.2)


def detect_events(kp, fps, arm="r"):
    """Return (front_foot_contact_frame, ball_release_frame)."""
    front = "l" if arm == "r" else "r"
    lift = kp[:, IDX[f"{arm}_shoulder"], 1] - kp[:, IDX[f"{arm}_wrist"], 1]
    br = int(np.argmax(lift))
    start = max(0, br - int(0.5 * fps))
    ankle = kp[:, IDX[f"{front}_ankle"]]
    h = body_height(kp)
    speed = np.linalg.norm(np.gradient(ankle, axis=0), axis=1) * fps / h
    ground = ankle[start:br + 1, 1].max()
    planted = (speed < 1.2) & (ankle[:, 1] > ground - 0.06 * h)
    ffc = br
    while ffc > start and not planted[ffc]:
        ffc -= 1
    while ffc > start and planted[ffc - 1]:
        ffc -= 1
    if not planted[ffc]:
        ffc = max(0, br - int(0.12 * fps))
    return ffc, br


def analyse(kp, fps, arm="r", ffc=None, br=None):
    if len(kp) < 10:
        raise ValueError("Video is too short (need at least 10 frames).")
    auto_ffc, auto_br = detect_events(kp, fps, arm)
    br = auto_br if br is None else br
    ffc = auto_ffc if ffc is None else ffc
    if not 0 <= ffc <= br < len(kp):
        raise ValueError(f"Frames must satisfy 0 <= foot contact <= release < {len(kp)}.")
    front, back = ("l", "r") if arm == "r" else ("r", "l")
    h = body_height(kp)

    def p(name, f):
        return kp[f, IDX[name]]

    def mid(part, f):
        return (p(f"l_{part}", f) + p(f"r_{part}", f)) / 2

    def knee(f):
        return angle(p(f"{front}_hip", f), p(f"{front}_knee", f), p(f"{front}_ankle", f))

    def elbow(f):
        return angle(p(f"{arm}_shoulder", f), p(f"{arm}_elbow", f), p(f"{arm}_wrist", f))

    run_start = max(0, ffc - int(0.6 * fps))
    hip_x = (kp[:, IDX["l_hip"], 0] + kp[:, IDX["r_hip"], 0]) / 2
    travel = hip_x[br] - hip_x[run_start]
    direction = 1 if travel >= 0 else -1
    speed = abs(hip_x[ffc] - hip_x[run_start]) / h / max((ffc - run_start) / fps, 1 / fps)
    trunk = mid("shoulder", br) - mid("hip", br)
    lean = float(np.degrees(np.arctan2(direction * trunk[0], -trunk[1])))

    # first frame, going back from release, where the bowling wrist is below the shoulder
    arm_level = br
    while arm_level > 0 and p(f"{arm}_wrist", arm_level)[1] < p(f"{arm}_shoulder", arm_level)[1]:
        arm_level -= 1

    ground = max(p("l_ankle", ffc)[1], p("r_ankle", ffc)[1])
    metrics = {
        "front_knee_at_contact_deg": knee(ffc),
        "front_knee_at_release_deg": knee(br),
        "front_knee_change_deg": knee(br) - knee(ffc),
        "trunk_forward_lean_at_release_deg": lean,
        "elbow_change_arm_level_to_release_deg": elbow(br) - elbow(arm_level),
        "release_height_x_body_height": (ground - p(f"{arm}_wrist", br)[1]) / h,
        "stride_length_x_body_height": abs(p(f"{front}_ankle", ffc)[0] - p(f"{back}_ankle", ffc)[0]) / h,
        "approach_speed_body_heights_per_s": speed,
    }
    return {"ffc_frame": ffc, "release_frame": br,
            "metrics": {k: round(float(v), 2) for k, v in metrics.items()}}


def feedback(m):
    """Coaching prompts. Thresholds are illustrative starting points, not validated norms."""
    tips = []
    if m["front_knee_at_release_deg"] < 150:
        tips.append("Front knee is quite bent at release. A firmer front leg is often linked with more pace.")
    else:
        tips.append("Front leg looks fairly firm at release.")
    if m["front_knee_change_deg"] < -15:
        tips.append("Front knee bends noticeably after landing. Ask a coach about lower-body strength and bracing.")
    if m["trunk_forward_lean_at_release_deg"] < 15:
        tips.append("Trunk is fairly upright at release. Check whether you drive your chest over the front leg.")
    if m["elbow_change_arm_level_to_release_deg"] > 15:
        tips.append("Elbow angle opens a lot in this 2D view. This is NOT a legality test; get a 3D lab check if worried.")
    tips.append("Side-on video cannot measure side bend or spinal load. See a physio for any back pain.")
    return tips
