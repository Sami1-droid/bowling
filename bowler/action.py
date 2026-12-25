"""Action type (rough, from side view) and weak-point detection. Thresholds are adjustable."""
import numpy as np

from .analysis import IDX, angle, body_height

FULL_SHOULDER = 0.70  # shoulder width / torso length when fully visible (assumed)
FULL_HIP = 0.45


def planted_start(kp, fps, leg, end, window):
    """First frame of the last planted phase of a foot in [end - window seconds, end]."""
    start = max(0, end - int(window * fps))
    ankle = kp[:, IDX[f"{leg}_ankle"]]
    h = body_height(kp)
    speed = np.linalg.norm(np.gradient(ankle, axis=0), axis=1) * fps / h
    ground = ankle[start:end + 1, 1].max()
    planted = (speed < 1.2) & (ankle[:, 1] > ground - 0.06 * h)
    f = end
    while f > start and not planted[f]:
        f -= 1
    while f > start and planted[f - 1]:
        f -= 1
    return f if planted[f] else max(0, end - int(window * fps / 2))


def turn_angle(kp, part, full, frame):
    """0 = in line with the pitch (side-on), 90 = facing the batter."""
    s = slice(max(0, frame - 2), frame + 3)
    width = np.abs(kp[s, IDX[f"l_{part}"], 0] - kp[s, IDX[f"r_{part}"], 0])
    torso = np.linalg.norm(kp[:, [IDX["l_shoulder"], IDX["r_shoulder"]]].mean(1)
                           - kp[:, [IDX["l_hip"], IDX["r_hip"]]].mean(1), axis=1)
    ratio = np.median(width) / np.median(torso)
    return float(np.degrees(np.arccos(np.clip(ratio / full, 0, 1))))


def classify(kp, bfc):
    shoulder = turn_angle(kp, "shoulder", FULL_SHOULDER, bfc)
    hip = turn_angle(kp, "hip", FULL_HIP, bfc)
    if abs(shoulder - hip) >= 30:
        name = "Possibly mixed (hips and shoulders point differently)"
    elif shoulder < 30:
        name = "Likely side-on"
    elif shoulder <= 60:
        name = "Likely semi-open"
    else:
        name = "Likely front-on"
    return {"type": name, "shoulder_turn_deg": round(shoulder), "hip_turn_deg": round(hip),
            "confidence": "Low: estimated from a side view. Confirm with a video from behind or above."}


def back_knee(kp, arm, frame):
    leg = "r" if arm == "r" else "l"
    return angle(kp[frame, IDX[f"{leg}_hip"]], kp[frame, IDX[f"{leg}_knee"]], kp[frame, IDX[f"{leg}_ankle"]])


def weak_points(m, action):
    """Each entry: area, what was seen, what to work on."""
    out = []

    def add(area, seen, work):
        out.append({"area": area, "seen": seen, "work_on": work})

    if m["front_knee_at_release_deg"] < 150:
        add("Front leg brace", f"Knee {m['front_knee_at_release_deg']:.0f} deg at release",
            "Single-leg strength (split squats, step-ups) and short run-up bracing drills.")
    if m["front_knee_change_deg"] < -15:
        add("Front knee collapse", f"Bends {-m['front_knee_change_deg']:.0f} deg after landing",
            "Landing control: low box drop-and-hold, under coach supervision.")
    if m["trunk_forward_lean_at_release_deg"] < 15:
        add("Trunk drive", f"Forward lean {m['trunk_forward_lean_at_release_deg']:.0f} deg at release",
            "Chest-over-front-knee drill and medicine ball throws.")
    if m["approach_speed_body_heights_per_s"] < 2.0:
        add("Run-up speed", f"{m['approach_speed_body_heights_per_s']} body heights/s before landing",
            "Build a smooth, faster approach. Check that the camera is still and not slow motion.")
    if m["release_height_x_body_height"] < 1.1:
        add("Release height", f"{m['release_height_x_body_height']} x body height",
            "Stay tall through the crease with a high bowling arm.")
    if "mixed" in action["type"]:
        add("Action alignment", "Hips and shoulders may not match",
            "Have a coach or physio check for a mixed action, which is linked with lower back injury.")
    return out
