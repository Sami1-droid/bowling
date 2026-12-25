"""Video reading and MediaPipe pose detection."""
import cv2
import numpy as np
import mediapipe as mp

MP_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def extract_keypoints(video_path, min_visibility=0.3, max_frames=1800, start=0.0, end=None):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0
    frames, kps, found = [], [], 0
    for _ in range(int(start * fps)):
        if not cap.grab():
            break
    if end is not None:
        if end <= start:
            raise ValueError("End time must be after start time.")
        max_frames = min(max_frames, int((end - start) * fps))
    with mp.solutions.pose.Pose(model_complexity=1, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5) as pose:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            scale = min(1.0, 960 / max(frame.shape[:2]))
            w, h = int(frame.shape[1] * scale) // 2 * 2, int(frame.shape[0] * scale) // 2 * 2
            frame = cv2.resize(frame, (w, h))
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kp = np.full((13, 2), np.nan)
            if res.pose_landmarks:
                found += 1
                for i, m in enumerate(MP_IDS):
                    lm = res.pose_landmarks.landmark[m]
                    if lm.visibility >= min_visibility:
                        kp[i] = lm.x * w, lm.y * h
            frames.append(frame)
            kps.append(kp)
    cap.release()
    if not frames or found < max(5, 0.3 * len(frames)):
        raise ValueError("No bowler detected in enough frames. Film side-on, full body, good light, one person.")
    return frames, np.array(kps), fps
