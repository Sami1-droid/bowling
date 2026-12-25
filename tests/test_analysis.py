import numpy as np
import pytest

from bowler.analysis import IDX, analyse, angle, feedback, fill_gaps


def skeleton(n=60):
    base = {"nose": (100, 40), "shoulder": (100, 80), "elbow": (100, 120), "wrist": (100, 155),
            "hip": (100, 170), "knee": (100, 240), "ankle": (100, 310)}
    kp = np.zeros((n, 13, 2))
    for name, i in IDX.items():
        kp[:, i] = base[name.split("_")[-1]]
        kp[:, i, 0] += np.arange(n) * 2
    kp[40, IDX["r_wrist"], 1] = 5
    return kp


def test_angle():
    assert angle((0, 0), np.array((1, 0)), (2, 0)) == pytest.approx(180)
    assert angle((0, 1), np.array((0, 0)), (1, 0)) == pytest.approx(90)


def test_analyse():
    res = analyse(skeleton(), fps=30)
    assert res["release_frame"] == 40
    assert res["ffc_frame"] <= 40
    assert res["metrics"]["front_knee_at_release_deg"] == pytest.approx(180)
    assert feedback(res["metrics"])


def test_fill_gaps():
    kp = skeleton()
    kp[10:13, 0] = np.nan
    assert not np.isnan(fill_gaps(kp)).any()


def test_bad_frames():
    with pytest.raises(ValueError):
        analyse(skeleton(), 30, ffc=50, br=20)


def test_action_and_weak_points():
    from bowler.action import classify, weak_points
    kp = skeleton()
    action = classify(kp, 20)
    assert "front-on" in action["type"] or "mixed" in action["type"]
    m = analyse(kp, 30)["metrics"]
    assert any(w["area"] == "Trunk drive" for w in weak_points(m, action))


def test_pdf():
    from bowler.report import build_pdf
    res = {"action": {"type": "Likely side-on", "confidence": "Low"}, "metrics": {"a": 1},
           "weak_points": [{"area": "x", "seen": "y", "work_on": "z"}]}
    assert build_pdf(res, {}, "علی").startswith(b"%PDF")
