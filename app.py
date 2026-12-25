import io
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from bowler.analysis import angle
from bowler.pipeline import run
from bowler.report import build_pdf

st.set_page_config(page_title="Fast Bowling Analysis", layout="wide")
st.title("Fast Bowling Analysis")

with st.sidebar:
    st.header("Delivery")
    bowler = st.text_input("Bowler name")
    arm = st.radio("Bowling arm", ["Right", "Left"], horizontal=True)
    video = st.file_uploader("Side-view video", type=["mp4", "mov", "avi"])
    start = st.number_input("Delivery starts at (second)", min_value=0.0, step=0.5)
    end = st.number_input("Ends at (second, 0 = end of video)", min_value=0.0, step=0.5)
    contact = release = None
    if st.checkbox("Set key frames myself"):
        contact = int(st.number_input("Front foot contact frame", min_value=0, step=1))
        release = int(st.number_input("Ball release frame", min_value=0, step=1))
    go = st.button("Analyse delivery", type="primary", disabled=video is None)

if go:
    st.session_state.pop("result", None)
    with tempfile.TemporaryDirectory() as tmp, st.spinner("Analysing. Longer videos take several minutes."):
        src = Path(tmp) / ("input" + Path(video.name).suffix)
        src.write_bytes(video.getvalue())
        out = Path(tmp) / "out"
        try:
            res = run(src, out, arm[0].lower(), contact, release, start, end or None)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        images = {"Back foot contact": out / "back_foot_contact.jpg",
                  "Front foot contact": out / "front_foot_contact.jpg",
                  "Ball release": out / "release.jpg"}
        files = {f.name: f.read_bytes() for f in out.iterdir()}
        files["bowling_report.pdf"] = build_pdf(res, images, bowler, arm)
    st.session_state.result = (res, files, arm)

if "result" not in st.session_state:
    st.info("Upload a side-view video in the sidebar. Keep the camera still and the whole body visible.")
    st.stop()

res, files, used_arm = st.session_state.result
m = res["metrics"]
st.subheader("Action type: " + res["action"]["type"])
st.caption(res["action"]["confidence"])
cards = [("Front knee at release", f"{m['front_knee_at_release_deg']:.0f}°"),
         ("Trunk lean at release", f"{m['trunk_forward_lean_at_release_deg']:.0f}°"),
         ("Release height", f"{m['release_height_x_body_height']} × height"),
         ("Weak points found", len(res["weak_points"]))]
for col, (label, value) in zip(st.columns(4), cards):
    col.metric(label, value, border=True)

t1, t2, t3, t4 = st.tabs(["Video and key moments", "Weak points", "Graphs", "Downloads"])
with t1:
    st.video(files["annotated.mp4"])
    shots = [("back_foot_contact", "Back foot contact", "bfc_frame"),
             ("front_foot_contact", "Front foot contact", "ffc_frame"),
             ("release", "Ball release", "release_frame")]
    for col, (name, label, key) in zip(st.columns(3), shots):
        col.image(files[name + ".jpg"], caption=f"{label}, frame {res[key]}")
with t2:
    for w in res["weak_points"]:
        with st.container(border=True):
            st.markdown(f"**{w['area']}**: {w['seen']}")
            st.write("Practice: " + w["work_on"])
    if not res["weak_points"]:
        st.success("Nothing crossed the current thresholds. This does not prove the action is perfect.")
    st.table({"Measure": [k.replace("_", " ") for k in m], "Value": [str(v) for v in m.values()]})
with t3:
    kp = pd.read_csv(io.BytesIO(files["keypoints.csv"]))
    front = "l" if used_arm == "Right" else "r"

    def pts(name):
        return kp[[f"{front}_{name}_x", f"{front}_{name}_y"]].to_numpy()

    knee = [angle(h, k, a) for h, k, a in zip(pts("hip"), pts("knee"), pts("ankle"))]
    st.write(f"Front knee angle by frame (release is frame {res['release_frame']})")
    st.line_chart(pd.DataFrame({"Front knee (degrees)": knee}), x_label="Frame", y_label="Degrees")
with t4:
    for name in ("bowling_report.pdf", "annotated.mp4", "keypoints.csv", "report.json"):
        st.download_button(f"Download {name}", files[name], name, key=name)
