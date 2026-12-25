# Fast Bowler Biomechanics AI

Pose estimation (MediaPipe) on a side-on bowling video. Gives an annotated video, key-frame images,
joint angles, keypoint CSV, JSON report and coaching notes.

## Setup
You need **Python 3.10, 3.11 or 3.12** (MediaPipe 0.10.21 does not install on 3.13+).

Windows:

    py -3.11 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

Mac / Linux:

    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run
    streamlit run app.py                     # web app
    python cli.py my_bowling.mp4 --arm r     # command line, results in outputs/
    python -m pytest                         # tests

## How to film
Camera still, at 90 degrees to the pitch, hip height, whole body in frame for the last few strides
and follow-through. One person only. 60-240 fps and bright light. Save slow motion with its true
frame rate, otherwise speed and automatic timing will be wrong.

## How it works
- Ball release: frame where the bowling wrist is highest above the shoulder (an estimate).
- Front foot contact: start of the front ankle's planted phase within 0.5 s before release.
- Check both images. If wrong, set the frames yourself (app checkbox, or `--contact` / `--release`).

## Limits
2D estimates only, affected by camera angle and motion blur. No ball speed, no side bend.
The elbow number is not an ICC legality test. Coaching thresholds are illustrative, not validated.
Not medical advice.

## Full analysis (v2)
Adds back foot contact, action type, weak points with drills, and trimming
(`--start 12 --end 17`, or the two boxes in the app).
Action type is a low-confidence estimate from shoulder and hip width in a side view.
Thresholds are in `bowler/action.py`; they are illustrative, not validated.

## Professional dashboard (v3)
Sidebar inputs, summary cards, tabs, knee angle graph and a PDF report.
