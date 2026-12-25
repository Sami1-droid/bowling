import argparse
import json
import sys

from bowler.pipeline import run

ap = argparse.ArgumentParser(description="Fast bowler biomechanics from a side-on video")
ap.add_argument("video")
ap.add_argument("--arm", choices=["l", "r"], default="r", help="bowling arm")
ap.add_argument("--out", default="outputs")
ap.add_argument("--contact", type=int, help="override front foot contact frame")
ap.add_argument("--release", type=int, help="override ball release frame")
ap.add_argument("--start", type=float, default=0, help="start second")
ap.add_argument("--end", type=float, help="end second")
a = ap.parse_args()
try:
    print(json.dumps(run(a.video, a.out, a.arm, a.contact, a.release, a.start, a.end), indent=2))
except ValueError as e:
    sys.exit(f"Error: {e}")
