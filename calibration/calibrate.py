"""
Interactive ground-plane calibration tool.

Run this ONCE per camera, at install time, and again any time the camera is
physically moved, re-aimed, re-focused, or re-mounted -- the homography it
produces is only valid for the exact position/angle/lens the camera had
when you ran this tool.

Physical setup:
    1. Place 4 markers on the floor within the camera's field of view.
       A taped-out rectangle (e.g. 2m x 2m) works well because it makes
       entering world coordinates trivial, but the 4 points do NOT need to
       form a rectangle or even be coplanar-symmetric -- any 4 points on the
       floor, not all in a line, work mathematically. Spread them out to
       cover as much of the region you actually want to monitor as
       possible; homography accuracy degrades outside the convex hull of
       your calibration points.
    2. Measure each marker's real-world (x, y) position in meters with a
       tape measure, relative to any single fixed origin point of your
       choosing (e.g. "point 1 is the origin, (0, 0)").
    3. Run this tool and click the 4 points in the image in the SAME ORDER
       you measured them -- the tool has no way to know which clicked pixel
       corresponds to which measured point other than click order.

Output: calibration/calibration.json, consumed by
detection/distance.py's GroundPlaneCalibration class.

Usage:
    python calibration/calibrate.py --source 0
    python calibration/calibrate.py --source path/to/sample_frame.jpg
"""
import argparse
import json
import sys

import cv2

# Module-level list because cv2's mouse callback API (set via
# setMouseCallback) doesn't give us a clean way to bind to an instance
# method with extra state -- simplest to just accumulate clicks here in a
# short-lived script.
points = []


def on_click(event, x, y, flags, param):
    """cv2 mouse callback: records left-clicks as calibration points, up to
    4 (the exact number a homography needs). Additional clicks past 4 are
    ignored until 'r' resets the list."""
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Point {len(points)}: ({x}, {y})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="camera index or image/video path")
    parser.add_argument("--output", default="calibration/calibration.json")
    args = parser.parse_args()

    # Accept either a numeric camera index ("0") or a file path (a saved
    # still photo, or a short video clip) -- useful for calibrating from a
    # snapshot taken on-site with a phone rather than needing the actual
    # deployed camera live in front of you while you type.
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read a frame from the given camera/video/image source")

    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_click)

    print("Click the 4 ground reference points in the SAME order you measured them.")
    print("Press 'r' to reset, 'q' to confirm once 4 points are selected, Esc to cancel.")

    while True:
        # Redraw every loop iteration (rather than drawing once) so already-
        # placed points/labels stay visible as you click subsequent ones.
        display = frame.copy()
        for idx, p in enumerate(points):
            cv2.circle(display, p, 5, (0, 0, 255), -1)
            cv2.putText(display, str(idx + 1), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("calibration", display)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key == ord("q") and len(points) == 4:
            break
        elif key == 27:  # Esc
            sys.exit("Calibration cancelled")

    cv2.destroyAllWindows()

    world_points = []
    print("\nEnter the measured real-world (x, y) position in meters for each point,")
    print("relative to a common origin (e.g. point 1 = 0,0).")
    for idx in range(4):
        raw = input(f"World coordinates for point {idx + 1} as 'x,y' (meters): ")
        x_str, y_str = raw.split(",")
        world_points.append([float(x_str), float(y_str)])

    # This exact {"image_points": ..., "world_points_m": ...} schema is what
    # detection/distance.py's GroundPlaneCalibration.__init__ expects --
    # keep the two in sync if you ever change this format.
    data = {"image_points": [list(p) for p in points], "world_points_m": world_points}
    with open(args.output, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved calibration to {args.output}")


if __name__ == "__main__":
    main()
