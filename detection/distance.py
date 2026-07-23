r"""
Ground-plane distance measurement via homography.

THE CORE PROBLEM this file solves: a camera's image is a *perspective*
projection of the 3D world onto a 2D plane. Two people standing 1.8 m apart
near the bottom of the frame (close to the camera) will be many pixels
apart; two people standing 1.8 m apart near the top of the frame (far from
the camera) will be only a few pixels apart. A naive "if bounding boxes are
within N pixels of each other" rule is therefore only correct at one exact
distance from the camera and increasingly wrong everywhere else in the
frame -- which is disqualifying for a safety system.

THE FIX is a planar homography: a 3x3 matrix that maps any pixel coordinate
lying on the floor to its true real-world (x, y) position in meters, and
vice versa. A homography is exactly determined by 4 point correspondences
(image pixel <-> real-world position), which is why calibration/calibrate.py
asks you to click exactly 4 points and enter their tape-measured positions.
Once computed, every person's foot-point can be projected into real-world
meters and compared with ordinary Euclidean distance -- accurate anywhere in
the frame, regardless of camera height, tilt angle, or how wide the lens is.

    image plane (pixels, perspective-distorted)      world plane (meters, flat/metric)
        .------------------.                              .------------.
       /                    \        homography H         |            |
      /   o <- far, small\    \    ------------------->    |  o    o    |
     /                     \   \                           |            |
    /____o__________o________\  \                          |____________|
     near, big spacing looks huge                     true spacing is correct
                                                        everywhere in this view

This is the same technique used for camera-based sports analytics (mapping
players onto a top-down pitch), parking-lot occupancy systems, and most
published "AI social distancing detector" reference implementations (e.g.
Landing AI's, PyImageSearch's) -- it is standard practice for this problem,
not a one-off hack.
"""
import json

import cv2
import numpy as np


class GroundPlaneCalibration:
    """Loads a per-camera homography from calibration.json and converts
    pixel coordinates on the ground plane to real-world coordinates in
    meters, so that "distance between two people" means actual physical
    distance rather than raw pixel distance.
    """

    def __init__(self, calibration_path):
        """
        Args:
            calibration_path: path to a JSON file (produced by
                calibration/calibrate.py) with two parallel 4-point lists:
                "image_points": [[px, py], ...] x4, and "world_points_m":
                [[wx, wy], ...] x4, where entry i in each list is the same
                physical point on the floor, described in pixel space and
                in real-world meters (relative to any fixed origin)
                respectively.

        Raises:
            ValueError: if either list doesn't have exactly 4 points, or if
                OpenCV cannot compute a valid homography from them (e.g. the
                4 points are collinear/degenerate).
        """
        with open(calibration_path, "r") as f:
            data = json.load(f)

        image_points = np.array(data["image_points"], dtype=np.float32)
        world_points = np.array(data["world_points_m"], dtype=np.float32)

        if len(image_points) != 4 or len(world_points) != 4:
            raise ValueError("Calibration requires exactly 4 point correspondences")

        # findHomography solves for the 3x3 projective transform that maps
        # each image_point to its corresponding world_point. With exactly 4
        # non-degenerate point pairs the system is exactly determined (no
        # least-squares fitting needed, though findHomography can also
        # handle >4 pairs with RANSAC if you extend calibrate.py later).
        self.homography, _ = cv2.findHomography(image_points, world_points)
        if self.homography is None:
            raise ValueError("Could not compute a homography from the given points")

    def image_to_world(self, point):
        """Projects one pixel coordinate on the ground plane into real-world
        (x, y) meters, using homogeneous coordinates.

        Args:
            point: (pixel_x, pixel_y) -- must lie on (or very near) the
                floor plane that was calibrated; projecting a point that
                is NOT on the ground plane (e.g. someone's head) through a
                ground-plane homography gives a meaningless result, which
                is why yolo_detector.py hands us foot_point rather than the
                box center.

        Returns:
            (world_x, world_y) in meters, in the same coordinate system used
            when you typed in world_points_m during calibration.
        """
        px, py = point
        # Homogeneous coordinates: append a 1 so the 3x3 matrix multiply can
        # represent the perspective (not just linear) mapping in one step.
        vec = np.array([px, py, 1.0], dtype=np.float64)
        mapped = self.homography @ vec
        # Un-homogenize: divide through by the third (w) component to get
        # back to a normal 2D point. This division is exactly what makes a
        # homography "projective" rather than a simple affine transform.
        mapped /= mapped[2]
        return float(mapped[0]), float(mapped[1])

    def distance_m(self, point_a, point_b):
        """Real-world straight-line distance, in meters, between two pixel
        points on the ground plane -- ordinary Euclidean distance, but
        computed AFTER projecting both points into the metric world plane
        rather than on the raw, perspective-distorted pixel coordinates."""
        ax, ay = self.image_to_world(point_a)
        bx, by = self.image_to_world(point_b)
        return float(np.hypot(ax - bx, ay - by))


def find_violations(people, calibration, min_safe_distance_m):
    """Checks every pair of detected people and flags those closer than the
    safe-distance threshold.

    This is intentionally an O(n^2) all-pairs comparison rather than
    anything spatially indexed (e.g. a KD-tree): n is the number of people
    visible in one camera's frame, which even in a busy industrial scene is
    rarely more than a few dozen, so the simple approach is both fast enough
    and far easier to verify correct -- not a place to prematurely optimize.

    Args:
        people: list of detections as returned by PersonDetector.detect(),
            each with a "foot_point" key.
        calibration: a GroundPlaneCalibration instance for this camera.
        min_safe_distance_m: threshold in meters (config.MIN_SAFE_DISTANCE_M,
            1.8 m / 6 ft by default).

    Returns:
        (violating_indices, pairs):
            violating_indices: a set of indices into `people` for everyone
                involved in at least one too-close pair -- used by
                main.py to color that person's box red.
            pairs: a list of (i, j, distance_m) for every pair closer than
                the threshold -- used to draw the connecting line and
                distance label between them.
    """
    violating_indices = set()
    pairs = []
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            d = calibration.distance_m(people[i]["foot_point"], people[j]["foot_point"])
            if d < min_safe_distance_m:
                violating_indices.add(i)
                violating_indices.add(j)
                pairs.append((i, j, d))
    return violating_indices, pairs
