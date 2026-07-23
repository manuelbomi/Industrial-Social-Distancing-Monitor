"""
Central configuration for the social-distancing monitor.

Every tunable in the system lives here, and every value can be overridden by
an environment variable (loaded from a `.env` file via python-dotenv if one
is present) instead of editing this file directly. That matters for a real
deployment: the same codebase gets pushed to every edge device, and only the
`.env` file differs per site/camera -- so `config.py` is committed to git,
`.env` never is (see .gitignore).

Import this module once (`import config`) and read its attributes; do not
re-implement these values elsewhere.
"""
import os

try:
    # python-dotenv lets you keep secrets/site-specific values in a local
    # `.env` file (see .env.example) instead of hardcoding them or exporting
    # them by hand every time you open a shell on the device.
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Not fatal: if python-dotenv isn't installed, config still works as long
    # as the equivalent environment variables are exported some other way
    # (e.g. by the systemd unit file's Environment= lines).
    pass

# =============================================================================
# Paths
# =============================================================================
# BASE_DIR anchors every other path to the location of this file rather than
# the current working directory, so `python main.py` works the same whether
# you run it from this folder or launch it from a systemd unit with a
# different WorkingDirectory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Full YOLOv3: 106-layer Darknet-53 backbone, most accurate, needs a GPU
# (Jetson + TensorRT/CUDA) to hit real-time FPS.
YOLO_CFG = os.path.join(MODELS_DIR, "yolov3.cfg")
YOLO_WEIGHTS = os.path.join(MODELS_DIR, "yolov3.weights")

# YOLOv3-tiny: a 13-layer shrunk version, ~3-4x faster and ~5x smaller, at
# a real accuracy cost (particularly on small/far-away people). This is the
# variant that makes CPU-only boards (Raspberry Pi without an accelerator)
# viable for real-time use. See README "Hardware Architecture Decision
# Guide" for the throughput/accuracy trade-off in detail.
YOLO_TINY_CFG = os.path.join(MODELS_DIR, "yolov3-tiny.cfg")
YOLO_TINY_WEIGHTS = os.path.join(MODELS_DIR, "yolov3-tiny.weights")

# Plain-text list of the 80 COCO class names the model was trained on, in
# index order. We only care about index 0 ("person"), but OpenCV's DNN
# module needs this file to build the human-readable class list.
COCO_NAMES = os.path.join(MODELS_DIR, "coco.names")

# Per-camera homography produced by calibration/calibrate.py. This is
# site-specific (it encodes exactly where your camera is pointed and how far
# things are on the ground below it), so it is gitignored -- every deployed
# device/camera needs its own calibration run once, at install time.
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration", "calibration.json")

# Snapshots taken at the moment of a violation, attached to alert emails and
# kept locally as an audit trail. Consider a cron job / logrotate-style
# cleanup on long-running deployments so this directory doesn't grow
# unbounded on a small SD card.
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")

# =============================================================================
# Model selection & inference backend
# =============================================================================
# USE_TINY_MODEL: "1" to load yolov3-tiny instead of full yolov3.
#   Set this to "1" on CPU-only boards (Raspberry Pi with no accelerator)
#   where the full model cannot keep up with live video.
USE_TINY_MODEL = os.environ.get("USE_TINY_MODEL", "0") == "1"

# USE_CUDA: "1" to run inference on an NVIDIA GPU via OpenCV's CUDA DNN
#   backend. Only meaningful on Jetson devices (or an x86 box with an NVIDIA
#   GPU) running an OpenCV build that was compiled with CUDA support -- the
#   pip-installed `opencv-python` wheel does NOT have CUDA support; Jetson's
#   JetPack OS image ships a CUDA-enabled OpenCV build already. Leave "0" on
#   Raspberry Pi / Google Coral / any CPU-only board.
USE_CUDA = os.environ.get("USE_CUDA", "0") == "1"

# Minimum confidence for a raw detection to be kept at all. Lower = more
# detections (including more false positives on cluttered/industrial
# backgrounds); higher = fewer missed people but more false negatives on
# partially-occluded workers (e.g. behind a pallet or machine).
CONFIDENCE_THRESHOLD = 0.5

# Non-Maximum Suppression IoU threshold: when the same person produces
# multiple overlapping candidate boxes, NMS keeps only the highest-confidence
# one and discards others that overlap it by more than this fraction.
# Lower values suppress more aggressively (good in dense crowds where you'd
# otherwise get duplicate boxes on one person); higher values are more
# tolerant of genuinely separate, closely-spaced people.
NMS_THRESHOLD = 0.3

# COCO class index for "person" (row 0 of coco.names). Any other class
# (chair, forklift, etc.) is ignored entirely in yolo_detector.py.
PERSON_CLASS_ID = 0

# YOLOv3's Darknet backbone requires a fixed, multiple-of-32 square input
# resolution. 416x416 is the standard trade-off point; 320x320 is faster but
# less accurate on small/distant people, 608x608 is slower but better at
# range. Changing this does NOT require re-downloading weights.
INPUT_WIDTH = 416
INPUT_HEIGHT = 416

# =============================================================================
# Social distancing rule
# =============================================================================
# The CDC/WHO guideline this project encodes: flag any pair of people closer
# than 6 feet (1.8288 m, rounded to 1.8 m here) measured along the real-world
# ground plane -- NOT pixel distance in the image (see detection/distance.py
# for why that distinction matters).
MIN_SAFE_DISTANCE_M = 1.8

# How many people must be involved in at least one too-close pair before the
# system treats the frame as "in violation" (triggers the buzzer + alert).
# Left configurable because some deployments may want to alert on ANY single
# violating pair (2) while others only care about larger clusters.
VIOLATION_GROUP_SIZE = 2

# =============================================================================
# Camera source
# =============================================================================
# Which camera backend camera/capture.py should use:
#   "usb"        -> any UVC/USB webcam or a laptop's built-in camera, opened
#                   via cv2.VideoCapture(CAMERA_INDEX). Works everywhere,
#                   including for development on a desktop with no edge
#                   hardware at all.
#   "picamera"   -> Raspberry Pi CSI ribbon-cable camera module, via the
#                   picamera2 library (Raspberry Pi OS Bullseye+ only).
#   "jetson_csi" -> Jetson CSI camera (e.g. Raspberry Pi HQ Camera or an
#                   IMX219/IMX477 module) via the nvarguscamerasrc GStreamer
#                   pipeline, which offloads ISP work to the Jetson's
#                   dedicated camera hardware instead of the CPU.
CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE", "usb")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

# Capture resolution. Independent of INPUT_WIDTH/INPUT_HEIGHT above -- the
# detector resizes whatever frame it's given down to its fixed input size,
# so a higher capture resolution mainly costs more CPU in the resize step and
# gives you a nicer-looking overlay/snapshot, not necessarily better
# detections.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# =============================================================================
# Deployment identity (used in alerts, and to tell devices apart in logs)
# =============================================================================
# These two values are what shows up in every alert email/SMS and in the
# benchmark CSV -- set them per physical device so that when "Assembly Line
# 3" pages security at 2am, they know exactly which camera and which zone.
DEVICE_ID = os.environ.get("DEVICE_ID", "IOT-DEVICE-01")
LOCATION_NAME = os.environ.get("LOCATION_NAME", "Unnamed zone")

# =============================================================================
# Headless operation
# =============================================================================
# Real industrial edge deployments almost never have a monitor plugged into
# the device -- they run as a systemd service over SSH/headless. cv2.imshow()
# requires a display server (X11/Wayland) and will throw or hang without one.
# Set HEADLESS=1 in production; leave it 0 only when you have a monitor
# attached for local development/debugging (e.g. during initial camera
# aiming and calibration).
HEADLESS = os.environ.get("HEADLESS", "0") == "1"

# =============================================================================
# Buzzer (audible alarm)
# =============================================================================
# BCM GPIO pin number (NOT physical header pin number) that drives the
# buzzer circuit. Default 18 is a common choice on both Raspberry Pi and
# Jetson 40-pin headers because it supports hardware PWM, though this
# project only ever drives it as a simple on/off digital output. See
# docs/images/buzzer_wiring.svg for the recommended transistor-driven wiring
# (do not wire a loud/high-current industrial siren directly to a GPIO pin).
BUZZER_PIN = int(os.environ.get("BUZZER_PIN", "18"))

# =============================================================================
# Alerting (email / SMS)
# =============================================================================
# Minimum seconds between two alert notifications. Without this, a single
# sustained violation (e.g. two people working shoulder-to-shoulder at a
# station for 10 minutes) would otherwise fire an email on every single
# video frame -- tens of times per second.
ALERT_COOLDOWN_SECONDS = int(os.environ.get("ALERT_COOLDOWN_SECONDS", "30"))

# Master switch for email alerting. Kept separate from "are recipients
# configured" so you can flip alerting off during testing/calibration
# without deleting your recipient list from .env.
EMAIL_ENABLED = os.environ.get("EMAIL_ENABLED", "0") == "1"

# Standard SMTP-over-STARTTLS settings. Defaults target Gmail; if you use
# Gmail, SMTP_PASSWORD must be a 16-character "App Password"
# (myaccount.google.com/apppasswords), NOT your normal login password --
# Gmail rejects plain-password SMTP logins from apps like this one.
SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")

# Comma-separated list of email recipients, split into a clean Python list.
ALERT_EMAIL_TO = [a.strip() for a in os.environ.get("ALERT_EMAIL_TO", "").split(",") if a.strip()]

# SMS is sent as a side effect of email: most US carriers expose a free
# "email-to-SMS" gateway address per phone number (e.g.
# 5551234567@vtext.com for Verizon). We just add these addresses to the same
# outgoing message's recipient list -- no paid SMS API (e.g. Twilio) needed.
# See README for a table of common carrier gateway domains.
SMS_ENABLED = os.environ.get("SMS_ENABLED", "0") == "1"
ALERT_SMS_TO = [a.strip() for a in os.environ.get("ALERT_SMS_TO", "").split(",") if a.strip()]
