"""
Real-time social-distancing monitor -- the entry point that wires every
other module together into the live detection loop:

    camera --> YOLOv3 person detector --> ground-plane distance check
      --> [violation?] --> buzzer + email/SMS alert + snapshot
      --> overlay drawing --> on-screen display (unless headless)

Run directly: `python main.py`. Press 'q' to quit (only possible in
non-headless mode -- see config.HEADLESS). For unattended/production
deployment, run this under the provided systemd unit
(systemd/social-distancing-monitor.service) instead of an interactive
terminal; see README.md's Deployment Guide.
"""
import os
import time

import cv2

import config
from alerts.buzzer import Buzzer
from alerts.notifier import ViolationNotifier
from camera.capture import CameraStream
from detection.distance import GroundPlaneCalibration, find_violations
from detection.yolo_detector import PersonDetector


def build_detector():
    """Constructs the YOLO detector using whichever model/backend config.py
    selects (full vs tiny, CPU vs CUDA) -- kept as its own function so
    benchmark.py can build an identically-configured detector without
    duplicating this wiring."""
    if config.USE_TINY_MODEL:
        cfg, weights = config.YOLO_TINY_CFG, config.YOLO_TINY_WEIGHTS
    else:
        cfg, weights = config.YOLO_CFG, config.YOLO_WEIGHTS
    return PersonDetector(
        cfg_path=cfg,
        weights_path=weights,
        names_path=config.COCO_NAMES,
        input_size=(config.INPUT_WIDTH, config.INPUT_HEIGHT),
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
        nms_threshold=config.NMS_THRESHOLD,
        person_class_id=config.PERSON_CLASS_ID,
        use_cuda=config.USE_CUDA,
    )


def draw_overlay(frame, people, violating_indices, pairs):
    """Draws the human-readable visualization onto `frame` in place, and
    also returns it (for chaining). Purely cosmetic -- has zero effect on
    detection logic, alerting, or the buzzer, all of which have already
    happened by the time this runs. Safe to skip entirely (e.g. to save
    CPU on a very constrained board) since it's only useful when
    config.HEADLESS is False or when saving annotated snapshots.

    Drawing choices:
        - Green box  = person not currently in a violating pair.
        - Red box    = person IS part of at least one too-close pair.
        - Red line + distance label between every violating pair, so a
          human reviewing a snapshot can immediately see WHY it fired,
          not just that it fired.
    """
    for idx, person in enumerate(people):
        x, y, w, h = person["box"]
        color = (0, 0, 255) if idx in violating_indices else (0, 200, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, person["foot_point"], 4, color, -1)

    for i, j, dist_m in pairs:
        cv2.line(frame, people[i]["foot_point"], people[j]["foot_point"], (0, 0, 255), 2)
        mid = (
            (people[i]["foot_point"][0] + people[j]["foot_point"][0]) // 2,
            (people[i]["foot_point"][1] + people[j]["foot_point"][1]) // 2,
        )
        cv2.putText(frame, f"{dist_m:.1f}m", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    status = f"Violations: {len(violating_indices)} / {len(people)} people"
    status_color = (0, 0, 255) if violating_indices else (0, 200, 0)
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    return frame


def main():
    os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)

    # --- One-time setup: everything here is paid for once at startup, not
    # per-frame. On a Raspberry Pi loading the full yolov3.weights, this
    # step alone can take several seconds -- expected, not a bug.
    detector = build_detector()
    calibration = GroundPlaneCalibration(config.CALIBRATION_FILE)
    camera = CameraStream(config.CAMERA_SOURCE, config.CAMERA_INDEX,
                           config.FRAME_WIDTH, config.FRAME_HEIGHT)
    buzzer = Buzzer(config.BUZZER_PIN)
    notifier = ViolationNotifier(
        smtp_host=config.SMTP_HOST, smtp_port=config.SMTP_PORT,
        smtp_user=config.SMTP_USER, smtp_password=config.SMTP_PASSWORD,
        email_to=config.ALERT_EMAIL_TO if config.EMAIL_ENABLED else [],
        sms_to=config.ALERT_SMS_TO if config.SMS_ENABLED else [],
        device_id=config.DEVICE_ID, location_name=config.LOCATION_NAME,
        cooldown_seconds=config.ALERT_COOLDOWN_SECONDS,
    )

    # Printed once at startup so `journalctl -u social-distancing-monitor`
    # immediately tells you whether the buzzer is really wired up
    # ("jetson"/"raspberry_pi") or just being simulated in the console --
    # the single most common "why didn't the alarm go off" question.
    print(f"[main] buzzer mode: {buzzer.mode}")
    print(f"[main] headless: {config.HEADLESS}")

    prev_time = time.time()
    try:
        # --- The live loop. Runs until the camera stops delivering frames,
        # 'q' is pressed (non-headless only), or the process is killed
        # (e.g. by systemd on service stop/restart) -- in every case the
        # `finally` block below still runs and releases hardware cleanly.
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera read failed, stopping")
                break

            # 1. Detect every person in the frame (YOLOv3 forward pass).
            people = detector.detect(frame)

            # 2. Project each person's foot-point into real-world meters
            # and flag every pair closer than config.MIN_SAFE_DISTANCE_M.
            violating_indices, pairs = find_violations(
                people, calibration, config.MIN_SAFE_DISTANCE_M
            )

            # 3. Act on the violation: only trigger the buzzer/alert once
            # at least VIOLATION_GROUP_SIZE people are involved, not on a
            # single lone violating pair-of-one (which can't happen anyway,
            # since a "pair" is always 2) -- this threshold exists so a
            # deployment can require e.g. 3+ people clustered before it
            # escalates, if a site wants to tolerate brief 2-person passes.
            is_violation = len(violating_indices) >= config.VIOLATION_GROUP_SIZE
            if is_violation:
                buzzer.on()
                # Snapshot filename uses a Unix timestamp so files sort
                # chronologically by name with no extra parsing needed.
                snapshot_path = os.path.join(
                    config.SNAPSHOT_DIR, f"violation_{int(time.time())}.jpg"
                )
                cv2.imwrite(snapshot_path, frame)
                # notifier.notify() internally no-ops if still on cooldown,
                # so it's safe/cheap to call every single frame a violation
                # is active rather than tracking edge-transitions here.
                notifier.notify(len(violating_indices), snapshot_path)
            else:
                # Unconditionally turn the buzzer off on every non-violating
                # frame (not just once on the falling edge) so a missed
                # frame or restart can never leave it stuck on.
                buzzer.off()

            # 4. Cosmetic overlay -- boxes, connecting lines, distance
            # labels, violation counter. Computed even in headless mode
            # because it's also baked into the saved snapshot image, which
            # is what actually reaches a human via email/SMS.
            frame = draw_overlay(frame, people, violating_indices, pairs)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # cv2.imshow/waitKey require a display server (X11/Wayland) and
            # will error or hang on a headless edge box with no monitor
            # attached -- config.HEADLESS gates both calls off entirely for
            # production deployments (see README "Headless operation").
            if not config.HEADLESS:
                cv2.imshow("COVID-19 Social Distancing Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Runs on normal exit, on an unhandled exception, AND on SIGTERM
        # (which is how systemd asks a service to stop) -- guarantees the
        # camera is released and the buzzer is left OFF rather than stuck
        # on, no matter how the loop above ends.
        camera.release()
        buzzer.off()
        buzzer.cleanup()
        if not config.HEADLESS:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
