"""
Cross-device FPS benchmark.

Run this exact same script, unmodified, on every board you're evaluating
(Raspberry Pi, Jetson Nano, Jetson Orin, ...) pointed at the same source
video/camera, to produce an apples-to-apples throughput comparison. Results
append to benchmark_results.csv (one row per run) so you can accumulate
numbers across many devices/configurations over time and compare them in a
spreadsheet -- this is what backs the numbers architects should actually
trust in the README's hardware comparison table, since published
third-party benchmarks rarely match your exact model variant, resolution,
and confidence threshold.

Only the detector's forward pass (`detector.detect(frame)`) is timed --
camera read and any drawing/display are deliberately excluded, so the
benchmark measures pure model throughput on this hardware's compute
(CPU/GPU/accelerator), not I/O speed or display overhead.

Usage:
    python benchmark.py --source 0 --device-label "Jetson Nano"
    python benchmark.py --source sample.mp4 --device-label "Raspberry Pi 4" --frames 300
"""
import argparse
import csv
import os
import platform
import time

import cv2

import config
from detection.yolo_detector import PersonDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0", help="camera index or video file path")
    parser.add_argument("--frames", type=int, default=200,
                         help="number of frames to time (more = more stable average, longer run)")
    parser.add_argument("--device-label", default=platform.node(),
                         help="free-text label identifying this board in the CSV, e.g. 'Jetson Orin Nano'")
    parser.add_argument("--output", default=os.path.join(config.BASE_DIR, "benchmark_results.csv"))
    args = parser.parse_args()

    # Uses whatever model/backend is currently selected in config.py (via
    # env vars / .env) -- run this once with USE_TINY_MODEL=0 and once with
    # =1, and once with USE_CUDA=0 vs =1 on CUDA-capable boards, to build up
    # the full comparison matrix rather than assuming one setting for all
    # hardware.
    if config.USE_TINY_MODEL:
        cfg, weights, model_name = config.YOLO_TINY_CFG, config.YOLO_TINY_WEIGHTS, "yolov3-tiny"
    else:
        cfg, weights, model_name = config.YOLO_CFG, config.YOLO_WEIGHTS, "yolov3"

    detector = PersonDetector(
        cfg_path=cfg, weights_path=weights, names_path=config.COCO_NAMES,
        input_size=(config.INPUT_WIDTH, config.INPUT_HEIGHT),
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
        nms_threshold=config.NMS_THRESHOLD, person_class_id=config.PERSON_CLASS_ID,
        use_cuda=config.USE_CUDA,
    )

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    frame_times = []
    for _ in range(args.frames):
        ok, frame = cap.read()
        if not ok:
            # Source ran out of frames (e.g. a short test video looped
            # once) before hitting --frames -- report on however many we
            # actually got rather than erroring, so a short clip still
            # produces a usable (if noisier) result.
            break
        start = time.perf_counter()
        detector.detect(frame)
        frame_times.append(time.perf_counter() - start)
    cap.release()

    if not frame_times:
        raise SystemExit("No frames were processed - check --source")

    avg_fps = 1.0 / (sum(frame_times) / len(frame_times))
    print(f"Device: {args.device_label} | Model: {model_name} | CUDA: {config.USE_CUDA} "
          f"| Frames: {len(frame_times)} | Avg FPS: {avg_fps:.2f}")

    # Append rather than overwrite, and write the header only the first
    # time the file is created, so results from many separate benchmark
    # runs (different devices, different days) accumulate in one file.
    write_header = not os.path.exists(args.output)
    with open(args.output, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["device_label", "model", "use_cuda", "frames", "avg_fps"])
        writer.writerow([args.device_label, model_name, config.USE_CUDA, len(frame_times), f"{avg_fps:.2f}"])


if __name__ == "__main__":
    main()
