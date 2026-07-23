"""
Downloads the YOLOv3 model files this project needs (Darknet .cfg
architecture, trained .weights, and the coco.names class list) from the
original Darknet author's public hosting.

These files are fetched at setup time rather than committed to this repo
for two reasons: the full yolov3.weights file is ~248 MB (yolov3-tiny.weights
is ~35 MB) -- too large for a lean git repo -- and fetching the canonical,
byte-for-byte original files avoids any risk of a hand-transcribed .cfg
subtly mismatching the trained .weights (which would fail or silently
mis-detect at inference time, hard to debug).

Usage:
    python download_models.py            # full yolov3 (accurate, GPU-friendly)
    python download_models.py --tiny      # yolov3-tiny (faster, CPU-friendly)
"""
import argparse
import os
import urllib.request

import config

FILES = {
    "coco.names": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
    "yolov3.cfg": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
    "yolov3-tiny.cfg": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg",
    "yolov3-tiny.weights": "https://pjreddie.com/media/files/yolov3-tiny.weights",
}


def download(name, url, dest_dir):
    """Fetches one file into dest_dir, skipping it if already present --
    makes re-running this script after an interrupted download (common on
    a slow/flaky site network connection) cheap and safe."""
    dest_path = os.path.join(dest_dir, name)
    if os.path.exists(dest_path):
        print(f"Already present: {name}")
        return
    print(f"Downloading {name} ...")
    urllib.request.urlretrieve(url, dest_path)
    print(f"Saved to {dest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiny", action="store_true", help="download yolov3-tiny instead of full yolov3")
    args = parser.parse_args()

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    # coco.names is needed by both model variants (same 80-class training
    # set), so it's always fetched regardless of --tiny.
    download("coco.names", FILES["coco.names"], config.MODELS_DIR)
    if args.tiny:
        download("yolov3-tiny.cfg", FILES["yolov3-tiny.cfg"], config.MODELS_DIR)
        download("yolov3-tiny.weights", FILES["yolov3-tiny.weights"], config.MODELS_DIR)
    else:
        download("yolov3.cfg", FILES["yolov3.cfg"], config.MODELS_DIR)
        download("yolov3.weights", FILES["yolov3.weights"], config.MODELS_DIR)


if __name__ == "__main__":
    main()
