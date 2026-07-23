"""
YOLOv3 person detection via OpenCV's DNN module.

Why OpenCV DNN instead of the original Darknet binary, PyTorch, or
TensorRT directly? Portability. `cv2.dnn` ships inside the same
`opencv-python` (or CUDA-enabled OpenCV on Jetson) dependency this project
already needs for camera capture and drawing, runs on plain CPU (Raspberry
Pi), and transparently switches to the CUDA backend on Jetson devices with
one flag -- so the exact same Python code and .cfg/.weights files are used
for every board in the hardware comparison, which is the whole point of
`benchmark.py`. The trade-off is raw speed: a hand-tuned TensorRT engine on
Jetson will out-perform `cv2.dnn`'s CUDA backend by a meaningful margin. See
the README's "Hardware Architecture Decision Guide" for when that trade-off
is worth making.
"""
import cv2
import numpy as np


class PersonDetector:
    """Wraps a YOLOv3 (or YOLOv3-tiny) Darknet model and exposes a single
    `detect(frame)` method that returns only "person" detections, already
    non-max-suppressed, with a computed ground-contact point per person.

    Runs identically on Raspberry Pi (CPU backend) and Jetson devices (CUDA
    backend when OpenCV was built with CUDA support), so the same detection
    code is shared across every platform being compared.
    """

    def __init__(self, cfg_path, weights_path, names_path, input_size=(416, 416),
                 confidence_threshold=0.5, nms_threshold=0.3, person_class_id=0,
                 use_cuda=False):
        """
        Args:
            cfg_path: path to the Darknet .cfg file describing the network
                architecture (layers, filter counts, anchors, etc).
            weights_path: path to the matching .weights binary (trained on
                COCO -- must correspond to the same architecture as cfg_path,
                i.e. don't mix a yolov3.cfg with yolov3-tiny.weights).
            names_path: path to coco.names, the newline-separated list of
                the 80 class labels the model was trained to output, in
                index order. Only used here to size-check; index lookups
                elsewhere use PERSON_CLASS_ID directly.
            input_size: (width, height) the network expects. Must match what
                the .cfg file was trained/designed for -- 416x416 is the
                YOLOv3 standard. Larger = more accurate on small/far objects
                but slower; must be a multiple of 32.
            confidence_threshold: minimum class-confidence score (0-1) for a
                raw detection to be considered at all, before NMS.
            nms_threshold: IoU threshold used by Non-Max Suppression to
                collapse multiple overlapping boxes for the same real person
                down to a single box.
            person_class_id: COCO class index to keep (0 = "person"); every
                other class YOLO detects (car, chair, ...) is discarded.
            use_cuda: if True, run the forward pass on the GPU via OpenCV's
                CUDA DNN backend/target (Jetson only -- requires a CUDA-
                enabled OpenCV build, which is NOT what `pip install
                opencv-python` gives you). If False, runs on CPU.
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.person_class_id = person_class_id
        self.input_size = input_size

        with open(names_path, "r") as f:
            self.class_names = [line.strip() for line in f.readlines()]

        # readNetFromDarknet parses the .cfg architecture and loads the
        # matching trained weights into it -- this IS the "model load" step,
        # and on a Raspberry Pi with the full yolov3.weights (~248 MB) this
        # can take several seconds; that cost is paid once at startup, not
        # per-frame.
        self.net = cv2.dnn.readNetFromDarknet(cfg_path, weights_path)

        if use_cuda:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        # YOLOv3's Darknet architecture produces detections at THREE output
        # layers (one per detection "scale" -- coarse/medium/fine, which is
        # how YOLO detects both large nearby people and small distant ones
        # in the same pass). getUnconnectedOutLayers() returns the indices
        # of those three layers so forward() knows to return all of them,
        # not just the network's final layer.
        layer_names = self.net.getLayerNames()
        # OpenCV has changed the return shape of getUnconnectedOutLayers()
        # across versions (nested [[i], [j], [k]] vs flat [i, j, k]);
        # np.array(...).flatten() normalizes both cases so this code doesn't
        # break on a version bump.
        out_indices = np.array(self.net.getUnconnectedOutLayers()).flatten()
        # Layer indices from OpenCV are 1-based, hence the "- 1".
        self.output_layers = [layer_names[i - 1] for i in out_indices]

    def detect(self, frame):
        """Run one forward pass and return every detected person.

        Args:
            frame: a single BGR image (as returned by cv2.VideoCapture /
                CameraStream.read()), any resolution.

        Returns:
            A list of dicts, one per detected person, each with:
                "box": (x, y, w, h) top-left corner + size, in the ORIGINAL
                    frame's pixel coordinates (already scaled back up from
                    the network's fixed input_size).
                "confidence": the class-confidence score (0-1) that survived
                    NMS.
                "foot_point": (x, y) pixel coordinates of the bottom-center
                    of the bounding box -- i.e. approximately where the
                    person's feet meet the floor. This, not the box center,
                    is what detection/distance.py measures distance between,
                    because it is the point that actually lies on the
                    ground plane the homography calibration maps -- a
                    tall person's head is much further from the camera's
                    optical center than their feet are, in a way that would
                    distort a center-point-based measurement.
        """
        h, w = frame.shape[:2]

        # blobFromImage does three things in one call: (1) resize to
        # input_size, (2) scale pixel values from [0, 255] to [0, 1]
        # (the `1/255.0` factor), (3) swap channel order from OpenCV's BGR
        # to the RGB order Darknet was trained on (`swapRB=True`).
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, self.input_size, swapRB=True, crop=False)
        self.net.setInput(blob)

        # The actual inference call -- this is the expensive part, and the
        # thing benchmark.py times. Returns one array per output layer
        # requested (three, for YOLOv3's three detection scales).
        layer_outputs = self.net.forward(self.output_layers)

        boxes, confidences = [], []
        for output in layer_outputs:
            # Each row is one candidate detection: [center_x, center_y,
            # width, height, objectness, class_0_score, class_1_score, ...].
            # Coordinates are normalized to [0, 1] relative to input_size,
            # which is why they get multiplied back up by the ORIGINAL
            # frame's (w, h) below, not input_size.
            for detection in output:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])

                # Discard immediately if it's not a person, or if it's a
                # person but below our confidence bar -- cheaper to skip
                # here than to carry every non-person detection through NMS.
                if class_id != self.person_class_id or confidence < self.confidence_threshold:
                    continue

                box = detection[0:4] * np.array([w, h, w, h])
                center_x, center_y, width, height = box.astype("int")
                x = int(center_x - width / 2)
                y = int(center_y - height / 2)
                boxes.append([x, y, int(width), int(height)])
                confidences.append(confidence)

        # Non-Max Suppression: YOLO's three detection scales frequently
        # produce several overlapping boxes for the same real person. NMS
        # keeps the highest-confidence box in each overlapping cluster and
        # drops the rest, based on the IoU (nms_threshold) between them.
        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)

        results = []
        # NMSBoxes' return shape also varies by OpenCV version (list of
        # ints vs list of [int] pairs); flatten() normalizes it, and it
        # safely produces an empty array (skipping this loop) when nobody
        # was detected at all -- no separate empty-check needed.
        for i in np.array(indices).flatten():
            x, y, width, height = boxes[i]
            foot_point = (x + width // 2, y + height)
            results.append({
                "box": (x, y, width, height),
                "confidence": confidences[i],
                "foot_point": foot_point,
            })
        return results
