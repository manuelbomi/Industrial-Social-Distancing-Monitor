"""
Unified camera source abstraction.

The whole point of this class is that main.py, benchmark.py, and
calibration/calibrate.py never need to know or care whether they're reading
from a USB webcam on a developer's laptop, a Raspberry Pi CSI ribbon camera,
or a Jetson CSI camera going through the hardware ISP -- they just call
`camera.read()` and get back a standard BGR numpy frame either way. This is
what lets the exact same main.py run, unmodified, on every board in the
hardware comparison.
"""
import cv2


class CameraStream:
    """Opens one of three camera backends based on `source`, and exposes the
    same `read()` / `release()` interface regardless of which one it is.
    """

    def __init__(self, source="usb", index=0, width=640, height=480):
        """
        Args:
            source: "usb" | "picamera" | "jetson_csi" (see config.py
                CAMERA_SOURCE for the full description of each).
            index: device index for "usb" mode (0 = first camera OpenCV
                finds -- typically /dev/video0 on Linux). Ignored for the
                other two modes, which address the CSI camera directly.
            width, height: requested capture resolution. Actual resolution
                delivered can differ slightly depending on what modes the
                camera/driver supports.
        """
        self.source = source
        self._picam = None
        self.cap = None

        if source == "picamera":
            # picamera2 is Raspberry Pi's official camera library (successor
            # to the deprecated `picamera` package), preinstalled on
            # Raspberry Pi OS Bullseye and later. Only import it in this
            # branch so the module still imports fine on non-Pi hardware
            # (Jetson, a dev laptop) where the package doesn't exist.
            from picamera2 import Picamera2
            self._picam = Picamera2()
            picam_config = self._picam.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"}
            )
            self._picam.configure(picam_config)
            self._picam.start()

        elif source == "jetson_csi":
            # Jetson CSI cameras are addressed through a GStreamer pipeline
            # rather than a plain /dev/videoN device, because the frames
            # come off the camera through the Jetson's dedicated hardware
            # Image Signal Processor (ISP) via `nvarguscamerasrc` --
            # offloading debayering/ISP work from the CPU/GPU that would
            # otherwise be busy running YOLO inference. Each GStreamer
            # element here does one stage of the pipeline:
            #   nvarguscamerasrc    -> capture raw frames from the CSI sensor
            #   nvvidconv            -> hardware-accelerated colorspace/scale
            #   videoconvert          -> final conversion to plain BGR so
            #                            OpenCV can consume it like any other
            #                            frame.
            pipeline = (
                f"nvarguscamerasrc ! video/x-raw(memory:NVMM), width={width}, height={height}, "
                "format=NV12, framerate=30/1 ! nvvidconv flip-method=0 ! "
                f"video/x-raw, width={width}, height={height}, format=BGRx ! "
                "videoconvert ! video/x-raw, format=BGR ! appsink"
            )
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        else:
            # Generic path: any USB/UVC webcam, or a laptop's built-in
            # camera. This is also what you use for local development on a
            # desktop machine with no edge hardware at all.
            self.cap = cv2.VideoCapture(index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        """Returns (success, frame) exactly like cv2.VideoCapture.read(),
        regardless of which backend is active underneath."""
        if self._picam is not None:
            # picamera2 delivers frames in RGB order; convert to BGR so
            # every downstream consumer (YOLO's blobFromImage, cv2.imshow,
            # cv2.imwrite) sees the same channel order as the other two
            # camera backends.
            frame = self._picam.capture_array()
            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return self.cap.read()

    def release(self):
        """Releases the underlying camera resource. Always call this in a
        `finally` block (see main.py) so the device is freed even if the
        detection loop exits via an exception."""
        if self._picam is not None:
            self._picam.stop()
        elif self.cap is not None:
            self.cap.release()
