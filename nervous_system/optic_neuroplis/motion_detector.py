import cv2
import numpy as np


class MotionDetector:
    """Detect image changes between consecutive frames from one camera."""

    def __init__(
        self,
        *,
        intensity_threshold: int = 25,
        min_changed_ratio: float = 0.005,
    ):
        if not 0 <= intensity_threshold < 255:
            raise ValueError("intensity_threshold must be in [0, 255)")
        if not 0 < min_changed_ratio <= 1:
            raise ValueError("min_changed_ratio must be in (0, 1]")
        self.intensity_threshold = intensity_threshold
        self.min_changed_ratio = min_changed_ratio
        self._previous_gray: np.ndarray | None = None

    def detect(self, img_bgr: np.ndarray) -> dict:
        """Return the changed pixel ratio and an optional (x, y, w, h) box."""
        if (
            img_bgr.ndim != 3
            or img_bgr.shape[2] != 3
            or img_bgr.size == 0
            or img_bgr.dtype != np.uint8
        ):
            raise ValueError("Expected a nonempty uint8 BGR image of shape (H, W, 3)")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        previous = self._previous_gray
        self._previous_gray = gray

        if previous is None or previous.shape != gray.shape:
            return {"has_motion": False, "changed_ratio": 0.0, "bbox_xywh": None}

        difference = cv2.absdiff(gray, previous)
        _, changed = cv2.threshold(
            difference, self.intensity_threshold, 255, cv2.THRESH_BINARY
        )
        changed_ratio = cv2.countNonZero(changed) / changed.size
        has_motion = changed_ratio >= self.min_changed_ratio
        return {
            "has_motion": has_motion,
            "changed_ratio": changed_ratio,
            "bbox_xywh": cv2.boundingRect(changed) if has_motion else None,
        }
