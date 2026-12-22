import numpy as np


class DepthEncoder:
    def __init__(self, min_depth_m: float, max_depth_m: float):
        if not (np.isfinite(min_depth_m) and np.isfinite(max_depth_m)):
            raise ValueError("Depth limits must be finite")
        if not 0 < min_depth_m < max_depth_m:
            raise ValueError("Expected 0 < min_depth_m < max_depth_m")
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m

    def filter_depth(self, depth_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Return clean_depth_m and valid_mask with same (H,W)
        """
        if depth_m.ndim != 2 or depth_m.size == 0:
            raise ValueError("Depth must be a nonempty 2D array")

        valid_mask = (
            np.isfinite(depth_m)
            & (depth_m >= self.min_depth_m)
            & (depth_m <= self.max_depth_m)
        )
        clean_depth_m = np.where(valid_mask, depth_m, np.float32(0))

        return clean_depth_m, valid_mask

    def region_depths(self, depth_m: np.ndarray) -> dict[str, float | None]:
        """Return the 10th percentile of valid depth in each horizontal region."""
        clean_depth_m, valid_mask = self.filter_depth(depth_m)

        width = clean_depth_m.shape[1]
        cut1 = width // 3
        cut2 = 2 * width // 3

        regions = {
            "left": slice(None, cut1),
            "center": slice(cut1, cut2),
            "right": slice(cut2, None),
        }

        distances = {}
        for name, columns in regions.items():
            values = clean_depth_m[:, columns][valid_mask[:, columns]]
            distances[name] = float(np.percentile(values, 10)) if values.size else None
        return distances
