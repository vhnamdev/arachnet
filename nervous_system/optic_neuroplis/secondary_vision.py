import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


LIDAR_DIRECTIONS = (
    "front",
    "front_left",
    "left",
    "rear_left",
    "rear",
    "rear_right",
    "right",
    "front_right",
)


def lidar_sector_index(turns: float | np.ndarray) -> np.int64 | np.ndarray:
    """Map CCW turns from forward to the nearest LiDAR sector center."""
    count = len(LIDAR_DIRECTIONS)
    return np.floor(np.asarray(turns) * count + 0.5).astype(np.int64) % count


class CircularConv1dBlock(nn.Module):
    """
    Conv1d block has padding circular for data scan 360 degree
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2):
        super().__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding=0)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act_fn = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad, self.pad), mode="circular")
        return self.act_fn(self.bn(self.conv(x)))


class SecondaryVision(nn.Module):
    def __init__(
        self,
        num_beams: int = 180,
        min_range: float = 0.05,
        max_range: float = 12.0,
        out_dim: int = 128,
        forward_offset_beams: int = 0,
        *,
        forward_offet_beams: int | None = None,
    ):
        super().__init__()
        self.num_beams = num_beams
        self.min_range = min_range
        self.max_range = max_range
        self.out_dim = out_dim
        # Honor the original keyword spelling for existing callers.
        if forward_offet_beams is not None:
            if forward_offset_beams != 0:
                raise TypeError("Specify only one forward offset")
            forward_offset_beams = forward_offet_beams
        self.forward_offset_beams = forward_offset_beams

        # Lightweight 1D branch for 360° 2D LiDAR: input (B, 3, num_beams)
        # Channel 0: normalized distance [0, 1]
        # Channel 1: circular distance variation between adjacent beams
        # Channel 2: valid beam mask (0 or 1)

        self.encoder = nn.Sequential(
            CircularConv1dBlock(in_ch=3, out_ch=32, kernel_size=5, stride=2),
            CircularConv1dBlock(in_ch=32, out_ch=64, kernel_size=5, stride=2),
            CircularConv1dBlock(in_ch=64, out_ch=128, kernel_size=3, stride=2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),  # ->(B,128)
        )

        self.proj = nn.Sequential(
            nn.Linear(128, out_dim), nn.LayerNorm(out_dim), nn.GELU()
        )

    def _valid_ranges(self, ranges: np.ndarray) -> np.ndarray:
        return (
            np.isfinite(ranges)
            & (ranges >= self.min_range)
            & (ranges <= self.max_range)
        )

    def preprocess(self, ranges: np.ndarray) -> torch.Tensor:
        """
        Preprocess one 360° LiDAR scan frame (1D array of distances, in meters).
        Returns a tensor of shape (1, 3, num_beams).
        """

        ranges = np.asarray(ranges, dtype=np.float32).ravel()
        if ranges.size == 0:
            raise ValueError("Expected a nonempty 360-degree LiDAR scan")

        # Filter error value / out of scan
        valid = self._valid_ranges(ranges)
        clean_ranges = np.where(valid, ranges, self.max_range)
        clean_ranges = np.clip(clean_ranges, self.min_range, self.max_range)

        # Normalize the number of rays to num_beams across a 360° circle
        if len(clean_ranges) != self.num_beams:
            src_pos = np.linspace(0.0, 1.0, num=len(clean_ranges), endpoint=False)
            dst_pos = np.linspace(0.0, 1.0, num=self.num_beams, endpoint=False)

            # Append the start point to the end to ensure the circular interpolation does not become misaligned at the 360° boundary
            src_pos_ext = np.append(src_pos, 1.0)
            r_ext = np.append(clean_ranges, clean_ranges[0])
            v_ext = np.append(valid.astype(np.float32), float(valid[0]))

            r_resampled = np.interp(dst_pos, src_pos_ext, r_ext).astype(np.float32)
            valid_resampled = (np.interp(dst_pos, src_pos_ext, v_ext) > 0.5).astype(
                np.float32
            )
        else:
            r_resampled = clean_ranges
            valid_resampled = valid.astype(np.float32)

        # Adjust the orientation as needed
        if self.forward_offset_beams != 0:
            r_resampled = np.roll(r_resampled, self.forward_offset_beams)
            valid_resampled = np.roll(valid_resampled, self.forward_offset_beams)

        # Normalized distance to [0,1] and caculate circular variation
        norm_r = (r_resampled - self.min_range) / (self.max_range - self.min_range)
        diff_r = np.abs(np.diff(norm_r, prepend=norm_r[-1]))

        feat_360 = np.stack([norm_r, diff_r, valid_resampled], axis=0)
        return torch.from_numpy(feat_360).unsqueeze(0)

    def _directional_distances(self, ranges: np.ndarray) -> dict[str, float | None]:
        # Use original measurements so resampling cannot miss a close obstacle.
        valid = self._valid_ranges(ranges)
        offset_turns = (self.forward_offset_beams % self.num_beams) / self.num_beams
        beam_turns = np.flatnonzero(valid) / ranges.size + offset_turns
        sector_ids = lidar_sector_index(beam_turns)

        nearest = np.full(len(LIDAR_DIRECTIONS), np.inf, dtype=np.float32)
        np.minimum.at(nearest, sector_ids, ranges[valid])
        return {
            direction: float(distance) if np.isfinite(distance) else None
            for direction, distance in zip(LIDAR_DIRECTIONS, nearest)
        }

    def forward(
        self, ranges: np.ndarray, *, return_directions: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float | None]]:
        """Encode a full scan of equally spaced beams ordered counterclockwise.

        Beam 0 points forward when the offset is zero. A positive offset
        rotates measurements toward the left in units of resampled beams.
        With return_directions=True, also return the nearest valid distance
        in meters in each 45-degree sector, or None for a sector with no
        valid measurement. The front sector is centered on 0 degrees.
        """
        device = next(self.parameters()).device
        ranges = np.asarray(ranges, dtype=np.float32).ravel()
        x = self.preprocess(ranges).to(device)
        feat = self.encoder(x)
        embedding = self.proj(feat)
        if return_directions:
            return embedding, self._directional_distances(ranges)
        return embedding
