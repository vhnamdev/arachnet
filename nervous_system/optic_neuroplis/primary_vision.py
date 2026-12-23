import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights


class PrimaryVision(nn.Module):
    def __init__(
        self,
        image_size=224,
        base_crop_ratio=0.6,
        min_crop_ratio=0.35,
        max_crop_ratio=0.9,
        out_dim=512,
        freeze_backbone=True,
    ):
        super().__init__()

        self.image_size = image_size
        self.base_crop_ratio = base_crop_ratio
        self.min_crop_ratio = min_crop_ratio
        self.max_crop_ratio = max_crop_ratio

        # Image processing
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        # Visual periph encoder
        self.periph_encoder = nn.Sequential(
            # Layer 1
            nn.Conv2d(
                in_channels=3, out_channels=32, kernel_size=3, stride=2, padding=1
            ),
            nn.BatchNorm2d(32),
            nn.GELU(),
            # Layer 2
            nn.Conv2d(
                in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1
            ),
            nn.BatchNorm2d(64),
            nn.GELU(),
            # Layer 3
            nn.Conv2d(
                in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1
            ),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),  # -> (B,128)
        )

        weights = ConvNeXt_Tiny_Weights.DEFAULT
        backbone = convnext_tiny(weights=weights)
        self.fovea_encoder = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten(),  # -> (B,768)
        )

        if freeze_backbone:
            for param in self.fovea_encoder.parameters():
                param.requires_grad = False

        # Fusion: fusion foveal's features and Peripheral to out_dim
        self.fusion = nn.Sequential(
            nn.Linear(768 + 128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def estimate_fovea(self, img_bgr: np.ndarray):
        """
        Estimate the normalized [0..1] center of attention (cx, cy) and an adaptive crop ratio
        based on edge/detail strength (Laplacian).
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        lap = cv2.GaussianBlur(lap, (15, 15), 0)

        if float(lap.sum()) < 1e-5:
            return 0.5, 0.5, self.base_crop_ratio

        _, max_val, _, max_loc = cv2.minMaxLoc(lap)
        cx = max_loc[0] / max(w - 1, 1)
        cy = max_loc[1] / max(h - 1, 1)

        mean_density = float(np.clip(lap.mean() / max(max_val, 1e-5), 0.0, 1.0))
        crop_ratio = self.max_crop_ratio - mean_density * (
            self.max_crop_ratio - self.min_crop_ratio
        )

        crop_ratio = float(
            np.clip(crop_ratio, self.min_crop_ratio, self.max_crop_ratio)
        )
        return cx, cy, crop_ratio

    @staticmethod
    def crop_bounds(
        image_shape: tuple[int, int], cx: float, cy: float, crop_ratio: float
    ) -> tuple[int, int, int, int]:
        """Return the pixel bounds used for the foveal crop."""
        h, w = image_shape
        crop_w = max(1, int(round(w * crop_ratio)))
        crop_h = max(1, int(round(h * crop_ratio)))
        center_x = int(round(cx * (w - 1)))
        center_y = int(round(cy * (h - 1)))
        x1 = int(np.clip(center_x - crop_w // 2, 0, max(0, w - crop_w)))
        y1 = int(np.clip(center_y - crop_h // 2, 0, max(0, h - crop_h)))
        return x1, y1, min(w, x1 + crop_w), min(h, y1 + crop_h)

    def foveate(self, img_bgr: np.ndarray, cx: float, cy: float, crop_ratio: float):
        """
        Create 2 input images using OpenCV:
        - foveal_rgb: a crop centered at (cx, cy) based on `crop_ratio`, resized to (image_size, image_size)
        - periph_rgb: the full image with a slight blur applied to the peripheral regions (peripheral blur)
        """
        h, w = img_bgr.shape[:2]

        center_x = int(round(cx * (w - 1)))
        center_y = int(round(cy * (h - 1)))
        x1, y1, x2, y2 = self.crop_bounds((h, w), cx, cy, crop_ratio)

        foveal_bgr = img_bgr[y1:y2, x1:x2]
        foveal_bgr = cv2.resize(
            foveal_bgr,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )

        blurred_bgr = cv2.GaussianBlur(img_bgr, (21, 21), 0)
        mask = np.zeros((h, w), dtype=np.float32)
        radius = max(16, int(min(h, w) * crop_ratio * 0.5))
        cv2.circle(mask, (center_x, center_y), radius, 1.0, thickness=-1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)[..., None]

        periph_bgr = img_bgr.astype(np.float32) * mask + blurred_bgr.astype(
            np.float32
        ) * (1.0 - mask)

        periph_bgr = np.clip(periph_bgr, 0, 255).astype(np.uint8)

        foveal_rgb = cv2.cvtColor(foveal_bgr, cv2.COLOR_BGR2RGB)
        periph_rgb = cv2.cvtColor(periph_bgr, cv2.COLOR_BGR2RGB)
        return foveal_rgb, periph_rgb

    def forward(
        self,
        img_bgr: np.ndarray,
        *,
        fovea_hint: tuple[float, float, float] | None = None,
    ):
        """
        Takes an OpenCV image in BGR format (H, W, 3), uint8.
        An optional (cx, cy, crop_ratio) hint uses normalized image coordinates.
        Returns:
        - feat: Tensor (1, out_dim)
        - fovea_info: dict containing cx, cy, and crop_ratio
        """

        device = next(self.parameters()).device

        if fovea_hint is None:
            cx, cy, crop_ratio = self.estimate_fovea(img_bgr)
        else:
            cx, cy, crop_ratio = fovea_hint
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < crop_ratio <= 1.0):
                raise ValueError("Expected a normalized fovea center and positive crop ratio")
            crop_ratio = float(np.clip(crop_ratio, self.min_crop_ratio, self.max_crop_ratio))

        foveal_rgb, periph_rgb = self.foveate(img_bgr, cx, cy, crop_ratio)

        foveal_tensor = self.transform(foveal_rgb).unsqueeze(0).to(device)
        periph_tensor = self.transform(periph_rgb).unsqueeze(0).to(device)

        periph_feat = self.periph_encoder(periph_tensor)  # (1,128)
        foveal_feat = self.fovea_encoder(foveal_tensor)

        fused = self.fusion(
            torch.cat([foveal_feat, periph_feat], dim=-1)
        )  # (1, out_dim)
        fovea_info = {"cx": cx, "cy": cy, "crop_ratio": crop_ratio}
        return fused, fovea_info
