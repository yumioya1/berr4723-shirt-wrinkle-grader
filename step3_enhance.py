"""
Step 3: Image Enhancement (Local Contrast Boost via CLAHE)
Assignment: BERR4723 Digital Image Processing - Shirt Wrinkle Grader
Owner: Member 2

Rationale:
1. Side-lit shirts naturally have gradual illumination gradients across the
   fabric, and dark shirts have low overall brightness (mean around 60 to 80).
2. Global histogram equalization (cv2.equalizeHist) stretches the whole image
   at once, which amplifies background lighting gradients and noise.
3. Contrast Limited Adaptive Histogram Equalization (CLAHE) equalizes contrast
   locally inside 8 x 8 pixel tiles while clipping histogram peaks at clipLimit
   (2.000). This makes shallow wrinkle shadows pop clearly without over-amplifying
   flat fabric noise.
"""

from pathlib import Path
import cv2
import numpy as np


def apply_enhancement(
    denoised_gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE to enhance local crease shadow contrast on a grayscale ROI.

    Args:
        denoised_gray: 2D uint8 grayscale image from Step 2.
        clip_limit: Contrast limiting threshold to prevent noise amplification.
        tile_grid_size: Number of local grid tiles (rows, cols) for histogram
            equalization.

    Returns:
        Contrast-enhanced 2D uint8 grayscale image.
    """
    if denoised_gray is None or denoised_gray.size == 0:
        raise ValueError("Input denoised image is empty.")

    if denoised_gray.ndim != 2:
        raise ValueError("Step 3 expects a single-channel 2D grayscale image.")

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )
    enhanced_gray = clahe.apply(denoised_gray)

    return enhanced_gray


if __name__ == "__main__":
    # Standalone smoke test: chains Step 1 -> Step 2 -> Step 3.
    from step1_geom import apply_geometric_transform
    from step2_restore import apply_restoration

    test_dir = Path("test_images")
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    sample_files = sorted(
        [p for p in test_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if not sample_files:
        print("No images found in test_images/.")
    else:
        sample_path = sample_files[0]
        raw_img = cv2.imread(str(sample_path))
        _, roi = apply_geometric_transform(raw_img)
        _, denoised_img = apply_restoration(roi)
        enhanced_img = apply_enhancement(denoised_img)

        out_path = out_dir / f"{sample_path.stem}_03_enhanced.png"
        cv2.imwrite(str(out_path), enhanced_img)

        h, w = enhanced_img.shape
        print(f"Tested file   : {sample_path.name}")
        print(f"Before CLAHE  : mean = {denoised_img.mean():.3f}, std = {denoised_img.std():.3f}")
        print(f"After CLAHE   : mean = {enhanced_img.mean():.3f}, std = {enhanced_img.std():.3f}")
        print(f"Saved output  : {out_path} ({w} x {h} px)")
