"""
Step 1: Geometric Transformation (Standardize Scale & Center Chest ROI Crop)
Assignment: BERR4723 Digital Image Processing - Shirt Wrinkle Grader
Owner: Member 1

Rationale:
1. Resizing every input image to a fixed width (800 px) keeps pixel scale
   constant across different phone cameras and shooting distances.
2. Cropping a fixed 400 x 400 px center chest Region of Interest (ROI) removes
   floor tiles, grout lines, collars, and buttons that would otherwise cause
   false wrinkle detections in later edge and texture stages.
"""

from pathlib import Path
import cv2
import numpy as np


def apply_geometric_transform(
    image_bgr: np.ndarray,
    target_width: int = 800,
    roi_size: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize a BGR shirt image to a fixed width and crop the center square ROI.

    Args:
        image_bgr: Input image in OpenCV BGR format.
        target_width: Standardized output width in pixels before cropping.
        roi_size: Width and height (in pixels) of the center chest square crop.

    Returns:
        A tuple of (resized_bgr, roi_bgr).
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or could not be decoded.")

    orig_h, orig_w = image_bgr.shape[:2]

    # 1. Aspect-ratio-preserving scaling to standardize pixel density.
    # Use INTER_AREA when shrinking (prevents aliasing) and INTER_CUBIC when enlarging.
    scale = target_width / float(orig_w)
    target_height = int(round(orig_h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized_bgr = cv2.resize(
        image_bgr, (target_width, target_height), interpolation=interp
    )

    # 2. Safe center ROI crop (clamped so unusual aspect ratios never crash).
    crop_w = min(roi_size, target_width)
    crop_h = min(roi_size, target_height)

    start_x = (target_width - crop_w) // 2
    start_y = (target_height - crop_h) // 2

    roi_bgr = resized_bgr[
        start_y : start_y + crop_h,
        start_x : start_x + crop_w,
    ].copy()

    return resized_bgr, roi_bgr


if __name__ == "__main__":
    # Quick standalone test on the first image found in test_images/
    test_dir = Path("test_images")
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    sample_files = sorted(
        [p for p in test_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if not sample_files:
        print("No images found in test_images/. Drop your 9 shirt photos there first.")
    else:
        sample_path = sample_files[0]
        raw_img = cv2.imread(str(sample_path))
        resized, roi = apply_geometric_transform(raw_img)

        out_path = out_dir / f"{sample_path.stem}_01_roi.png"
        cv2.imwrite(str(out_path), roi)

        print(f"Tested file : {sample_path.name}")
        print(f"Original    : {raw_img.shape} x {raw_img.shape[0]} px")
        print(f"Resized     : {resized.shape} x {resized.shape[0]} px")
        print(f"ROI saved   : {out_path} ({roi.shape} x {roi.shape[0]} px)")
