"""
Step 2: Image Restoration (Grayscale Conversion & Bilateral Denoising)
Assignment: BERR4723 Digital Image Processing - Shirt Wrinkle Grader
Owner: Member 1

Rationale:
1. Wrinkles are defined by luminance shadows rather than fabric hue, so
   converting the ROI to 8-bit grayscale removes irrelevant colour variation.
2. A Bilateral Filter is chosen over a standard Gaussian blur because it
   weights pixels by both spatial distance (sigmaSpace) and intensity
   similarity (sigmaColor). This smooths low-contrast sensor grain and fine
   cotton weave while preserving stronger intensity edges caused by real
   wrinkle creases.
"""

from pathlib import Path
import cv2
import numpy as np


def apply_restoration(
    roi_bgr: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert the cropped shirt ROI to grayscale and apply Bilateral denoising.

    Args:
        roi_bgr: Cropped shirt ROI in OpenCV BGR format.
        diameter: Pixel neighborhood diameter for the Bilateral Filter.
        sigma_color: Filter sigma in intensity space (larger merges wider tones).
        sigma_space: Filter sigma in coordinate space (larger averages wider area).

    Returns:
        A tuple of (gray, denoised_gray), both 2D uint8 arrays.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        raise ValueError("Input ROI is empty.")

    # 1. Convert BGR image to single-channel grayscale.
    if roi_bgr.ndim == 3:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi_bgr.copy()

    # 2. Edge-preserving denoising via Bilateral Filter.
    denoised_gray = cv2.bilateralFilter(
        gray,
        d=diameter,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
    )

    return gray, denoised_gray


if __name__ == "__main__":
    # Standalone smoke test: chains Step 1 -> Step 2 on the first test image.
    from step1_geom import apply_geometric_transform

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
        gray_img, denoised_img = apply_restoration(roi)

        out_path = out_dir / f"{sample_path.stem}_02_denoised.png"
        cv2.imwrite(str(out_path), denoised_img)

        h, w = denoised_img.shape
        print(f"Tested file   : {sample_path.name}")
        print(f"Gray mean     : {gray_img.mean():.3f}")
        print(f"Denoised mean : {denoised_img.mean():.3f}")
        print(f"Saved output  : {out_path} ({w} x {h} px)")
