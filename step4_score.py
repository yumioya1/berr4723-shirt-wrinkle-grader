"""
Step 4: Image Segmentation & Feature Extraction (Auto-Canny + GLCM + Grading)
Assignment: BERR4723 Digital Image Processing - Shirt Wrinkle Grader
Owner: Member 3

Rationale:
1. Auto-Canny computes lower (0.660 * median) and upper (1.330 * median)
   hysteresis thresholds dynamically per image, preventing dark or light shirts
   from breaking fixed edge thresholds.
2. Gray-Level Co-occurrence Matrix (GLCM) extracts second-order texture
   features across 4 orientations (0, 45, 90, 135 deg) so wrinkles at any angle
   are captured equally:
   - Contrast: increases strongly when deep crease shadows create sharp local
     intensity jumps.
   - Homogeneity: approaches 1.000 on smooth ironed fabric and drops on rough
     crumpled cloth.
3. All three metrics are normalized to [0.000, 1.000] and combined into a
   transparent 0.000 to 100.000 Wrinkle Score.
"""

from pathlib import Path
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


# Starter calibration bounds (update these after running on your 9 real photos)
EDGE_MIN = 0.000
EDGE_MAX = 0.060
CONTRAST_MIN = 10.000
CONTRAST_MAX = 300.000

# Verdict thresholds on the 0.000 to 100.000 Wrinkle Score scale
IRONED_MAX = 25.000
JACKET_MAX = 65.000


def _normalize(value: float, low: float, high: float) -> float:
    """Linearly map a raw metric into [0.000, 1.000] with safe clipping."""
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def classify_verdict(score: float) -> str:
    """Convert a 0.000 to 100.000 Wrinkle Score into a 3-tier verdict."""
    if score <= IRONED_MAX:
        return "Ironed (Good to go)"
    if score <= JACKET_MAX:
        return "Wear a Jacket (Borderline)"
    return "Must Iron (Unacceptable)"


def apply_segmentation_and_scoring(
    enhanced_gray: np.ndarray,
    sigma: float = 0.33,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Run Auto-Canny segmentation, GLCM feature extraction, and Wrinkle Scoring.

    Args:
        enhanced_gray: 2D uint8 contrast-enhanced grayscale ROI from Step 3.
        sigma: Spread factor for Auto-Canny thresholds (0.33 -> 0.67x and 1.33x).

    Returns:
        A tuple of (edges_binary, metrics_dict).
    """
    if enhanced_gray is None or enhanced_gray.size == 0:
        raise ValueError("Input enhanced image is empty.")

    # 1. Segmentation: Auto-Canny edge detection
    median_val = float(np.median(enhanced_gray))
    lower_thresh = int(max(0, round((1.0 - sigma) * median_val)))
    upper_thresh = int(min(255, round((1.0 + sigma) * median_val)))
    edges = cv2.Canny(enhanced_gray, lower_thresh, upper_thresh)

    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    # 2. Feature Extraction: Multi-angle GLCM texture descriptors
    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]
    glcm = graycomatrix(
        enhanced_gray,
        distances=(1, 3),
        angles=angles,
        levels=256,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(graycoprops(glcm, "contrast").mean())
    glcm_homogeneity = float(graycoprops(glcm, "homogeneity").mean())

    # 3. Transparent Weighted Wrinkle Score (0.000 to 100.000)
    norm_edge = _normalize(edge_density, EDGE_MIN, EDGE_MAX)
    norm_contrast = _normalize(glcm_contrast, CONTRAST_MIN, CONTRAST_MAX)
    roughness = float(np.clip(1.0 - glcm_homogeneity, 0.0, 1.0))

    wrinkle_score = 100.0 * (
        0.400 * norm_edge + 0.350 * norm_contrast + 0.250 * roughness
    )
    verdict = classify_verdict(wrinkle_score)

    metrics: dict[str, float | str] = {
        "canny_lower": float(lower_thresh),
        "canny_upper": float(upper_thresh),
        "edge_density": edge_density,
        "glcm_contrast": glcm_contrast,
        "glcm_homogeneity": glcm_homogeneity,
        "wrinkle_score": wrinkle_score,
        "verdict": verdict,
    }

    return edges, metrics


if __name__ == "__main__":
    # Batch calibration test across all images in test_images/
    from step1_geom import apply_geometric_transform
    from step2_restore import apply_restoration
    from step3_enhance import apply_enhancement

    test_dir = Path("test_images")
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    image_files = sorted(
        [p for p in test_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if not image_files:
        print("No images found in test_images/.")
    else:
        edge_vals = []
        contrast_vals = []

        print(f"{'Filename':<22} {'EdgeDens':>9} {'Contrast':>10} {'Homog':>8} {'Score':>8}  Verdict")
        print("-" * 82)

        for img_path in image_files:
            raw_img = cv2.imread(str(img_path))
            _, roi = apply_geometric_transform(raw_img)
            _, denoised = apply_restoration(roi)
            enhanced = apply_enhancement(denoised)
            edges, m = apply_segmentation_and_scoring(enhanced)

            cv2.imwrite(str(out_dir / f"{img_path.stem}_04_edges.png"), edges)

            edge_vals.append(float(m["edge_density"]))
            contrast_vals.append(float(m["glcm_contrast"]))

            print(
                f"{img_path.name:<22} "
                f"{m['edge_density']:>9.3f} "
                f"{m['glcm_contrast']:>10.3f} "
                f"{m['glcm_homogeneity']:>8.3f} "
                f"{m['wrinkle_score']:>8.3f}  "
                f"{m['verdict']}"
            )

        print("-" * 82)
        print(f"Observed Edge Density  : min = {min(edge_vals):.3f}, max = {max(edge_vals):.3f}")
        print(f"Observed GLCM Contrast : min = {min(contrast_vals):.3f}, max = {max(contrast_vals):.3f}")
