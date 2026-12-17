"""
Step 5 (Web Interface): Shirt Wrinkle Grader - Streamlit Web Application
Assignment: BERR4723 Digital Image Processing
Owner: Member 2

Run locally : streamlit run app.py
Deploy free : Push this folder to GitHub -> share.streamlit.io -> pick app.py
"""

from io import BytesIO
from pathlib import Path
import cv2
import matplotlib
import numpy as np
import streamlit as st

# Use headless backend so Matplotlib works cleanly on cloud Linux servers
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from step1_geom import apply_geometric_transform  # noqa: E402
from step2_restore import apply_restoration  # noqa: E402
from step3_enhance import apply_enhancement  # noqa: E402
from step4_score import apply_segmentation_and_scoring  # noqa: E402

TEST_DIR = Path("test_images")
OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)


def run_full_pipeline(image_bgr: np.ndarray) -> dict:
    """Execute Steps 1 to 4 on a single BGR image and return all stages."""
    resized_bgr, roi_bgr = apply_geometric_transform(image_bgr)
    gray, denoised = apply_restoration(roi_bgr)
    enhanced = apply_enhancement(denoised)
    edges, metrics = apply_segmentation_and_scoring(enhanced)

    return {
        "resized_bgr": resized_bgr,
        "roi_bgr": roi_bgr,
        "gray": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "edges": edges,
        "metrics": metrics,
    }


def build_stage_grid_figure(result: dict, title: str) -> plt.Figure:
    """Create the 2 x 3 before-and-after comparison figure for report & UI."""
    m = result["metrics"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), dpi=150)
    (ax_orig, ax_roi, ax_den), (ax_enh, ax_edge, ax_card) = axes
    fig.suptitle(f"Shirt Wrinkle Grader Pipeline: {title}", fontsize=13, fontweight="bold")

    # Panel 1: Original resized photo
    ax_orig.imshow(cv2.cvtColor(result["resized_bgr"], cv2.COLOR_BGR2RGB))
    ax_orig.set_title("1. Original Input (Resized)")
    ax_orig.axis("off")

    # Panel 2: Step 1 Center ROI
    ax_roi.imshow(cv2.cvtColor(result["roi_bgr"], cv2.COLOR_BGR2RGB))
    ax_roi.set_title("2. Step 1: Center ROI (400x400)")
    ax_roi.axis("off")

    # Panel 3: Step 2 Bilateral Denoised
    ax_den.imshow(result["denoised"], cmap="gray")
    ax_den.set_title("3. Step 2: Bilateral Denoised")
    ax_den.axis("off")

    # Panel 4: Step 3 CLAHE Enhanced
    ax_enh.imshow(result["enhanced"], cmap="gray")
    ax_enh.set_title("4. Step 3: CLAHE Enhanced")
    ax_enh.axis("off")

    # Panel 5: Step 4 Auto-Canny Edges
    ax_edge.imshow(result["edges"], cmap="gray")
    ax_edge.set_title(f"5. Step 4: Auto-Canny (Dens={m['edge_density']:.3f})")
    ax_edge.axis("off")

    # Panel 6: Final Score & Verdict Card
    score = float(m["wrinkle_score"])
    verdict = str(m["verdict"])
    badge_color = "#2e7d32" if score <= 30.0 else ("#ef6c00" if score <= 60.0 else "#c62828")

    ax_card.set_facecolor("#f7f7f7")
    ax_card.text(0.5, 0.78, "WRINKLE SCORE", ha="center", va="center", fontsize=11, fontweight="bold")
    ax_card.text(0.5, 0.56, f"{score:.3f} / 100", ha="center", va="center", fontsize=20, fontweight="bold", color=badge_color)
    ax_card.text(0.5, 0.36, verdict, ha="center", va="center", fontsize=11, fontweight="bold", color=badge_color)
    ax_card.text(
        0.5,
        0.14,
        f"Edge: {m['edge_density']:.3f} | Contrast: {m['glcm_contrast']:.3f}\nHomogeneity: {m['glcm_homogeneity']:.3f}",
        ha="center",
        va="center",
        fontsize=9,
        color="#333333",
    )
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    ax_card.set_title("6. Final Result")

    plt.tight_layout()
    return fig


def build_batch_bar_chart(rows: list[dict]) -> plt.Figure:
    """Plot grouped bar chart comparing Ironed vs Worn vs Crumpled per colour."""
    colours = ["light", "med", "dark"]
    states = ["ironed", "worn", "crumpled"]
    lookup = {}
    for row in rows:
        parts = Path(row["Filename"]).stem.lower().split("_")
        if len(parts) >= 2:
            colour_key, state_key, *_ = parts
            lookup[(colour_key, state_key)] = float(row["Score"])

    x = np.arange(len(colours))
    bar_w = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    bar_colors = {"ironed": "#2e7d32", "worn": "#ef6c00", "crumpled": "#c62828"}

    for idx, state in enumerate(states):
        vals = [lookup.get((c, state), 0.0) for c in colours]
        bars = ax.bar(x + (idx - 1) * bar_w, vals, width=bar_w, label=state.capitalize(), color=bar_colors[state])
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(30.0, color="#2e7d32", linestyle="--", linewidth=1.0, alpha=0.7, label="Ironed Cutoff (30.000)")
    ax.axhline(60.0, color="#c62828", linestyle="--", linewidth=1.0, alpha=0.7, label="Must Iron Cutoff (60.000)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Light Shirt", "Medium Shirt", "Dark Shirt"])
    ax.set_ylabel("Wrinkle Score (0.000 - 100.000)")
    ax.set_ylim(0, 105)
    ax.set_title("Wrinkle Score Comparison Across Shirt Colours and States")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Serialize a Matplotlib figure to PNG bytes for download or saving."""
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def main() -> None:
    st.set_page_config(page_title="Shirt Wrinkle Grader - BERR4723", layout="wide")
    st.title("Shirt Wrinkle Grader")
    st.caption("BERR4723 Digital Image Processing | Classical 4-Step Pipeline (No Machine Learning)")

    tab_single, tab_batch = st.tabs(["Single Shirt Grader", "9-Photo Batch Evaluation"])

    # --- TAB 1: SINGLE PHOTO ---
    with tab_single:
        col_left, col_right = st.columns(2)
        with col_left:
            uploaded = st.file_uploader("Upload a flat-lay solid-colour shirt photo", type=["jpg", "jpeg", "png"])
        with col_right:
            sample_files = sorted(
                [p for p in TEST_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            )
            sample_names = ["(None)"] + [p.name for p in sample_files]
            chosen_sample = st.selectbox("Or pick an existing photo from test_images/", sample_names)

        image_bgr = None
        img_label = ""

        if uploaded is not None:
            file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img_label = uploaded.name
        elif chosen_sample != "(None)":
            image_bgr = cv2.imread(str(TEST_DIR / chosen_sample))
            img_label = chosen_sample

        if image_bgr is not None:
            result = run_full_pipeline(image_bgr)
            m = result["metrics"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Wrinkle Score", f"{m['wrinkle_score']:.3f} / 100")
            c2.metric("Edge Density", f"{m['edge_density']:.3f}")
            c3.metric("GLCM Contrast", f"{m['glcm_contrast']:.3f}")
            c4.metric("GLCM Homogeneity", f"{m['glcm_homogeneity']:.3f}")

            score = float(m["wrinkle_score"])
            if score <= 30.0:
                st.success(f"Verdict: {m['verdict']}")
            elif score <= 60.0:
                st.warning(f"Verdict: {m['verdict']}")
            else:
                st.error(f"Verdict: {m['verdict']}")

            fig = build_stage_grid_figure(result, img_label)
            st.pyplot(fig)

            png_bytes = figure_to_png_bytes(fig)
            plt.close(fig)

            st.download_button(
                label="Download 2x3 Comparison Grid (PNG)",
                data=png_bytes,
                file_name=f"{Path(img_label).stem}_grid.png",
                mime="image/png",
            )
        else:
            st.info("Upload a shirt photo or select one from test_images/ to run the 4-step pipeline.")

    # --- TAB 2: BATCH EVALUATION ---
    with tab_batch:
        st.write("Runs all photos inside `test_images/`, prints the summary table, plots the grouped bar chart, and exports PNGs to `output/`.")
        if st.button("Run Batch Evaluation on test_images/", type="primary"):
            image_files = sorted(
                [p for p in TEST_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
            )
            if not image_files:
                st.warning("No images found in test_images/.")
            else:
                rows = []
                for img_path in image_files:
                    raw_img = cv2.imread(str(img_path))
                    res = run_full_pipeline(raw_img)
                    m = res["metrics"]

                    # Save all 4 stage PNGs + 2x3 grid into output/ for the report
                    stem = img_path.stem
                    cv2.imwrite(str(OUT_DIR / f"{stem}_01_roi.png"), res["roi_bgr"])
                    cv2.imwrite(str(OUT_DIR / f"{stem}_02_denoised.png"), res["denoised"])
                    cv2.imwrite(str(OUT_DIR / f"{stem}_03_enhanced.png"), res["enhanced"])
                    cv2.imwrite(str(OUT_DIR / f"{stem}_04_edges.png"), res["edges"])

                    grid_fig = build_stage_grid_figure(res, img_path.name)
                    grid_fig.savefig(OUT_DIR / f"{stem}_grid.png", bbox_inches="tight")
                    plt.close(grid_fig)

                    rows.append(
                        {
                            "Filename": img_path.name,
                            "Edge Density": round(float(m["edge_density"]), 3),
                            "GLCM Contrast": round(float(m["glcm_contrast"]), 3),
                            "GLCM Homogeneity": round(float(m["glcm_homogeneity"]), 3),
                            "Score": round(float(m["wrinkle_score"]), 3),
                            "Verdict": m["verdict"],
                        }
                    )

                st.subheader("Batch Evaluation Table")
                st.dataframe(rows, use_container_width=True)

                st.subheader("Grouped Score Comparison Chart")
                chart_fig = build_batch_bar_chart(rows)
                st.pyplot(chart_fig)
                chart_fig.savefig(OUT_DIR / "batch_comparison_chart.png", bbox_inches="tight")
                chart_bytes = figure_to_png_bytes(chart_fig)
                plt.close(chart_fig)

                st.download_button(
                    label="Download Comparison Bar Chart (PNG)",
                    data=chart_bytes,
                    file_name="batch_comparison_chart.png",
                    mime="image/png",
                )
                st.success(f"Exported all stage images, 2x3 grids, and bar chart to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
