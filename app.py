"""Indian Vehicle Detection - Streamlit application.
Uses the trained best.pt checkpoint. OpenCV is intentionally avoided to prevent
Linux libGL.so.1 dependency errors on Streamlit Cloud.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False

try:
    import pillow_avif  # noqa: F401
    AVIF_AVAILABLE = True
except ImportError:
    AVIF_AVAILABLE = False

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best.pt"
SUPPORTED_TYPES = [
    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff",
    "heic", "heif", "avif", "gif",
]
MAX_IMAGE_SIDE = 4000
JPEG_QUALITY = 95
CLASS_COLUMNS = ["Class", "Confidence", "X1", "Y1", "X2", "Y2"]

st.set_page_config(page_title="Indian Vehicle Detection", page_icon="🚗", layout="wide")


@st.cache_resource(show_spinner="Loading your trained YOLO model...")
def load_model(model_path: str) -> YOLO:
    """Load the trained checkpoint once and reuse it across reruns."""
    return YOLO(model_path)


def get_class_names(model: YOLO) -> dict[int, str]:
    return {int(class_id): str(name) for class_id, name in model.names.items()}


def read_image(uploaded_file: Any) -> tuple[Image.Image, tuple[int, int]]:
    """Read an upload, correct EXIF orientation, and resize very large images."""
    try:
        image = Image.open(io.BytesIO(uploaded_file.getvalue()))
        image.seek(0)  # First frame for animated GIFs.
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(
            "The uploaded file could not be read. It may be corrupted or unsupported."
        ) from exc

    original_size = image.size
    longest_side = max(original_size)
    if longest_side > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / longest_side
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image, original_size


def make_jpeg_bytes(rgb_array: np.ndarray) -> bytes:
    """Encode an RGB image as JPEG without requiring OpenCV."""
    output = io.BytesIO()
    Image.fromarray(rgb_array.astype(np.uint8), mode="RGB").save(
        output, format="JPEG", quality=JPEG_QUALITY, optimize=True
    )
    return output.getvalue()


def run_detection(
    model: YOLO,
    image: Image.Image,
    conf: float,
    imgsz: int,
    iou: float,
    max_det: int,
) -> dict[str, Any]:
    """Run inference and return the annotated image and detection table."""
    result = model.predict(
        source=image,
        conf=conf,
        imgsz=imgsz,
        iou=iou,
        max_det=max_det,
        verbose=False,
    )[0]

    # Ultralytics plot() returns BGR; reverse channels to get RGB.
    annotated_rgb = np.ascontiguousarray(result.plot()[:, :, ::-1])
    names = get_class_names(model)
    rows = []
    boxes = result.boxes

    if boxes is not None and len(boxes) > 0:
        class_ids = boxes.cls.cpu().numpy().astype(int)
        scores = boxes.conf.cpu().numpy()
        coordinates = boxes.xyxy.cpu().numpy()
        for class_id, score, (x1, y1, x2, y2) in zip(class_ids, scores, coordinates):
            rows.append({
                "Class": names.get(int(class_id), str(class_id)),
                "Confidence": round(float(score), 4),
                "X1": round(float(x1), 1),
                "Y1": round(float(y1), 1),
                "X2": round(float(x2), 1),
                "Y2": round(float(y2), 1),
            })

    detections = pd.DataFrame(rows, columns=CLASS_COLUMNS)
    return {
        "annotated_rgb": annotated_rgb,
        "jpeg_bytes": make_jpeg_bytes(annotated_rgb),
        "detections": detections,
    }


def build_class_summary(
    detections: pd.DataFrame, names: dict[int, str]
) -> pd.DataFrame:
    counts = detections["Class"].value_counts().to_dict() if not detections.empty else {}
    summary = pd.DataFrame({
        "Class": [names[class_id] for class_id in sorted(names)],
        "Count": [
            int(counts.get(names[class_id], 0)) for class_id in sorted(names)
        ],
    })
    return summary.sort_values("Count", ascending=False, kind="stable").reset_index(drop=True)


def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.header("⚙️ Detection Settings")
        confidence = st.slider(
            "Confidence threshold", 0.05, 0.95, 0.25, 0.05,
            help="Higher values are stricter and may reduce false positives.",
        )
        image_size = st.selectbox(
            "Inference image size", [640, 960, 1280], index=2,
            help="Larger sizes may help with distant vehicles but use more memory.",
        )
        iou = st.slider(
            "NMS IoU threshold", 0.10, 0.90, 0.40, 0.05,
            help="Controls how overlapping predicted boxes are filtered.",
        )
        max_det = st.number_input(
            "Maximum detections", min_value=1, max_value=3000, value=300, step=50
        )
        st.divider()
        st.caption("Model: trained YOLO checkpoint (best.pt)")
        st.caption("Inference only — this app does not train the model.")

    return {
        "conf": float(confidence),
        "imgsz": int(image_size),
        "iou": float(iou),
        "max_det": int(max_det),
    }


def render_results(state: dict[str, Any], names: dict[int, str]) -> None:
    detections = state["detections"]
    summary = build_class_summary(detections, names)
    total = len(detections)
    distinct = int((summary["Count"] > 0).sum())
    width, height = state["original_size"]

    st.divider()
    st.subheader("📊 Results Dashboard")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total detections", total)
    metric2.metric("Vehicle classes detected", f"{distinct} / {len(names)}")
    metric3.metric("Original image size", f"{width} × {height} px")

    if total == 0:
        st.info(
            "No vehicles were detected. Try lowering the confidence threshold "
            "or increasing the inference image size."
        )

    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Class-wise vehicle counts**")
        st.dataframe(summary, hide_index=True, use_container_width=True)
    with right:
        st.markdown("**Individual detections**")
        if total:
            st.dataframe(detections, hide_index=True, use_container_width=True)
        else:
            st.caption("No individual detections to display.")

    download1, download2 = st.columns(2)
    with download1:
        st.download_button(
            "⬇️ Download annotated image",
            data=state["jpeg_bytes"],
            file_name="vehicle_detection_result.jpg",
            mime="image/jpeg",
            use_container_width=True,
        )
    with download2:
        st.download_button(
            "⬇️ Download detection data (CSV)",
            data=detections.to_csv(index=False).encode("utf-8"),
            file_name="vehicle_detections.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if state["resized"]:
        processed_width, processed_height = state["processed_size"]
        st.caption(
            "The image was proportionally resized for processing. "
            f"Processed dimensions: {processed_width} × {processed_height} px. "
            "Coordinates refer to the processed image."
        )


def main() -> None:
    st.title("🚗 Indian Vehicle Detection")
    st.write(
        "Upload a traffic image to detect and count vehicles using your custom-trained "
        "YOLO model. The project recognises buses, motorcycles, cars, trucks, autos, "
        "bicycles and vans."
    )

    settings = render_sidebar()

    if not MODEL_PATH.is_file():
        st.error("Trained model file not found. Place **best.pt** beside **app.py**.")
        st.code(
            "vehicle-detection-yolo/\n"
            "├── app.py\n"
            "├── best.pt\n"
            "├── requirements.txt\n"
            "└── packages.txt"
        )
        st.stop()

    try:
        model = load_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.stop()

    names = get_class_names(model)
    if not HEIF_AVAILABLE:
        st.warning("HEIC/HEIF support is unavailable because pillow-heif is not installed.")
    if not AVIF_AVAILABLE:
        st.caption("AVIF support is unavailable; other supported formats remain enabled.")

    uploaded = st.file_uploader(
        "📤 Upload a traffic image",
        type=SUPPORTED_TYPES,
        accept_multiple_files=False,
    )
    if uploaded is None:
        st.info("Upload an image to get started.")
        return

    try:
        image, original_size = read_image(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return

    processed_size = image.size
    resized = processed_size != original_size
    file_key = f"{uploaded.name}-{uploaded.size}"

    original_col, result_col = st.columns(2)
    with original_col:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
        st.caption(f"Image dimensions: {original_size[0]} × {original_size[1]} px")

    detect_clicked = st.button(
        "🔍 Detect Vehicles", type="primary", use_container_width=True
    )
    if detect_clicked:
        try:
            with st.spinner("Running vehicle detection..."):
                output = run_detection(model, image, **settings)
            output.update({
                "file_key": file_key,
                "original_size": original_size,
                "processed_size": processed_size,
                "resized": resized,
            })
            st.session_state["vehicle_detection_result"] = output
        except Exception as exc:
            st.session_state.pop("vehicle_detection_result", None)
            st.error(f"Vehicle detection failed: {exc}")

    state = st.session_state.get("vehicle_detection_result")
    has_result = state is not None and state.get("file_key") == file_key

    with result_col:
        st.subheader("Detection Result")
        if has_result:
            st.image(state["annotated_rgb"], use_container_width=True)
        else:
            st.caption("Click **Detect Vehicles** to display the annotated result.")

    if has_result:
        render_results(state, names)


if __name__ == "__main__":
    main()
