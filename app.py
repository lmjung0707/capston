from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def load_model(model_path: str = "yolov8n.pt") -> YOLO:
    """Load and cache YOLO model to avoid reloading on each run."""
    return YOLO(model_path)


def preprocess_image(image: Image.Image, max_size: int = 960) -> Tuple[np.ndarray, Image.Image]:
    """
    Convert image to RGB PIL + numpy array, and resize for performance.
    Returns:
        - image_np: RGB numpy image used for model inference
        - image_pil: resized RGB PIL image for display/reference
    """
    image_rgb = image.convert("RGB")
    width, height = image_rgb.size
    scale = min(max_size / max(width, height), 1.0)

    if scale < 1.0:
        new_w, new_h = int(width * scale), int(height * scale)
        image_rgb = image_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    image_np = np.array(image_rgb)
    return image_np, image_rgb


def run_detection(model: YOLO, image_np: np.ndarray):
    """Run YOLOv8 inference on CPU."""
    return model.predict(source=image_np, device="cpu", verbose=False)


def draw_boxes(image_np: np.ndarray, results) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Draw bounding boxes on image and return object details.
    Returns:
        - annotated_bgr: image in BGR format for Streamlit display
        - detections: list of dicts with label and confidence
    """
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    detections: List[Dict[str, float]] = []

    result = results[0]
    boxes = result.boxes
    names = result.names

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        label = names.get(cls_id, str(cls_id))

        detections.append({"label": label, "confidence": conf})

        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 200, 0), 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(
            image_bgr,
            text,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 0),
            2,
            cv2.LINE_AA,
        )

    return image_bgr, detections


def display_results(image_bgr: np.ndarray, detections: List[Dict[str, float]]) -> None:
    """Render output image, detection table, and object counts."""
    st.subheader("Detection Results")
    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Detected objects", use_container_width=True)

    if not detections:
        st.warning("No objects detected in the image.")
        return

    st.markdown("### Objects (Label + Confidence)")
    for idx, item in enumerate(detections, start=1):
        st.write(f"{idx}. **{item['label']}** - {item['confidence']:.2%}")

    counts = Counter(item["label"] for item in detections)
    st.markdown("### Object Count Statistics")
    for label, count in sorted(counts.items()):
        st.write(f"- {label}: {count}")


def main() -> None:
    st.set_page_config(page_title="Mobile Object Detection App", layout="wide")
    st.title("Mobile Object Detection App (YOLOv8)")
    st.write(
        "Capture an image with your smartphone camera or upload one from your device. "
        "Then run YOLOv8 object detection and view labels, confidence, and counts."
    )

    model = load_model("yolov8n.pt")

    st.markdown("## 1) Input Section")
    camera_image = st.camera_input("Take a photo")
    uploaded_file = st.file_uploader("Or upload an image", type=["jpg", "jpeg", "png", "webp"])

    selected_image = None
    if camera_image is not None:
        selected_image = Image.open(camera_image)
    elif uploaded_file is not None:
        selected_image = Image.open(uploaded_file)

    run_btn = st.button("Run Detection", type="primary")

    if run_btn:
        if selected_image is None:
            st.error("Please capture or upload an image first.")
            return

        with st.spinner("Running YOLOv8 inference on CPU..."):
            image_np, _ = preprocess_image(selected_image)
            results = run_detection(model, image_np)
            annotated_bgr, detections = draw_boxes(image_np, results)

        display_results(annotated_bgr, detections)

        st.markdown("### Optional AI Explanation (Extension)")
        if detections:
            top_labels = Counter(item["label"] for item in detections)
            st.info(
                "Detected scene summary: "
                + ", ".join([f"{label} x{count}" for label, count in top_labels.items()])
            )


if __name__ == "__main__":
    main()
