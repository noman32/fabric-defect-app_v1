import time
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Optional webcam tab deps
try:
    from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode, RTCConfiguration
    _HAS_WEBRTC = True
except Exception:
    _HAS_WEBRTC = False

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(page_title="Fabric Defect Detector (YOLOv8n)", layout="wide")
st.title("🧵 Fabric Defect Detection — YOLOv8n")

st.caption(
    "Upload an image to detect defects (Oil, Hole, Cutting, Crack). "
    "Model loads once and runs inference on CPU for a quick demo."
)

# ----------------------------
# Constants / Defaults
# ----------------------------
CLASS_NAMES: List[str] = ["Oil", "Hole", "Cutting", "Crack"]
OUTPUT_DIR = Path("outputs/annotated")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Sidebar: settings
# ----------------------------
st.sidebar.header("⚙️ Settings")

default_weights_windows = r"D:\OneDrive\Gatech_Practicum\Ourwork_GAPracticum\Code_Yolo\outputs\yolov8n_fd_cpu2_cont2\weights\best.pt"
weights_path = st.sidebar.text_input(
    "YOLOv8n weights (.pt)",
    value=default_weights_windows,
    help="Path to the trained weights file. Place ./models/best.pt for easy deploy."
)

conf_thresh = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.01)
iou_thresh = st.sidebar.slider("NMS IoU threshold", 0.1, 0.95, 0.45, 0.01)
imgsz = st.sidebar.selectbox("Inference size (imgsz)", [320, 416, 512, 640], index=3)
save_annotated = st.sidebar.checkbox("Save annotated image to disk", value=True)
show_table = st.sidebar.checkbox("Show detections table", value=True)

# ----------------------------
# Cache model load
# ----------------------------
@st.cache_resource(show_spinner=True)
def load_model(weights: str) -> Optional[YOLO]:
    try:
        model = YOLO(weights)
        return model
    except Exception as e:
        st.error(f"Failed to load model from: {weights}\n{e}")
        return None

model = load_model(weights_path)
if model is None:
    st.stop()

# Override class names to ensure ordering matches our dataset
try:
    model.names = {i: name for i, name in enumerate(CLASS_NAMES)}
except Exception:
    pass

# --- Robust helper to map class IDs to human-readable names ---
def _id_to_name(k: int) -> str:
    try:
        # model.names can be dict or list depending on Ultralytics version
        names = getattr(model, "names", None)
        if isinstance(names, dict) and k in names:
            return str(names[k])
        if isinstance(names, (list, tuple)) and 0 <= k < len(names):
            return str(names[k])
    except Exception:
        pass
    # Fallback to our hardcoded CLASS_NAMES, else show Unknown(<id>)
    return CLASS_NAMES[k] if 0 <= k < len(CLASS_NAMES) else f"Unknown({k})"

# ----------------------------
# NEW: Tiny "Classes" badge row at the top
# ----------------------------
with st.container():
    st.markdown("**Classes predicted:** ")
    cols = st.columns(len(CLASS_NAMES))
    for i, cname in enumerate(CLASS_NAMES):
        with cols[i]:
            st.markdown(
                f"<div style='display:inline-block;padding:.35rem .6rem;border-radius:999px;border:1px solid rgba(0,0,0,.1);font-size:.85rem;'>" \
                f"{cname}</div>",
                unsafe_allow_html=True,
            )

# ----------------------------
# NEW: Config expander showing run settings
# ----------------------------
with st.expander("🔧 Run configuration (for reproducibility)"):
    run_cfg: Dict[str, Any] = {
        "weights_path": weights_path,
        "confidence_threshold": conf_thresh,
        "iou_threshold": iou_thresh,
        "imgsz": imgsz,
        "save_annotated": save_annotated,
        "show_table": show_table,
        "device": "cpu",
        "classes": CLASS_NAMES,
    }
    st.json(run_cfg)

# ----------------------------
# Tabs: Upload Image | Live Camera (beta)
# ----------------------------
TAB_LABELS = ["📷 Upload Image", "🎥 Live Camera (beta)"]
if not _HAS_WEBRTC:
    # If streamlit-webrtc isn't available, hide the camera tab label for clarity
    TAB_LABELS = [TAB_LABELS[0], "🎥 Live Camera (beta) — (install streamlit-webrtc)"]

upload_tab, camera_tab = st.tabs(TAB_LABELS)

# ----------------------------
# Upload Image tab
# ----------------------------
with upload_tab:
    uploaded = st.file_uploader("Upload a fabric image (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")

        st.subheader("Input")
        st.image(image, use_column_width=True)

        with st.spinner("Running inference on CPU..."):
            t0 = time.perf_counter()
            results = model.predict(
                source=np.array(image),
                imgsz=imgsz,
                conf=conf_thresh,
                iou=iou_thresh,
                device="cpu",
                verbose=False,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0

        result = results[0]
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]
        annotated_pil = Image.fromarray(annotated_rgb)

        st.subheader("Detections")
        cols = st.columns([2, 1])
        with cols[0]:
            st.image(annotated_pil, caption=f"Inference time: {latency_ms:.1f} ms", use_column_width=True)
            # --- Name + confidence badges just under the annotated image ---
            if result.boxes is not None and len(result.boxes) > 0:
                conf_arr = result.boxes.conf.cpu().numpy()
                cls_arr = result.boxes.cls.cpu().numpy().astype(int)
                # For each class, keep the highest confidence seen
                best_conf_per_name = {}
                for i in range(len(cls_arr)):
                    cname = _id_to_name(int(cls_arr[i]))
                    cval = float(conf_arr[i])
                    best_conf_per_name[cname] = max(best_conf_per_name.get(cname, 0.0), cval)
                if best_conf_per_name:
                    st.markdown("**Detected classes:**", help="Highest confidence per detected class")
                    chips = " ".join([
                        f"<span style='display:inline-block;margin:.15rem .25rem;padding:.25rem .6rem;border-radius:999px;border:1px solid rgba(0,0,0,.12);font-size:.85rem;'>"
                        f"{name} {CLASS_NAMES[int(name)]}({conf:.2f})</span>" for name, conf in sorted(best_conf_per_name.items())
                    ])
                    st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No defects detected at current thresholds.")
        with cols[1]:
            st.metric("Latency (ms)", f"{latency_ms:.1f}")
            fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
            st.metric("Approx. FPS", f"{fps:.2f}")

        if save_annotated:
            out_path = OUTPUT_DIR / f"annotated_{Path(uploaded.name).stem}.png"
            annotated_pil.save(out_path)
            st.success(f"Annotated image saved: {out_path.as_posix()}")
            with open(out_path, "rb") as f:
                st.download_button(
                    "⬇️ Download annotated image",
                    data=f,
                    file_name=out_path.name,
                    mime="image/png",
                )

        if show_table:
            st.write("### Detections (per box)")
            if result.boxes is not None and len(result.boxes) > 0:
                xyxy = result.boxes.xyxy.cpu().numpy()
                conf = result.boxes.conf.cpu().numpy()
                cls = result.boxes.cls.cpu().numpy().astype(int)

                # Build rows using human-readable defect names (no numeric IDs)
                rows = []
                detected_names = []
                for i in range(len(cls)):
                    x1, y1, x2, y2 = xyxy[i]
                    cname = _id_to_name(int(cls[i]))
                    detected_names.append(cname)
                    rows.append({
                        "defect": cname,
                        "confidence": round(float(conf[i]), 4),
                        "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)
                    })

                # Summary: unique defect names and counts
                from collections import Counter
                counts = Counter(detected_names)
                st.markdown("**Detected defects:** " + (", ".join(sorted(counts.keys())) if counts else "—"))
                st.markdown("**Per-class counts:** " + ", ".join([f"{k}: {v}" for k, v in sorted(counts.items())]))

                st.dataframe(rows, use_container_width=True)

                # Optional CSV download with human-readable names
                import io, csv
                csv_buf = io.StringIO()
                writer = csv.DictWriter(csv_buf, fieldnames=["defect", "confidence", "x1", "y1", "x2", "y2"])
                writer.writeheader()
                writer.writerows(rows)
                st.download_button(
                    label="⬇️ Download detections as CSV",
                    data=csv_buf.getvalue(),
                    file_name="detections.csv",
                    mime="text/csv"
                )
            else:
                st.info("No defects detected at current thresholds.")

# ----------------------------
# Live Camera (beta) tab
# ----------------------------
with camera_tab:
    st.subheader("Live Camera (beta)")
    if not _HAS_WEBRTC:
        st.warning(
            "To enable the live camera demo, install dependencies: "
            "`pip install streamlit-webrtc av aiortc` and rerun the app."
        )
    else:
        st.caption("Grant camera permission when prompted. Inference runs on CPU; performance varies by device.")

        # WebRTC config (use Google's public STUN servers)
        rtc_configuration = RTCConfiguration({
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
        })

        class YOLOTransformer(VideoTransformerBase):
            def __init__(self) -> None:
                self.model = model
                self.conf = conf_thresh
                self.iou = iou_thresh
                self.imgsz = imgsz

            def transform(self, frame):
                img_bgr = frame.to_ndarray(format="bgr24")
                results = self.model.predict(
                    source=img_bgr,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    iou=self.iou,
                    device="cpu",
                    verbose=False,
                )
                annotated = results[0].plot()  # returns BGR
                return annotated

        webrtc_streamer(
            key="yolo-live",
            mode=WebRtcMode.SENDRECV,
            video_transformer_factory=YOLOTransformer,
            rtc_configuration=rtc_configuration,
            media_stream_constraints={"video": True, "audio": False},
        )

# ----------------------------
# Footer / Notes
# ----------------------------
with st.expander("Notes & Future Work"):
    st.markdown(
        """
- This demo runs on **CPU** for portability.
- We cache the model with `@st.cache_resource` to avoid reloads.
- Class names: `Oil`, `Hole`, `Cutting`, `Crack`.
- Live camera uses **WebRTC** via `streamlit-webrtc`. Throughput is device-dependent.
        """
    )
