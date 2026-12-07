import os
import io
import tempfile
import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

IMAGE_EXTS = {"jpg", "jpeg", "png", "webp"}
VIDEO_EXTS = {"mp4", "mov", "avi", "mkv"}

st.set_page_config(
    page_title="Deteksi Kerusakan Jalan - YOLO11n",
    page_icon="🛣️",
    layout="wide",
)

st.title("🛣️ Deteksi & Klasifikasi Kerusakan Jalan (YOLO11n)")
st.caption("IS 794 Deep Learning — Group 7 | Wilayah Tangerang Raya")

# Sidebar konfigurasi
st.sidebar.header("Pengaturan Model")
default_model_path = os.path.join(os.path.dirname(__file__), "best_yolo11n_road_final.pt")
model_path = st.sidebar.text_input("Path Model (.pt)", value=default_model_path)
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
frame_skip = st.sidebar.slider(
    "Frame Skip (untuk Video)",
    min_value=1,
    max_value=10,
    value=3,
    step=1,
    help="Proses setiap N frame. Nilai lebih besar membuat proses video di CPU lebih cepat.",
)


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


def extract_rows(res) -> list[dict]:
    """Ambil daftar kelas dan confidence dari hasil prediksi satu frame/gambar."""
    rows = []
    boxes = res.boxes
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = res.names[cls_id]
            conf = float(box.conf[0])
            rows.append({"Kelas": cls_name, "Confidence": round(conf, 4)})
    return rows


def render_summary(rows: list[dict], show_detail: bool = True) -> None:
    """Tampilkan rekap deteksi per kelas (dan detail bounding box jika diminta)."""
    if not rows:
        st.warning("Tidak ada objek kerusakan jalan yang terdeteksi pada threshold ini. Coba turunkan Confidence Threshold di sidebar.")
        return

    df_det = pd.DataFrame(rows)
    summary = df_det.groupby("Kelas", as_index=False).agg(
        Jumlah=("Kelas", "count"),
        Rata_Confidence=("Confidence", "mean"),
    )
    summary["Rata_Confidence"] = summary["Rata_Confidence"].map(lambda x: f"{x:.2%}")

    if show_detail:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Rekap per Kelas:**")
            st.dataframe(summary, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Detail Bounding Box:**")
            df_display = df_det.copy()
            df_display["Confidence"] = df_display["Confidence"].map(lambda x: f"{x:.2%}")
            st.dataframe(df_display, use_container_width=True, hide_index=True)
    else:
        st.markdown("**Rekap Deteksi di Seluruh Frame yang Diproses:**")
        st.dataframe(summary, use_container_width=True, hide_index=True)


def process_image(uploaded_file) -> None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Mendeteksi kondisi jalan..."):
        results = model.predict(image, conf=conf_threshold, verbose=False)
        res = results[0]
        plotted_bgr = res.plot()
        plotted_rgb = Image.fromarray(plotted_bgr[:, :, ::-1])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)
    with col2:
        st.subheader("Hasil Deteksi YOLO11n")
        st.image(plotted_rgb, use_container_width=True)

    st.divider()
    st.subheader("Ringkasan Hasil Deteksi")

    rows = extract_rows(res)
    render_summary(rows, show_detail=True)

    if rows:
        buf = io.BytesIO()
        plotted_rgb.save(buf, format="PNG")
        st.download_button(
            label="⬇️ Download Gambar Hasil Deteksi",
            data=buf.getvalue(),
            file_name=f"deteksi_{uploaded_file.name}.png",
            mime="image/png",
        )


def process_video(uploaded_file, file_ext: str) -> None:
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}")
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_in_path = tmp_in.name
    tmp_out_path = tmp_out.name
    tmp_in.close()
    tmp_out.close()

    all_rows: list[dict] = []
    cap = None
    writer = None

    try:
        with open(tmp_in_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            st.error("Gagal membaca file video. Pastikan format video valid.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_fps = max(fps / frame_skip, 1.0)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_out_path, fourcc, out_fps, (width, height))

        st.subheader("Hasil Deteksi Video (Live Preview)")
        progress_bar = st.progress(0)
        status_text = st.empty()
        frame_placeholder = st.empty()

        frame_idx = 0
        processed_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % frame_skip != 0:
                continue

            results = model.predict(frame, conf=conf_threshold, verbose=False)
            res = results[0]
            annotated_bgr = res.plot()
            writer.write(annotated_bgr)

            all_rows.extend(extract_rows(res))
            processed_count += 1

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(annotated_rgb, channels="RGB", use_container_width=True)

            if total_frames > 0:
                progress = min(frame_idx / total_frames, 1.0)
                progress_bar.progress(progress)
                status_text.caption(f"Memproses frame {frame_idx}/{total_frames} (diprediksi: {processed_count} frame)")
            else:
                status_text.caption(f"Memproses frame {frame_idx} (diprediksi: {processed_count} frame)")

        progress_bar.progress(1.0)
        st.success(f"Pemrosesan video selesai! Total {processed_count} frame berhasil dideteksi.")

        writer.release()
        writer = None

        st.divider()
        st.subheader("Ringkasan Hasil Deteksi Video")
        render_summary(all_rows, show_detail=False)

        with open(tmp_out_path, "rb") as f:
            video_bytes = f.read()

        base_name = os.path.splitext(uploaded_file.name)[0]
        st.download_button(
            label="⬇️ Download Video Hasil Deteksi (.mp4)",
            data=video_bytes,
            file_name=f"deteksi_{base_name}.mp4",
            mime="video/mp4",
        )
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        for p in (tmp_in_path, tmp_out_path):
            if os.path.exists(p):
                os.remove(p)


if not os.path.exists(model_path):
    st.error(f"File model tidak ditemukan di: `{model_path}`")
    st.info("Pastikan file `best_yolo11n_road_final.pt` berada di folder yang sama dengan `app.py`.")
    st.stop()

model = load_model(model_path)

uploaded_file = st.file_uploader(
    "Upload foto atau video permukaan jalan (.jpg, .jpeg, .png, .webp, .mp4, .mov, .avi, .mkv)",
    type=sorted(IMAGE_EXTS | VIDEO_EXTS),
)

if uploaded_file is not None:
    file_ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if file_ext in IMAGE_EXTS:
        process_image(uploaded_file)
    elif file_ext in VIDEO_EXTS:
        process_video(uploaded_file, file_ext)
    else:
        st.error("Format file tidak didukung.")
else:
    st.info("Silakan upload foto atau video jalan untuk memulai deteksi.")
