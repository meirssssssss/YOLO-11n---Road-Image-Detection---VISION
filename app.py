from pathlib import Path
from io import BytesIO
import json
import threading
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'selected_model.pt'
SETTINGS = ROOT / 'inference_selection.json'
st.set_page_config(page_title='Deteksi Kerusakan Jalan', layout='wide')
st.title('Deteksi Kerusakan Jalan — YOLO11n')

@st.cache_resource
def load_model(path, modified):
    return YOLO(str(path)), threading.RLock()

if not WEIGHTS.is_file():
    st.error('Letakkan selected_model.pt di folder yang sama dengan app.py.')
    st.stop()
model, lock = load_model(WEIGHTS, WEIGHTS.stat().st_mtime_ns)
default_iou = 0.5
if SETTINGS.is_file():
    try:
        default_iou = float(json.loads(SETTINGS.read_text())['iou'])
        if not 0.1 <= default_iou <= 0.9:
            default_iou = 0.5
    except (ValueError, KeyError, TypeError, OSError):
        pass
conf = st.sidebar.slider('Confidence threshold', 0.05, 0.95, 0.25, 0.05)
iou = st.sidebar.slider('NMS IoU threshold', 0.1, 0.9, default_iou, 0.05)
xai = st.sidebar.checkbox('Tampilkan Occlusion Sensitivity', False)
file = st.file_uploader('Unggah gambar jalan', type=['jpg','jpeg','png'])
if file is None:
    st.stop()
try:
    img = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
except (OSError, ValueError):
    st.error('Gambar tidak dapat dibaca.')
    st.stop()

def predict(image, threshold):
    with lock:
        return model.predict(source=image, imgsz=640, conf=threshold, iou=iou,
                             device='cpu', augment=False, verbose=False)[0]

result = predict(img, conf)
annotated = Image.fromarray(result.plot()[:, :, ::-1])
a,b = st.columns(2)
a.image(img, caption='Original Image', use_container_width=True)
b.image(annotated, caption='Final Identification', use_container_width=True)
boxes = result.boxes
rows = [{'Kelas': result.names[int(c)], 'Confidence': float(s)}
        for c,s in zip(boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist())]
if rows:
    st.dataframe(pd.DataFrame(rows).style.format({'Confidence':'{:.2%}'}), use_container_width=True)
else:
    st.info('Tidak ada objek terdeteksi pada threshold ini.')
buffer = BytesIO(); annotated.save(buffer, format='PNG')
st.download_button('Unduh hasil deteksi', buffer.getvalue(), 'detection.png', 'image/png')

def overlap(boxes, target):
    lo = np.maximum(boxes[:, :2], target[:2]); hi = np.minimum(boxes[:, 2:], target[2:])
    inter = np.prod(np.maximum(hi-lo, 0), axis=1)
    area = np.prod(np.maximum(boxes[:,2:]-boxes[:,:2],0),axis=1)
    ta = np.prod(np.maximum(target[2:]-target[:2],0))
    return inter / np.maximum(area+ta-inter, 1e-9)

if xai and rows:
    st.subheader('Explainable AI — Occlusion Sensitivity')
    idx = st.selectbox('Objek target', range(len(rows)), format_func=lambda i: f"{i+1}. {rows[i]['Kelas']} ({rows[i]['Confidence']:.1%})")
    if st.button('Jalankan 100 percobaan masking'):
        import matplotlib.pyplot as plt
        target = boxes.xyxy[idx].cpu().numpy(); cls = int(boxes.cls[idx]); base = float(boxes.conf[idx])
        arr = np.array(img); h,w = arr.shape[:2]
        if min(h,w)<10:
            st.error('Gambar terlalu kecil untuk grid 10 × 10.'); st.stop()
        ys = np.linspace(0,h,11,dtype=int); xs = np.linspace(0,w,11,dtype=int)
        drops = np.zeros((10,10)); progress = st.progress(0)
        for r in range(10):
            for c in range(10):
                masked = arr.copy(); masked[ys[r]:ys[r+1],xs[c]:xs[c+1]] = 114
                pred = predict(Image.fromarray(masked), 0.001).boxes
                xy = pred.xyxy.cpu().numpy(); scores = pred.conf.cpu().numpy()
                valid = (pred.cls.cpu().numpy()==cls) & (overlap(xy,target)>=0.5)
                score = float(scores[valid].max()) if valid.any() else 0.0
                drops[r,c] = base-score
                progress.progress((r*10+c+1)/100)
        fig, axes = plt.subplots(1,3,figsize=(13,4))
        axes[0].imshow(img); axes[0].set_title('Original Image')
        axes[1].imshow(img); heat = axes[1].imshow(drops, cmap='coolwarm', alpha=.55, extent=(0,w,h,0), interpolation='nearest', vmin=-1,vmax=1)
        axes[1].set_title('Occlusion Sensitivity'); fig.colorbar(heat,ax=axes[1],fraction=.046,label='Penurunan confidence')
        axes[2].imshow(annotated); axes[2].set_title('Final Identification')
        for ax in axes: ax.axis('off')
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.caption('Merah: confidence turun; biru: confidence naik. Objek dicocokkan berdasarkan kelas dan IoU ≥ 0,5. Jika tidak ditemukan, skor dianggap nol. Heatmap menunjukkan sensitivitas, bukan bukti kausal mutlak.')
