import streamlit as st
import numpy as np
import cv2
import joblib
from PIL import Image
import io
import os
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern, hog
from skimage.measure import label, regionprops
from scipy.stats import skew, kurtosis


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pet Facial Expression Classifier",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main { background-color: #f8f9fa; }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    .hero-sub {
        font-size: 1rem;
        color: #6c757d;
        text-align: center;
        margin-bottom: 2rem;
    }

    .result-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.07);
        margin-top: 1.5rem;
    }

    .label-badge {
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        font-size: 1.3rem;
        font-weight: 700;
        color: white;
        margin-bottom: 0.5rem;
    }

    .confidence-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 0.35rem 0;
        font-size: 0.92rem;
    }
    .conf-label { color: #495057; font-weight: 500; min-width: 70px; }
    .conf-bar-bg {
        flex: 1;
        height: 10px;
        background: #e9ecef;
        border-radius: 10px;
        margin: 0 12px;
        overflow: hidden;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    .conf-pct { color: #343a40; font-weight: 600; min-width: 45px; text-align: right; }

    .info-box {
        background: #e8f4fd;
        border-left: 4px solid #4a90e2;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        font-size: 0.88rem;
        color: #2c3e50;
        margin-top: 1rem;
    }

    .stFileUploader > label { font-weight: 600; color: #1a1a2e; }

    div[data-testid="stFileUploader"] > div {
        border: 2px dashed #c0c8d4;
        border-radius: 12px;
        background: white;
    }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────────────────────────────
FIXED_SIZE  = (256, 256)
CLASS_NAMES = ['Angry', 'Other', 'Sad', 'happy']
EMOJI       = {'happy': '😄', 'Sad': '😢', 'Angry': '😠', 'Other': '🐾'}
CLASS_COLOR = {
    'happy':  '#2ecc71',
    'Sad':    '#3498db',
    'Angry':  '#e74c3c',
    'Other':  '#9b59b6',
}
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Load models ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    scaler   = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    selector = joblib.load(os.path.join(MODEL_DIR, "selector.pkl"))
    le       = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    model    = joblib.load(os.path.join(MODEL_DIR, "petfacialmodel.pkl"))
    return scaler, selector, le, model

# ── Feature extraction helpers ───────────────────────────────────────────────
def safe_stat(func, arr, default=0.0):
    arr = np.asarray(arr).astype(np.float32).ravel()
    if arr.size == 0:
        return float(default)
    try:
        val = func(arr)
        return float(default) if (np.isnan(val) or np.isinf(val)) else float(val)
    except:
        return float(default)

def create_face_region_mask(img_rgb):
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lower = np.array([0, 10, 40], dtype=np.uint8)
    upper = np.array([180, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(img_hsv, lower, upper)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest_idx, 255, 0).astype(np.uint8)
    return mask

def create_expression_region_mask(img_rgb):
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, dark_mask = cv2.threshold(img_gray, 80, 255, cv2.THRESH_BINARY_INV)
    face_mask = create_face_region_mask(img_rgb)
    expression_mask = cv2.bitwise_and(dark_mask, dark_mask, mask=face_mask)
    kernel = np.ones((3, 3), np.uint8)
    expression_mask = cv2.morphologyEx(expression_mask, cv2.MORPH_OPEN, kernel)
    expression_mask = cv2.morphologyEx(expression_mask, cv2.MORPH_CLOSE, kernel)
    return expression_mask

def extract_color_features(img_rgb, img_gray, img_hsv, img_lab):
    feats = {}
    for i, ch in enumerate(['r', 'g', 'b']):
        c = img_rgb[:, :, i]
        feats[f'rgb_mean_{ch}'] = float(np.mean(c))
        feats[f'rgb_std_{ch}']  = float(np.std(c))
        feats[f'rgb_skew_{ch}'] = safe_stat(skew, c)
    for i, ch in enumerate(['h', 's', 'v']):
        c = img_hsv[:, :, i]
        feats[f'hsv_mean_{ch}'] = float(np.mean(c))
        feats[f'hsv_std_{ch}']  = float(np.std(c))
    for i, ch in enumerate(['l', 'a', 'b']):
        c = img_lab[:, :, i]
        feats[f'lab_mean_{ch}'] = float(np.mean(c))
        feats[f'lab_std_{ch}']  = float(np.std(c))
    feats['gray_mean']     = float(np.mean(img_gray))
    feats['gray_std']      = float(np.std(img_gray))
    feats['gray_skew']     = safe_stat(skew, img_gray)
    feats['gray_kurtosis'] = safe_stat(kurtosis, img_gray)
    hist_density, _ = np.histogram(img_gray, bins=256, range=(0, 256), density=True)
    feats['gray_entropy'] = float(-np.sum(hist_density * np.log2(hist_density + 1e-12)))
    bins = 8
    for i, ch in enumerate(['r', 'g', 'b']):
        hist = cv2.calcHist([img_rgb], [i], None, [bins], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-12)
        for j, val in enumerate(hist):
            feats[f'rgb_hist_{ch}_{j}'] = float(val)
    return feats

def extract_glcm_features(img_gray):
    feats = {}
    glcm = graycomatrix(img_gray, distances=[1, 2],
                        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=256, symmetric=True, normed=True)
    for prop in ['contrast', 'correlation', 'energy', 'homogeneity']:
        vals = graycoprops(glcm, prop).flatten()
        feats[f'glcm_{prop}_mean'] = float(np.mean(vals))
        feats[f'glcm_{prop}_std']  = float(np.std(vals))
    return feats

def extract_lbp_features(img_gray, radius=1, n_points=8):
    feats = {}
    lbp = local_binary_pattern(img_gray, n_points, radius, method='uniform')
    n_bins = int(lbp.max()) + 1
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    for i, val in enumerate(hist):
        feats[f'lbp_hist_{i}'] = float(val)
    feats['lbp_mean'] = float(np.mean(lbp))
    feats['lbp_std']  = float(np.std(lbp))
    return feats

def extract_shape_features(img_rgb):
    feats = {}
    mask = create_face_region_mask(img_rgb)
    labeled = label(mask > 0)
    props = regionprops(labeled)
    defaults = {
        'face_area': 0, 'face_perimeter': 0, 'face_eccentricity': 0,
        'face_solidity': 0, 'face_extent': 0, 'face_aspect_ratio': 1,
        'face_major_axis': 0, 'face_minor_axis': 0
    }
    if len(props) == 0:
        feats.update(defaults)
    else:
        r = max(props, key=lambda p: p.area)
        bbox = r.bbox
        h = max(bbox[2] - bbox[0], 1)
        w = max(bbox[3] - bbox[1], 1)
        feats['face_area']        = float(r.area)
        feats['face_perimeter']   = float(r.perimeter)
        feats['face_eccentricity']= float(r.eccentricity)
        feats['face_solidity']    = float(r.solidity)
        feats['face_extent']      = float(r.extent)
        feats['face_aspect_ratio']= float(w / h)
        feats['face_major_axis']  = float(r.major_axis_length)
        feats['face_minor_axis']  = float(r.minor_axis_length)
    exp_mask = create_expression_region_mask(img_rgb)
    exp_labeled = label(exp_mask > 0)
    exp_props = regionprops(exp_labeled)
    feats['expression_region_count'] = len(exp_props)
    if exp_props:
        areas = [p.area for p in exp_props]
        feats['expression_total_area'] = float(sum(areas))
        feats['expression_max_area']   = float(max(areas))
        feats['expression_mean_area']  = float(np.mean(areas))
    else:
        feats['expression_total_area'] = 0.0
        feats['expression_max_area']   = 0.0
        feats['expression_mean_area']  = 0.0
    return feats

HOG_TRAIN_LEN = 1761   # HOG features seen during training (first N of full HOG vector)
LESION_TRAIN_KEYS = [  # Exactly 8 lesion features in training order
    'lesion_mean_r', 'lesion_mean_g', 'lesion_total_area',
    'lesion_coverage_ratio', 'lesion_mean_area', 'lesion_std_area',
    'lesion_max_area', 'lesion_mean_b',
]

def extract_hog_features(img_gray):
    """Extract HOG features, keeping only the first HOG_TRAIN_LEN to match training."""
    hog_vec = hog(img_gray, orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True)
    # Training CSV only had hog_0 .. hog_1760 (first 1761 of 8100)
    hog_vec = hog_vec[:HOG_TRAIN_LEN]
    return {f'hog_{i}': float(v) for i, v in enumerate(hog_vec)}

def extract_lesion_features(img_rgb):
    """Extract lesion features matching the 8 columns present in training."""
    mask = create_expression_region_mask(img_rgb)
    total_px = mask.size
    lesion_px = int(np.sum(mask > 0))
    labeled = label(mask > 0)
    regions = regionprops(labeled)

    areas = [r.area for r in regions] if regions else []
    mask_u8 = mask.astype(np.uint8) if mask.dtype != np.uint8 else mask
    masked_rgb = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_u8)

    if lesion_px > 0:
        pixels = masked_rgb.reshape(-1, 3)[mask.ravel() > 0]
        mean_r = float(np.mean(pixels[:, 0]))
        mean_g = float(np.mean(pixels[:, 1]))
        mean_b = float(np.mean(pixels[:, 2]))
    else:
        mean_r = mean_g = mean_b = 0.0

    return {
        'lesion_mean_r':        mean_r,
        'lesion_mean_g':        mean_g,
        'lesion_total_area':    float(sum(areas)) if areas else 0.0,
        'lesion_coverage_ratio':float(lesion_px / total_px) if total_px else 0.0,
        'lesion_mean_area':     float(np.mean(areas)) if areas else 0.0,
        'lesion_std_area':      float(np.std(areas))  if areas else 0.0,
        'lesion_max_area':      float(max(areas))     if areas else 0.0,
        'lesion_mean_b':        mean_b,
    }

# Exact training feature order: color(50) + glcm(8) + lbp(12) + shape(12) + hog(1761) + lesion(8)
# Total = 1851, matching scaler.n_features_in_
FEATURE_ORDER = (
    # color (50)
    ['rgb_mean_r','rgb_mean_g','rgb_mean_b',
     'rgb_std_r','rgb_std_g','rgb_std_b',
     'rgb_skew_r','rgb_skew_g','rgb_skew_b',
     'hsv_mean_h','hsv_mean_s','hsv_mean_v',
     'hsv_std_h','hsv_std_s','hsv_std_v',
     'lab_mean_l','lab_mean_a','lab_mean_b',
     'lab_std_l','lab_std_a','lab_std_b',
     'gray_mean','gray_std','gray_skew','gray_kurtosis','gray_entropy'] +
    [f'rgb_hist_{c}_{j}' for c in ['r','g','b'] for j in range(8)] +   # 24
    # glcm (8)
    [f'glcm_{p}_{s}' for p in ['contrast','correlation','energy','homogeneity']
                     for s in ['mean','std']] +
    # lbp (12): 10 hist bins + mean + std
    [f'lbp_hist_{i}' for i in range(10)] + ['lbp_mean','lbp_std'] +
    # shape (12)
    ['face_area','face_perimeter','face_eccentricity','face_solidity',
     'face_extent','face_aspect_ratio','face_major_axis','face_minor_axis',
     'expression_region_count','expression_total_area',
     'expression_max_area','expression_mean_area'] +
    # hog (1761)
    [f'hog_{i}' for i in range(HOG_TRAIN_LEN)] +
    # lesion (8)
    LESION_TRAIN_KEYS
)

def predict_image(pil_img, scaler, selector, le, model):
    img_array = np.array(pil_img.convert('RGB'))
    img_bgr  = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_bgr  = cv2.resize(img_bgr, FIXED_SIZE)
    img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_hsv  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)

    feats = {}
    feats.update(extract_color_features(img_rgb, img_gray, img_hsv, img_lab))
    feats.update(extract_glcm_features(img_gray))
    feats.update(extract_lbp_features(img_gray))
    feats.update(extract_shape_features(img_rgb))
    feats.update(extract_hog_features(img_gray))
    feats.update(extract_lesion_features(img_rgb))

    # Build vector in exact training order (1851 features)
    X = np.array([feats.get(f, 0.0) for f in FEATURE_ORDER]).reshape(1, -1)
    X = np.nan_to_num(X)

    assert X.shape[1] == scaler.n_features_in_, \
        f"Feature mismatch: got {X.shape[1]}, expected {scaler.n_features_in_}"

    X_scaled = scaler.transform(X)
    X_sel    = selector.transform(X_scaled)

    pred_idx   = model.predict(X_sel)[0]
    pred_label = le.inverse_transform([pred_idx])[0]

    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_sel)[0]
        conf  = {le.inverse_transform([i])[0]: float(p) for i, p in enumerate(proba)}
    else:
        conf = {cls: 0.0 for cls in le.classes_}
        conf[pred_label] = 1.0

    return pred_label, conf, img_rgb

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">🐾 Pet Facial Expression Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Upload a pet photo and let the model detect its emotional state</div>', unsafe_allow_html=True)

# Load models
try:
    scaler, selector, le, model = load_models()
except Exception as e:
    st.error(f"❌ Failed to load model files: {e}\n\nMake sure all `.pkl` files are in the same folder as `app.py`.")
    st.stop()

# ── Class legend strip ────────────────────────────────────────────────────────
cols = st.columns(4)
label_map = {'happy': 'Happy 😄', 'Sad': 'Sad 😢', 'Angry': 'Angry 😠', 'Other': 'Other 🐾'}
for col, (cls, display) in zip(cols, label_map.items()):
    col.markdown(
        f'<div style="text-align:center;background:{CLASS_COLOR[cls]};color:white;'
        f'border-radius:8px;padding:6px 0;font-weight:600;font-size:0.85rem">{display}</div>',
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a pet image",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    help="Supported formats: JPG, PNG, BMP, WEBP"
)

if uploaded_file:
    pil_img = Image.open(uploaded_file)

    with st.spinner("Analyzing facial expression…"):
        try:
            pred_label, conf, img_rgb = predict_image(pil_img, scaler, selector, le, model)
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.stop()

    # ── Layout: image + results ──────────────────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.image(img_rgb, caption="Uploaded Image", use_container_width=True)

    with right:
        color = CLASS_COLOR[pred_label]
        emoji = EMOJI[pred_label]
        st.markdown(
            f'<div class="result-card">'
            f'<p style="font-size:0.8rem;color:#6c757d;font-weight:600;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px">Detected Expression</p>'
            f'<span class="label-badge" style="background:{color}">{emoji} {pred_label.capitalize()}</span>'
            f'<p style="font-size:0.85rem;color:#6c757d;margin-top:4px">Confidence: <strong style="color:{color}">{conf[pred_label]:.1%}</strong></p>'
            f'<hr style="border:none;border-top:1px solid #f0f0f0;margin:1rem 0">'
            f'<p style="font-size:0.82rem;font-weight:600;color:#495057;margin-bottom:0.6rem">All Class Probabilities</p>',
            unsafe_allow_html=True
        )

        sorted_classes = sorted(conf, key=conf.get, reverse=True)
        bar_html = ""
        for cls in sorted_classes:
            pct   = conf[cls]
            width = int(pct * 100)
            c     = CLASS_COLOR[cls]
            bold  = "font-weight:700" if cls == pred_label else ""
            bar_html += (
                f'<div class="confidence-row">'
                f'<span class="conf-label" style="{bold}">{EMOJI[cls]} {cls.capitalize()}</span>'
                f'<div class="conf-bar-bg"><div class="conf-bar-fill" style="width:{width}%;background:{c}"></div></div>'
                f'<span class="conf-pct" style="{bold}">{pct:.1%}</span>'
                f'</div>'
            )

        st.markdown(bar_html + '</div>', unsafe_allow_html=True)

    # ── Info box ──────────────────────────────────────────────────────────────
    st.markdown(
        '<div class="info-box">ℹ️ <strong>Model:</strong> Random Forest Classifier trained on the Kaggle Pet Facial Expression dataset using '
        'color, GLCM texture, LBP, HOG, shape, and lesion features (1851 → 50 selected). '
        'Test Accuracy: <strong>40.71%</strong> — note that this is a multi-class task with 4 expression categories.</div>',
        unsafe_allow_html=True
    )

else:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;background:white;border-radius:16px;
                box-shadow:0 4px 20px rgba(0,0,0,0.05);color:#adb5bd;margin-top:1rem">
        <div style="font-size:3rem;margin-bottom:0.5rem">📷</div>
        <div style="font-size:1rem;font-weight:500">Upload an image to get started</div>
        <div style="font-size:0.85rem;margin-top:0.3rem">Works best with close-up pet face photos</div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center;font-size:0.78rem;color:#ced4da">'
    'Big Data Laboratory Activity 5 · Cabilan & Matugas · Pet Facial Expression Classification</p>',
    unsafe_allow_html=True
)