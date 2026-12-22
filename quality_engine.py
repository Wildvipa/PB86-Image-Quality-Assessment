"""
quality_engine.py - Core Unified Medical Image Quality Assessment Engine.
Supports X-Ray and CT Scan modalities, engineered feature extraction (134 measurements),
MLP neural network, ResNet-18 Deep Learning, Grad-CAM explainability, and two-state Quality Gate.
"""
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

import qcore
from resnet18_model import build_resnet18
import explainability

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"

# Load saved models
XRAY_MODEL = json.loads((MODEL_DIR / "model_xray.json").read_text())
CT_MODEL = json.loads((MODEL_DIR / "model_ct.json").read_text())

# Defect definitions & Quality factor mapping
XRAY_DEFECTS = {
    "blur":     {"name": "Blur / Motion Smear",       "factor": "Sharpness",
                 "what": "Fine anatomical lines (vessels, rib borders) are smeared by patient movement or breathing."},
    "exposure": {"name": "Poor Exposure / Contrast",  "factor": "Exposure",
                 "what": "Image is over-penetrated (washed out) or under-penetrated (dark), reducing diagnostic contrast."},
    "position": {"name": "Rotated / Tilted Patient",  "factor": "Positioning",
                 "what": "Thoracic symmetry is lost due to patient rotation or angular tilt against detector."},
    "cutoff":   {"name": "Anatomy Cut Off",           "factor": "Anatomical Coverage",
                 "what": "Critical anatomical regions (costophrenic lung bases or apices) lie outside detector margins."},
    "artefact": {"name": "Artefacts & Foreign Objects", "factor": "Foreign Objects",
                 "what": "ECG leads, surgical clips, buttons, or metal jewellery obscuring thoracic structures."},
}

CT_DEFECTS = {
    "noise":  {"name": "Excessive Low-Dose Noise",  "factor": "Noise / Dose",
               "what": "Severe quantum mottle / grain from ultra-low mAs acquisition degrading low-contrast resolution."},
    "streak": {"name": "Streak Lines",               "factor": "Reconstruction",
               "what": "High-attenuation beam hardening streaks or photon starvation lines across thoracic tissues."},
    "metal":  {"name": "Metal Hardware Artefact",    "factor": "Metal Artefacts",
               "what": "Starburst streak patterns and severe photon extinction from pacemakers, dental or spinal metal."},
    "motion": {"name": "Motion Blur / Ghosting",     "factor": "Motion Blur",
               "what": "Double margins, shading, or ghosting from patient respiration or rapid cardiac pulsation."},
    "window": {"name": "Wrong Window Setting",       "factor": "Windowing / Contrast",
               "what": "Inappropriate HU window width/level (e.g., bone window for soft tissue) clipping parenchyma."},
}

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cache loaded ResNet models
_RESNET_CACHE = {}


def get_resnet_model(modality="xray"):
    if modality not in _RESNET_CACHE:
        ckpt = MODEL_DIR / f"resnet18_{modality}.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"ResNet-18 weights not found: {ckpt.name}")
        ckpt_path = str(ckpt) if ckpt.exists() else None
        model = build_resnet18(num_classes=5, checkpoint_path=ckpt_path, device=DEVICE)
        _RESNET_CACHE[modality] = model
    return _RESNET_CACHE[modality]


def _forward_mlp(features, model_meta):
    """Run the trained neural network (weights stored in model_<mod>.json)."""
    mean = np.asarray(model_meta["mean"], dtype=np.float64)
    scale = np.asarray(model_meta["scale"], dtype=np.float64)
    h = (np.asarray(features, dtype=np.float64) - mean) / (scale + 1e-8)
    layers = list(zip(model_meta["W"], model_meta["b"]))
    for i, (W, b) in enumerate(layers):
        h = h @ np.asarray(W) + np.asarray(b)
        h = np.maximum(h, 0) if i < len(layers) - 1 else 1 / (1 + np.exp(-h))
    return h


def factor_score(p, th):
    """
    Computes a continuous score 0-100 for a quality factor:
    - Probability far below cut-off -> score approaches 100
    - Probability exactly at cut-off -> score is 60 (the pass boundary)
    - Probability approaching 1.0 (certain defect) -> score approaches 0
    """
    r = p / (th + 1e-9)
    if r <= 1.0:
        return float(np.clip(100.0 - 40.0 * r, 60.0, 100.0))
    else:
        denom = max(1.0 - th, 1e-6)
        return float(np.clip(60.0 * (1.0 - (p - th) / denom), 0.0, 59.0))


def read_dicom_file(data, modality="xray", window_preset="auto"):
    """
    Reads DICOM byte stream or path. Uses pydicom if available, with fallback to struct parser.
    Converts to Hounsfield Units (HU) for CT and applies windowing presets.
    """
    try:
        import pydicom
        bio = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data
        ds = pydicom.dcmread(bio, force=True)
        pix = ds.pixel_array.astype(np.float64)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu = pix * slope + intercept

        wc = getattr(ds, "WindowCenter", None)
        ww = getattr(ds, "WindowWidth", None)
        if isinstance(wc, (list, pydicom.multival.MultiValue)):
            wc = float(wc[0])
        elif wc is not None:
            wc = float(wc)
        if isinstance(ww, (list, pydicom.multival.MultiValue)):
            ww = float(ww[0])
        elif ww is not None:
            ww = float(ww)

        # Apply Window Presets for CT
        if modality == "ct":
            if window_preset == "lung":
                wc, ww = -600.0, 1500.0
            elif window_preset == "soft_tissue":
                wc, ww = 40.0, 400.0
            elif window_preset == "bone":
                wc, ww = 400.0, 1800.0

        if wc is not None and ww is not None and ww > 0:
            lo, hi = wc - ww / 2.0, wc + ww / 2.0
            a = np.clip((hu - lo) / (hi - lo + 1e-9), 0.0, 1.0)
        else:
            p1, p99 = np.percentile(hu, 1), np.percentile(hu, 99)
            a = np.clip((hu - p1) / (p99 - p1 + 1e-9), 0.0, 1.0)

        photo = getattr(ds, "PhotometricInterpretation", "")
        if photo == "MONOCHROME1":
            a = 1.0 - a

        u8 = (a * 255.0).round().astype(np.uint8)
        return np.stack([u8] * 3, axis=-1)
    except Exception:
        # Fallback to basic struct reader
        pass

    # Basic uncompressed DICOM fallback
    import struct
    off = 132 if len(data) > 132 and data[128:132] == b"DICM" else 0
    explicit, tags, pix = True, {}, None
    long_vr = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"OD", b"OL", b"UC", b"UR", b"OV", b"SV", b"UV"}
    while off + 8 <= len(data):
        grp, el = struct.unpack_from("<HH", data, off)
        vr = data[off + 4:off + 6]
        if (grp == 2 or explicit) and vr.isalpha() and vr.isupper():
            if vr in long_vr:
                ln, hdr = struct.unpack_from("<I", data, off + 8)[0], 12
            else:
                ln, hdr = struct.unpack_from("<H", data, off + 6)[0], 8
        else:
            ln, hdr = struct.unpack_from("<I", data, off + 4)[0], 8
        start, key = off + hdr, (grp << 16) | el
        if key == 0x7FE00010:
            pix = start
            break
        if ln == 0xFFFFFFFF:
            off = start
            continue
        raw = data[start:start + ln]
        txt = lambda: raw.decode("latin-1").strip(" \x00")
        if key == 0x00280010: tags["rows"] = struct.unpack_from("<H", raw)[0]
        elif key == 0x00280011: tags["cols"] = struct.unpack_from("<H", raw)[0]
        elif key == 0x00280100: tags["bits"] = struct.unpack_from("<H", raw)[0]
        elif key == 0x00280103: tags["signed"] = struct.unpack_from("<H", raw)[0]
        elif key == 0x00281053: tags["slope"] = float(txt() or 1)
        elif key == 0x00281052: tags["icpt"] = float(txt() or 0)
        off = start + ln

    if pix is None or "rows" not in tags:
        raise ValueError("Could not parse DICOM file.")

    n = tags["rows"] * tags["cols"]
    dt = np.uint8 if tags.get("bits") == 8 else (np.int16 if tags.get("signed") else np.uint16)
    a = np.frombuffer(data, dtype=np.dtype(dt).newbyteorder("<"), count=n, offset=pix).astype(np.float64)
    a = a.reshape(tags["rows"], tags["cols"]) * tags.get("slope", 1.0) + tags.get("icpt", 0.0)
    lo, hi = float(np.percentile(a, 1)), float(np.percentile(a, 99))
    a = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    u8 = (a * 255).round().astype(np.uint8)
    return np.stack([u8] * 3, -1)


def load_image(path_or_file, modality="xray", window_preset="auto"):
    """
    Accepts filepath, Path, BytesIO, raw bytes, or Streamlit UploadedFile.
    Returns: (H, W, 3) uint8 numpy array in RGB format.
    """
    if hasattr(path_or_file, "name") and isinstance(path_or_file.name, str):
        name = path_or_file.name
    elif hasattr(path_or_file, "filename") and isinstance(path_or_file.filename, str):
        name = path_or_file.filename
    elif isinstance(path_or_file, (str, Path)):
        name = Path(path_or_file).name
    else:
        name = "scan.png"

    if hasattr(path_or_file, "getvalue"):
        data = path_or_file.getvalue()
    elif hasattr(path_or_file, "read"):
        data = path_or_file.read()
        if hasattr(path_or_file, "seek"):
            path_or_file.seek(0)
    elif isinstance(path_or_file, (bytes, bytearray)):
        data = bytes(path_or_file)
    elif isinstance(path_or_file, (str, Path)):
        data = Path(path_or_file).read_bytes()
    else:
        raise ValueError(f"Unsupported image input type: {type(path_or_file)}")

    if name.lower().endswith(".dcm"):
        return read_dicom_file(data, modality=modality, window_preset=window_preset)

    try:
        bio = io.BytesIO(data)
        im = Image.open(bio).convert("RGB")
        return np.asarray(im, dtype=np.uint8)
    except Exception as e:
        raise ValueError(f"Could not open image file ({name}): {e}. Supported formats: PNG, JPG, DICOM (.dcm).")


def analyse_scan(rgb_array, modality="xray", model_mode="hybrid", sensitivity=1.0, colormap_name="jet"):
    """
    Comprehensive technical quality evaluation:
    - 134 engineered measurements
    - MLP and/or ResNet-18 forward pass
    - Grad-CAM attention heatmap
    - Multi-factor weakest-link score
    - Formal two-state Quality Gate: Good / Proceed vs. Needs Review
    """
    model_meta = XRAY_MODEL if modality == "xray" else CT_MODEL
    defect_dict = XRAY_DEFECTS if modality == "xray" else CT_DEFECTS

    # 1. Feature Extraction (134 measurements)
    I_gray = qcore.prepare(rgb_array)  # (256, 256) float32 in [0, 1]
    features = qcore.features(I_gray)

    # 2. Model Inference
    # A. Feature MLP probabilities
    p_mlp = _forward_mlp(features, model_meta)

    # B. ResNet-18 probabilities & Grad-CAM
    p_cnn = None
    cam_map = None

    try:
        resnet = get_resnet_model(modality)
        t_input = torch.tensor(I_gray[None, None, :, :], dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            logits = resnet(t_input)
            p_cnn = torch.sigmoid(logits)[0].cpu().numpy()

        # Compute Grad-CAM for highest-confidence defect
        top_defect_idx = int(np.argmax(p_cnn if model_mode != "mlp" else p_mlp))
        gradcam_engine = explainability.GradCAM(resnet)
        cam_map = gradcam_engine.generate_heatmap(t_input, top_defect_idx)
        gradcam_engine.remove_hooks()
    except Exception as e:
        # Fallback to feature-based spatial map
        top_defect_idx = int(np.argmax(p_mlp))
        cam_map = explainability.generate_spatial_defect_map(I_gray, model_meta["labels"][top_defect_idx], p_mlp[top_defect_idx])

    # Blend probabilities based on selected model_mode
    if model_mode == "resnet18" and p_cnn is not None:
        p_final = p_cnn
    elif model_mode == "mlp" or p_cnn is None:
        p_final = p_mlp
    else:  # hybrid
        p_final = 0.5 * p_mlp + 0.5 * p_cnn

    # 3. Objective 1: Defect detection with tuned cut-offs
    defects = []
    has_any_defect = False
    for i, key in enumerate(model_meta["labels"]):
        base_th = model_meta["thresholds"][i]
        eff_th = float(np.clip(base_th * sensitivity, 0.10, 0.90))
        prob = float(p_final[i])
        is_present = bool(prob >= eff_th)
        if is_present:
            has_any_defect = True

        f_score = round(factor_score(prob, eff_th))
        d_info = defect_dict.get(key, {"name": key.title(), "factor": key.title(), "what": "Technical anomaly"})

        defects.append({
            "key": key,
            "name": d_info["name"],
            "factor": d_info["factor"],
            "what": d_info["what"],
            "probability": prob,
            "cutoff": eff_th,
            "base_cutoff": base_th,
            "present": is_present,
            "factor_score": f_score
        })

    found_defects = [d for d in defects if d["present"]]

    # 4. Objective 2: Overall Quality Score (Weakest link)
    overall_score = min(d["factor_score"] for d in defects)
    if overall_score >= 80:
        grade = "Good"
    elif overall_score >= 60:
        grade = "Acceptable"
    else:
        grade = "Poor"

    # 5. Formal Two-State Quality Gate (Phase 8)
    # Sensitivity-focused rule: If any defect is flagged OR overall score < 60, gate is triggered
    if overall_score >= 60 and not has_any_defect:
        quality_gate = "Good / Proceed (Suitable for Downstream AI)"
        gate_status = "PASS"
        gate_summary = "Scan satisfies technical quality standards. Contrast, positioning, and resolution are sufficient for downstream automated analysis."
    else:
        quality_gate = "Needs Review (Flagged for Human Quality Audit)"
        gate_status = "FLAGGED"
        def_names = ", ".join(d["name"] for d in found_defects) if found_defects else "Sub-threshold cumulative degradation"
        gate_summary = f"Technical issues detected ({def_names}). Low technical confidence risks misclassification in downstream AI. Manual review required."

    # 6. Key Measurements vs Normal Reference Range
    measurements = []
    for key, ref in model_meta.get("reference", {}).items():
        v = float(features[ref["index"]])
        lo, hi = float(ref["lo"]), float(ref["hi"])
        measurements.append({
            "key": key,
            "label": ref["label"],
            "value": v,
            "lo": lo,
            "hi": hi,
            "normal": bool(lo <= v <= hi)
        })

    # 7. Generate Overlaid Heatmap for Explainability
    if cam_map is None:
        cam_map = np.zeros((256, 256), dtype=np.float32)

    overlaid_rgb = explainability.overlay_heatmap(
        rgb_array,
        cam_map,
        colormap_name=colormap_name,
        alpha=0.45
    )

    return {
        "modality": modality,
        "size": f"{rgb_array.shape[1]} x {rgb_array.shape[0]}",
        "model_mode": model_mode,
        "overall": overall_score,
        "grade": grade,
        "quality_gate": quality_gate,
        "gate_status": gate_status,
        "gate_summary": gate_summary,
        "defects": defects,
        "found": found_defects,
        "measurements": measurements,
        "n_features": len(features),
        "cam_map": cam_map,
        "overlaid_rgb": overlaid_rgb,
        "p_mlp": p_mlp.tolist(),
        "p_cnn": p_cnn.tolist() if p_cnn is not None else None
    }
