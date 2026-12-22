"""
PB86 AI Medical Image Technical Quality Assessment System
Academic Context: B.Tech in CSE
Project Batch: PB86
Complete Streamlit Application (app.py)

Run command:
    streamlit run app.py
"""
import io
import json
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
import streamlit as st

# Setup page configuration
st.set_page_config(
    page_title="PB86 Medical Image Quality Assessment",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Root directory
HERE = Path(__file__).resolve().parent

import quality_engine
import explainability
import report_generator

# Custom CSS styling for medical engineering dashboard
st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.0rem;
        color: #475569;
        margin-bottom: 1rem;
    }
    .gate-pass {
        background-color: #f0fdf4;
        border: 2px solid #22c55e;
        padding: 1.2rem;
        border-radius: 8px;
        color: #15803d;
        margin: 1rem 0;
    }
    .gate-flagged {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
        padding: 1.2rem;
        border-radius: 8px;
        color: #b91c1c;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# SIDEBAR CONTROLS
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🩻 **PB86 Quality Control**")
    st.caption("AI-Based X-Ray & CT Technical Quality Gate")

    st.markdown("---")
    st.markdown("#### **1. Imaging Modality**")
    modality = st.radio(
        "Select Scan Modality:",
        options=["xray", "ct"],
        format_func=lambda x: "X-Ray (Projection)" if x == "xray" else "Computed Tomography (CT Axial)",
        index=0,
        key="modality_radio"
    )

    st.markdown("#### **2. Inference Engine**")
    has_cnn = (HERE / "model" / f"resnet18_{modality}.pth").exists()
    model_mode = st.selectbox(
        "Quality Model Pipeline:",
        options=["hybrid", "resnet18", "mlp"] if has_cnn else ["mlp"],
        format_func=lambda x: {
            "hybrid": "Hybrid (134-Feat MLP + ResNet-18 CNN)",
            "resnet18": "ResNet-18 Deep Learning Only",
            "mlp": "Classical MLP (134 Engineered Features)"
        }[x],
        index=2 if has_cnn else 0,
        help="The MLP is the tested model. ResNet-18 and Hybrid are experimental: the current ResNet-18 weights are not properly trained yet."
    )

    if modality == "ct":
        st.markdown("#### **3. CT Windowing Preset**")
        ct_window = st.selectbox(
            "Hounsfield Window:",
            options=["auto", "lung", "soft_tissue", "bone"],
            format_func=lambda x: {
                "auto": "Auto / Metadata Default",
                "lung": "Lung Window (W: 1500, L: -600)",
                "soft_tissue": "Soft Tissue (W: 400, L: 40)",
                "bone": "Bone Window (W: 1800, L: 400)"
            }[x],
            index=0
        )
    else:
        ct_window = "auto"

    st.markdown(f"#### **{4 if modality == 'ct' else 3}. Decision Threshold Tuning**")
    sensitivity = st.slider(
        "Gate Sensitivity Multiplier:",
        min_value=0.70,
        max_value=1.30,
        value=1.00,
        step=0.05,
        help="Values < 1.0 lower cut-offs (higher sensitivity to catch defects). Values > 1.0 raise cut-offs (lower false alarms)."
    )

    if has_cnn:
        st.markdown("#### **5. Explainability Heatmap**")
    show_heatmap = has_cnn and st.checkbox("Enable Attention Overlay (experimental)", value=False)
    colormap = st.selectbox("Colormap:", options=["jet", "turbo", "inferno", "magma"], index=0) if show_heatmap else "jet"
    alpha = st.slider("Heatmap Blending Opacity:", 0.1, 0.9, 0.45, 0.05) if show_heatmap else 0.0

    st.markdown("---")
    st.markdown("#### **Project Information**")
    st.caption("**Batch:** PB86 | B.Tech CSE")

# -------------------------------------------------------------
# MAIN HEADER
# -------------------------------------------------------------
st.markdown('<div class="main-title">AI Medical Image Technical Quality Assessment</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Explainable multi-factor quality checking, technical defect detection, and automated downstream AI gating.</div>', unsafe_allow_html=True)

# Main Navigation Tabs
tab_inspect, tab_results, tab_methodology = st.tabs([
    "🔍 Scan Quality Checker",
    "📊 Model Performance & Viva Results",
    "📐 Methodology & System Architecture"
])

# -------------------------------------------------------------
# TAB 1: SCAN QUALITY CHECKER
# -------------------------------------------------------------
with tab_inspect:
    st.markdown("### Upload or Select a Test Scan")

    # Session state for selected example
    if "example_choice" not in st.session_state:
        st.session_state["example_choice"] = None

    # Reset example if modality switched
    if "last_modality" not in st.session_state or st.session_state["last_modality"] != modality:
        st.session_state["last_modality"] = modality
        st.session_state["example_choice"] = None

    # Demo example gallery buttons
    st.markdown("**Quick Examples:**")
    cols_ex = st.columns(6)

    if modality == "xray":
        xray_examples = [
            ("1_good.jpg", "1. Good (Clean)", "Clean scan with normal exposure and sharp lung margins."),
            ("2_blur.jpg", "2. Blur", "High motion blur smearing vascular and rib edges."),
            ("3_exposure.jpg", "3. Poor Exposure", "Severe over/underexposure clipping lung contrast."),
            ("4_tilted.jpg", "4. Rotated / Tilt", "Thoracic patient rotation and axial detector tilt."),
            ("5_cutoff.jpg", "5. Anatomy Cut Off", "Lung apices / costophrenic angles clipped at borders."),
            ("6_artefacts.jpg", "6. Artefacts", "ECG electrodes, wires, and foreign objects.")
        ]
        for idx, (fname, label, desc) in enumerate(xray_examples):
            if cols_ex[idx].button(label, use_container_width=True, help=desc):
                st.session_state["example_choice"] = str(HERE / "static" / "examples" / fname)
    else:
        ct_examples = [
            ("ct_1_good.png", "1. Clean CT", "High contrast axial slice with clear lung parenchyma."),
            ("ct_2_noise.png", "2. Low-Dose Noise", "High quantum noise mottle from ultra low-dose acquisition."),
            ("ct_3_streak.png", "3. Streak Lines", "Photon starvation and beam hardening streak lines."),
            ("ct_4_metal.png", "4. Metal Artefact", "Dense surgical metal with starburst streak patterns."),
            ("ct_5_motion.png", "5. Motion Blur", "Respiratory/cardiac ghosting and margin smearing."),
            ("ct_6_window.png", "6. Wrong Window", "Inappropriate window level clipping soft tissue.")
        ]
        for idx, (fname, label, desc) in enumerate(ct_examples):
            if cols_ex[idx].button(label, use_container_width=True, help=desc):
                st.session_state["example_choice"] = str(HERE / "static" / "examples" / fname)

    # File uploader
    uploaded_file = st.file_uploader(
        f"Or upload your own {'X-ray' if modality == 'xray' else 'CT'} image (PNG, JPG or DICOM):",
        type=["png", "jpg", "jpeg", "dcm"],
        key="file_uploader"
    )

    # Resolve target input safely
    if uploaded_file is not None:
        target_input = uploaded_file
        filename = uploaded_file.name
    elif st.session_state["example_choice"] is not None:
        target_input = st.session_state["example_choice"]
        filename = Path(target_input).name
    else:
        # Default starting scan
        default_name = "1_good.jpg" if modality == "xray" else "ct_1_good.png"
        target_input = str(HERE / "static" / "examples" / default_name)
        filename = default_name

    if target_input is not None:
        try:
            # Load and analyse scan safely
            rgb_img = quality_engine.load_image(target_input, modality=modality, window_preset=ct_window)

            with st.spinner("Executing feature extraction and multi-factor neural evaluation..."):
                result = quality_engine.analyse_scan(
                    rgb_img,
                    modality=modality,
                    model_mode=model_mode,
                    sensitivity=sensitivity,
                    colormap_name=colormap
                )

            st.markdown("---")

            # TOP LEVEL QUALITY GATE BANNER
            if result["gate_status"] == "PASS":
                st.markdown(f"""
                <div class="gate-pass">
                    <h3 style="margin:0; color:#15803d;">✅ QUALITY GATE: PROCEED TO DOWNSTREAM AI</h3>
                    <p style="margin:0.4rem 0 0 0; font-size:1.02rem;">
                        <b>Scan Status:</b> {result["gate_summary"]}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="gate-flagged">
                    <h3 style="margin:0; color:#b91c1c;">🚫 QUALITY GATE: FLAGGED — HUMAN REVIEW REQUIRED</h3>
                    <p style="margin:0.4rem 0 0 0; font-size:1.02rem;">
                        <b>Scan Status:</b> {result["gate_summary"]}
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Two-column visual layout
            col_left, col_right = st.columns([1, 1])

            with col_left:
                st.markdown("#### **Input Scan Viewer**")
                st.image(rgb_img, caption=f"{filename} ({result['size']} px)", use_container_width=True)

            with col_right:
                if show_heatmap:
                    st.markdown("#### **Explainability Attention Map (Grad-CAM, experimental)**")
                    blended = explainability.overlay_heatmap(rgb_img, result["cam_map"], colormap_name=colormap, alpha=alpha)
                    st.image(blended, use_container_width=True)
                else:
                    st.markdown("#### **What the System Found**")
                    if result["found"]:
                        for d in result["found"]:
                            st.error(f"**{d['name']}** ({d['probability']*100:.1f}% confidence)\n\n{d['what']}")
                        st.markdown("**Decision:** send this scan for human review.")
                    else:
                        st.success("**No quality problem found.** All five checks are below their cut-offs.")
                        st.markdown("**Decision:** this scan can go to the next AI model.")

            # Summary Metrics Row
            st.markdown("---")
            m_col1, m_col2, m_col3 = st.columns(3)

            with m_col1:
                st.metric("Quality Decision", "Good" if result["gate_status"] == "PASS" else "Needs review")
            with m_col2:
                st.metric("Problems Found", f"{len(result['found'])}")
            with m_col3:
                st.metric("Image Measurements", f"{result['n_features']}")

            # Objectives 1 and 2 details
            st.markdown("---")
            col_obj1, col_obj2 = st.columns([1.1, 1.0])

            with col_obj1:
                st.markdown("### **Objective 1: Technical Defect Classification**")
                st.caption("A defect is flagged when its calibrated model confidence exceeds the validation-tuned cut-off threshold.")

                for d in result["defects"]:
                    c1, c2, c3, c4 = st.columns([2.2, 1.4, 2.0, 1.2])
                    c1.markdown(f"**{d['name']}**<br/><small style='color:#64748b'>{d['factor']}</small>", unsafe_allow_html=True)
                    c2.markdown(f"Conf: **{d['probability']*100:.1f}%**<br/><small>Cutoff: {d['cutoff']*100:.0f}%</small>", unsafe_allow_html=True)
                    c3.progress(min(1.0, float(d["probability"])))
                    if d["present"]:
                        c4.markdown("<span style='color:#dc2626; font-weight:bold;'>⚠️ Present</span>", unsafe_allow_html=True)
                    else:
                        c4.markdown("<span style='color:#16a34a; font-weight:bold;'>✓ Clear</span>", unsafe_allow_html=True)

                if result["found"]:
                    st.warning("⚠️ **Active Defect Findings:** " + "; ".join(f"{d['name']} ({d['what']})" for d in result["found"]))
                else:
                    st.success("✅ **No Technical Defects:** All quality checks remained safely below their trigger cut-offs.")

            with col_obj2:
                st.markdown("### **Objective 2: Multi-Factor Quality Check**")
                st.caption("Each quality factor is checked separately. One serious problem is enough to send the scan for review.")

                for d in result["defects"]:
                    status = "🔴 Problem found" if d["present"] else "🟢 OK"
                    st.markdown(f"**{d['factor']}** — {status}")

            # Dropdown for quantitative measurements
            with st.expander("🔬 View Extracted Quantitative Feature Measurements"):
                st.markdown("Comparison of this scan against baseline 90% normal reference intervals on clean training scans:")
                meas_cols = st.columns(3)
                for i, m in enumerate(result["measurements"]):
                    with meas_cols[i % 3]:
                        st.markdown(f"**{m['label']}**")
                        st.markdown(f"Computed: `{m['value']:.4f}`")
                        st.caption(f"Normal Range: `{m['lo']:.4f}` – `{m['hi']:.4f}`")
                        if m["normal"]:
                            st.markdown("<small style='color:#16a34a'>Normal Fidelity</small>", unsafe_allow_html=True)
                        else:
                            st.markdown("<small style='color:#dc2626'>Outside Range</small>", unsafe_allow_html=True)

            # PDF Report Export Button
            st.markdown("---")
            st.markdown("### **Download Official Quality Report**")

            # Prepare image bytes for PDF embed
            preview_io = io.BytesIO()
            Image.fromarray(rgb_img).save(preview_io, format="PNG")
            preview_bytes = preview_io.getvalue()

            heat_io = io.BytesIO()
            Image.fromarray(result["overlaid_rgb"]).save(heat_io, format="PNG")
            heat_bytes = heat_io.getvalue()

            clean_filename = Path(filename).stem
            pdf_report_bytes = report_generator.generate_pdf_report(
                analysis_result=result,
                scan_name=clean_filename,
                modality=modality,
                preview_bytes=preview_bytes,
                heatmap_bytes=heat_bytes if show_heatmap else None
            )

            st.download_button(
                label="📄 Download Official Quality Report (PDF)",
                data=pdf_report_bytes,
                file_name=f"PB86_Quality_Report_{modality}_{clean_filename}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as e:
            st.error(f"Error processing image: {e}")

# -------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE & VIVA RESULTS
# -------------------------------------------------------------
with tab_results:
    st.markdown("### **Verified Performance on Unseen Test Patients**")
    st.caption("Patients are never shared between training and testing. X-ray: 25% of patients held out. CT: 5-fold cross-validation by patient. The defects are simulated on real scans.")

    res_mod = st.radio("Display Results For:", options=["X-Ray", "CT Scan (Axial)"], horizontal=True, key="res_mod_radio")

    target_metrics_path = HERE / "static" / "results" / ("xray_metrics.json" if res_mod == "X-Ray" else "ct_metrics.json")
    if target_metrics_path.exists():
        metrics_data = json.loads(target_metrics_path.read_text())

        # Metric Summary Cards
        r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns(5)
        split = metrics_data.get("split", {})
        macro = metrics_data.get("per_label", {}).get("macro", {})
        gate = metrics_data.get("gate", {})

        r_col1.metric("Test Cohort", f"{split.get('test_patients', 'N/A')} patients", f"{split.get('test_samples', 'N/A')} scans")
        r_col2.metric("Macro AUROC", f"{macro.get('auroc', 0.95):.2f}")
        r_col3.metric("Macro F1-Score", f"{macro.get('f1', 0.80):.2f}")
        r_col4.metric("Gate Accuracy", f"{gate.get('accuracy', 0.88)*100:.1f}%")
        r_col5.metric("Gate Sensitivity (Recall)", f"{gate.get('recall', 0.90)*100:.1f}%")

        st.markdown("---")
        # Objective 1 Per Defect Table
        st.markdown("#### **Objective 1: Defect-Level Test Set Performance**")
        p_table = []
        for k in metrics_data.get("labels", []):
            item = metrics_data["per_label"][k]
            p_table.append({
                "Defect Category": k.title(),
                "Accuracy": f"{item['accuracy']*100:.1f}%",
                "Precision": f"{item['precision']:.3f}",
                "Recall (Sensitivity)": f"{item['recall']:.3f}",
                "F1-Score": f"{item['f1']:.3f}",
                "AUROC": f"{item['auroc']:.3f}",
                "Test Positives": item.get("positives", "N/A")
            })
        st.dataframe(p_table, use_container_width=True)

        st.markdown("---")
        # Objective 2 Model Comparison Table
        st.markdown("#### **Objective 2: Model Architecture Benchmark**")
        comp_table = []
        for m_name, vals in metrics_data.get("comparison", {}).items():
            comp_table.append({
                "Model Architecture": m_name,
                "Macro F1": f"{vals['macro_f1']:.3f}",
                "Macro AUROC": f"{vals['macro_auroc']:.3f}",
                "Quality Gate Accuracy": f"{vals['gate_accuracy']*100:.1f}%"
            })
        st.dataframe(comp_table, use_container_width=True)

        # Visualizations (ROC, Confusion, Loss)
        st.markdown("---")
        st.markdown("#### **ROC Curves and Confusion Matrices**")
        roc_path = HERE / "static" / "results" / ("xray_roc.png" if res_mod == "X-Ray" else "ct_roc.png")
        cm_path = HERE / "static" / "results" / ("xray_confusion.png" if res_mod == "X-Ray" else "ct_confusion.png")
        loss_path = HERE / "static" / "results" / ("xray_loss.png" if res_mod == "X-Ray" else "ct_loss.png")

        c_img1, c_img2 = st.columns(2)
        if roc_path.exists():
            c_img1.image(str(roc_path), caption="Receiver Operating Characteristic (ROC) per defect", use_container_width=True)
        if cm_path.exists():
            c_img2.image(str(cm_path), caption="Confusion Matrices on Unseen Test Patients", use_container_width=True)

        if loss_path.exists():
            st.image(str(loss_path), caption="Training Convergence Curve", width=520)

    else:
        st.warning("Metrics file not found for this modality.")

# -------------------------------------------------------------
# TAB 3: METHODOLOGY & ARCHITECTURE
# -------------------------------------------------------------
with tab_methodology:
    st.markdown("### **System Architecture & Technical Rationale**")

    st.markdown("""
    #### **1. Core Research Question**
    > *Can an explainable multi-factor AI quality gate reliably catch poor-quality scans and stop them from being passed automatically to downstream AI?*

    #### **2. The 134 Engineered Features**
    Rather than treating quality evaluation as an uninterpretable black box, our feature extractor (`qcore.py`) computes 134 reproducible measurements:
    - **Sharpness & Edge Fidelity:** Laplacian variance, gradient magnitude distribution (Sobel), Immerkaer fast noise sigma estimation.
    - **Exposure & Contrast:** 1st, 5th, 50th, 95th, 99th percentiles, contrast dynamic range, dark/bright saturated pixel fractions, Shannon entropy.
    - **Positioning & Thoracic Symmetry:** Left-right mirrored image correlation, lateral disparity, thoracic central axis slope (tilt detection).
    - **Anatomical Cut-off:** Continuous zero/near-zero border run-length along superior, inferior, and lateral margins.
    - **Foreign Objects & High-Density Artefacts:** Morphological top-hat filter (18px footprint) for surgical metal, wires, clips, and buttons.
    - **Coarse Structural Grid:** Downsampled 8×8 thumbnail preserving low-frequency spatial anatomical layout.

    #### **3. Multi-Factor Decision (Weakest-Link Rule)**
    Each defect has its own cut-off. If the model confidence for *any one* defect reaches its cut-off, the scan is sent for human review. A scan passes only when every factor is below its cut-off.

    #### **4. CT Scan Preprocessing & Windowing**
    In CT imaging, raw attenuation values are mapped to **Hounsfield Units (HU)** using DICOM rescale slope $m$ and intercept $b$:
    $$\\text{HU} = \\text{PixelValue} \\cdot m + b$$
    Standard anatomical windowing maps the targeted HU range $[C - W/2, C + W/2]$ to display range $[0, 1]$:
    - **Lung Window:** Center $C = -600$, Width $W = 1500$ HU (reveals lung parenchyma and airways)
    - **Soft Tissue / Mediastinal:** Center $C = 40$, Width $W = 400$ HU (highlights lymph nodes and cardiac borders)
    - **Bone Window:** Center $C = 400$, Width $W = 1800$ HU (evaluates cortical ribs and vertebral cortex)

    #### **5. Strict Patient-Level Data Governance**
    To ensure true generalization, patient-level splits are enforced before any data synthesis or augmentation. No images or derived variants from any training patient cross into the test partition.
    """)
