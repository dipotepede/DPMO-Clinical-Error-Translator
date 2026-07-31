import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ---------------------------------------------------------
# PAGE CONFIGURATION & HEADER
# ---------------------------------------------------------
st.set_page_config(
    page_title="DPMO Clinical Error Translator — DMAIC-GML",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 DPMO Clinical Error Translator")
st.caption("High-Reliability Automated Pathology Diagnostics with Six Sigma Governance")

st.info(
    "🔬 **Methodological Context:**\n\n"
    "In automated microscopic pathology (e.g., parasitic blood smear screening), soft classification probabilities do not satisfy "
    "clinical regulatory compliance. Staining density variations, slide artifacts, and lens drift create severe localized error spikes. "
    "This interactive prototype implements **DMAIC-GML Clinical Governance**: translating soft outputs into **Defects Per Million Opportunities (DPMO)** "
    "and enforcing an automated **Zone C Clinical Governance Gate ($C_{pk} \\ge 1.0$)** built on $I\\text{-}mR$ Shewhart control charts."
)

# ---------------------------------------------------------
# SIDEBAR CONTROLS & STAIN NOISE SIMULATOR
# ---------------------------------------------------------
st.sidebar.header("🕹️ Clinical & Architectural Controls")

st.sidebar.markdown("### 1. Slide Sample & Lab Environment")
lab_profile = st.sidebar.selectbox(
    "Select Lab Sample Profile:",
    [
        "Standard Controlled Lab (Uniform Giemsa Stain)",
        "Rural Lab Drift (Inconsistent Staining & Slide Dust)",
        "Severe Artifact Noise (Over-stained Smear & Lens Blur)"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Zone B Optimization Kernel")
kernel_preset = st.sidebar.radio(
    "Optimization Kernel State:",
    ["Cell 7: Robust Optimal State (Locked)", "Ungoverned High-Jitter State"]
)

if kernel_preset == "Cell 7: Robust Optimal State (Locked)":
    weight_decay = 1e-4
    pooling_type = "Global Average Pooling (GAP) - Locked"
    quant_depth = "8-Bit Integer"
else:
    weight_decay = 1e-5
    pooling_type = "Standard Fully Connected Layer"
    quant_depth = "16-Bit Float"

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Zone C Regulatory Thresholds")
lsl_threshold = st.sidebar.slider("Lower Specification Limit (LSL Confidence)", 0.70, 0.90, 0.80)
target_cpk = st.sidebar.slider("Minimum Required Cpk (3.0σ Gate)", 0.80, 1.67, 1.00)

# ---------------------------------------------------------
# CLINICAL SIMULATION ENGINE
# ---------------------------------------------------------
@st.cache_data
def simulate_clinical_audit(profile, decay, pooling, quant):
    np.random.seed(2026)
    runs = np.arange(1, 31)
    
    # Base confidence score location
    base_confidence = 0.9650 if profile == "Standard Controlled Lab (Uniform Giemsa Stain)" else 0.8850
    
    # Variance based on kernel
    if pooling == "Global Average Pooling (GAP) - Locked" and decay == 1e-4:
        noise_std = 0.0022  # Cell 7 low variance
    else:
        noise_std = 0.0075  # High variance
        
    if profile == "Severe Artifact Noise (Over-stained Smear & Lens Blur)":
        noise_std *= 1.8
        
    confidences = base_confidence + np.random.normal(0, noise_std, 30)
    confidences = np.clip(confidences, 0.50, 0.998)
    
    mr_values = np.abs(np.diff(confidences))
    mr_values = np.insert(mr_values, 0, np.nan)
    
    df = pd.DataFrame({
        "Run": runs,
        "Logit_Confidence": np.round(confidences, 6),
        "Moving_Range_mR": np.round(mr_values, 6)
    })
    return df

audit_df = simulate_clinical_audit(lab_profile, weight_decay, pooling_type, quant_depth)

# Process Capabilities & DPMO
valid_mr = audit_df["Moving_Range_mR"].dropna()
mean_confidence = audit_df["Logit_Confidence"].mean()
avg_mr = valid_mr.mean()

d2 = 1.128
d4 = 3.267
sigma_mr = avg_mr / d2
ucl_i = mean_confidence + 3 * sigma_mr
lcl_i = mean_confidence - 3 * sigma_mr
ucl_mr = d4 * avg_mr

# Process Capability Index (Cpk) Calculation with USL=1.00 and LSL
usl = 1.0000
cpk_upper = (usl - mean_confidence) / (3 * sigma_mr) if sigma_mr > 0 else 0
cpk_lower = (mean_confidence - lsl_threshold) / (3 * sigma_mr) if sigma_mr > 0 else 0
cpk = min(cpk_upper, cpk_lower)

# DPMO Calculation: Defect = Confidence < LSL
defects = audit_df[audit_df["Logit_Confidence"] < lsl_threshold].shape[0]
total_opportunities = 30  # 30 verification opportunities
dpmo = (defects / total_opportunities) * 1_000_000

# Gate Approval
ooc_mr_breaches = audit_df[audit_df["Moving_Range_mR"] > ucl_mr].shape[0]
gate_approved = (cpk >= target_cpk) and (ooc_mr_breaches == 0)

# ---------------------------------------------------------
# DASHBOARD TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Diagnostic Inspection & Gate",
    "📈 Zone C SPC Control Charts",
    "🧮 DPMO & Process Capability Math",
    "🏗️ Clinical DMAIC Blueprint"
])

# ---------------------------------------------------------
# TAB 1: DIAGNOSTIC INSPECTION & GATE
# ---------------------------------------------------------
with tab1:
    st.markdown("### Microscopic Pathology Telemetry")
    
    col_vis, col_status = st.columns([1, 1.2])
    
    with col_vis:
        st.markdown("#### Microscopic Slide Sample")
        st.image(
            "MyProfessional_Pic.jpg",
            caption="Microscopic Diagnostic Tensor (Plasmodium Parasite Field)",
            use_container_width=True
        )
        
    with col_status:
        st.markdown("#### Clinical Governance Gate Status")
        
        if gate_approved:
            st.success(
                f"✅ **CLINICAL GATE CERTIFIED ($C_{{pk}} = {cpk:.2f} \\ge {target_cpk:.2f}$)**\n\n"
                "Diagnostic process operates in statistical control. DPMO error rates comply with professional clinical standards."
            )
        else:
            st.error(
                f"❌ **CLINICAL GATE REJECTED ($C_{{pk}} = {cpk:.2f} < {target_cpk:.2f}$)**\n\n"
                f"Detected Excessive DPMO ({dpmo:,.0f}) or $UCL_{{mR}}$ breaches. Automated clinical reporting locked."
            )
            
        st.divider()
        
        m1, m2 = st.columns(2)
        m1.metric("Process Capability (Cpk)", f"{cpk:.3f}", delta="Capable" if cpk >= target_cpk else "Incapable", delta_color="normal" if cpk >= target_cpk else "inverse")
        m2.metric("Calculated DPMO", f"{dpmo:,.0f}", help="Defects Per Million Opportunities")
        
        g1, g2 = st.columns(2)
        g1.metric("Mean Diagnostic Confidence (X̄)", f"{mean_confidence:.4f}")
        g2.metric("Average Moving Range (mR)", f"{avg_mr:.6f}")

# ---------------------------------------------------------
# TAB 2: SPC CONTROL CHARTS
# ---------------------------------------------------------
with tab2:
    st.markdown("### Individuals & Moving Range (I-mR) Control Charts")
    st.caption("Monitoring 30 independent clinical diagnostic runs to isolate staining artifacts from systematic process drift.")
    
    # Individuals Chart
    fig_i = go.Figure()
    fig_i.add_trace(go.Scatter(x=audit_df["Run"], y=audit_df["Logit_Confidence"], mode='lines+markers', name='Logit Confidence', line=dict(color='#1f77b4', width=2)))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[mean_confidence, mean_confidence], mode='lines', name=f'Mean (X̄ = {mean_confidence:.4f})', line=dict(color='green', dash='dash')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[ucl_i, ucl_i], mode='lines', name=f'UCL ({ucl_i:.4f})', line=dict(color='red', dash='dot')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[lcl_i, lcl_i], mode='lines', name=f'LCL ({lcl_i:.4f})', line=dict(color='red', dash='dot')))
    fig_i.add_trace(go.Scatter(x=[1, 30], y=[lsl_threshold, lsl_threshold], mode='lines', name=f'LSL Floor ({lsl_threshold:.2f})', line=dict(color='orange', dash='solid')))
    
    fig_i.update_layout(title="Individuals (I) Chart — Diagnostic Verification Confidence", xaxis_title="Run Sequence", yaxis_title="Confidence Score", template="plotly_white")
    st.plotly_chart(fig_i, use_container_width=True)
    
    # Moving Range Chart
    fig_mr = go.Figure()
    fig_mr.add_trace(go.Scatter(x=audit_df["Run"], y=audit_df["Moving_Range_mR"], mode='lines+markers', name='Moving Range (mR)', line=dict(color='#ff7f0e', width=2)))
    fig_mr.add_trace(go.Scatter(x=[2, 30], y=[avg_mr, avg_mr], mode='lines', name=f'Avg mR ({avg_mr:.6f})', line=dict(color='green', dash='dash')))
    fig_mr.add_trace(go.Scatter(x=[2, 30], y=[ucl_mr, ucl_mr], mode='lines', name=f'UCL mR ({ucl_mr:.6f})', line=dict(color='red', dash='dot')))
    
    fig_mr.update_layout(title="Moving Range (mR) Chart — Short-Term Staining Jitter Delta", xaxis_title="Run Pair Index", yaxis_title="Absolute Delta (|X_t - X_{t-1}|)", template="plotly_white")
    st.plotly_chart(fig_mr, use_container_width=True)

# ---------------------------------------------------------
# TAB 3: DPMO & PROCESS CAPABILITY MATH
# ---------------------------------------------------------
with tab3:
    st.markdown("### DPMO Error Translation & Process Capability ($C_{pk}$) Formulations")
    
    st.latex(r"\text{DPMO} = \left( \frac{\text{Total Defects (FP + FN)}}{\text{Total Verification Opportunities}} \right) \times 1,000,000")
    st.latex(r"C_{pk} = \min \left( \frac{\text{USL} - \mu}{3\sigma}, \frac{\mu - \text{LSL}}{3\sigma} \right)")
    
    st.markdown(
        "#### Industrial Six Sigma Translation Matrix:\n\n"
        "* **Defect Definition:** Any diagnostic prediction where logit confidence falls below $LSL = 0.80$.\n"
        "* **Opportunity Definition:** Each microscopic field evaluation in a 30-run sequence.\n"
        "* **Sigma Level Threshold:** $C_{pk} \\ge 1.00$ corresponds to a $3.0\\sigma$ minimum baseline, while $C_{pk} \\ge 1.33$ represents a $4.0\\sigma$ capable process."
    )

# ---------------------------------------------------------
# TAB 4: CLINICAL DMAIC BLUEPRINT
# ---------------------------------------------------------
with tab4:
    st.markdown("### Clinical DMAIC Architecture")
    
    diagram_code = (
        "+---------------------------------------------------------------------------------+\n"
        "| DEFINE & MEASURE PHASES                                                         |\n"
        "| [ Microscopic Slide Ingestion ] -> [ MobileNetV2 GAP ] -> [ Compute DPMO & Cpk ]|\n"
        "+---------------------------------------------------------------------------------+\n"
        "                                       |\n"
        "                                       v\n"
        "+---------------------------------------------------------------------------------+\n"
        "| ANALYZE & IMPROVE PHASES (2^3 FACTORIAL DOE)                                    |\n"
        "| Isolate Variance Reducers: [ GAP Constraint ] + [ L2 Weight Decay (1e-4) ]      |\n"
        "| Result: Locks latent feature vector against stain & lens calibration drift       |\n"
        "+---------------------------------------------------------------------------------+\n"
        "                                       |\n"
        "                                       v\n"
        "+---------------------------------------------------------------------------------+\n"
        "| CONTROL PHASE (ZONE C CLINICAL GOVERNANCE GATE)                                 |\n"
        "| Audit: Track 30-Run i-mR Charts & Calculate Rolling Cpk                         |\n"
        "|                                                                                 |\n"
        "| IF Cpk >= 1.00 AND OOC == 0: ===> [ CLINICAL GATE CERTIFIED -> REPORT RESULT ] |\n"
        "| ELSE:                         ===> [ GATE REJECTED -> LOCK AUTOMATED REPORT ]   |\n"
        "+---------------------------------------------------------------------------------+"
    )
    st.code(diagram_code, language="text")

st.divider()
st.caption("DPMO Clinical Error Translator | Designed by Oladipupo Akin-Tepede (Ph.D. Candidate, LSSBB)")
