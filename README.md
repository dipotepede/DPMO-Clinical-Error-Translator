# DPMO-Clinical-Error-Translator

An interactive medical AI prototype demonstrating Defect Per Million Opportunities (DPMO) error translation and process capability ($C_{pk}$) governance for automated microscopic pathology. Built on MobileNetV2 with Global Average Pooling (GAP), it uses Shewhart $I\text{-}mR$ control charts to lock clinical reporting if stain drift or optical noise drives capability below $C_{pk} < 1.0$.

🚀 **Live Interactive Prototype:** [https://dpmo-clinical-error-translator.streamlit.app/](https://dpmo-clinical-error-translator.streamlit.app/)

---

## Key Features

* **Clinical DPMO Translation Engine:** Converts deep learning softmax probability variances into Six Sigma Defect Per Million Opportunities (DPMO) metrics for clinical pathology governance.
* **Automated Safety Interlock ($C_{pk} < 1.0$):** Features an automated fail-safe that locks clinical report generation whenever optical noise or histological stain drift reduces process capability below $C_{pk} = 1.0$.
* **Shewhart $I\text{-}mR$ Statistical Process Control:** Tracks individual optical density metrics ($I$) and moving ranges ($mR$) in real time to isolate non-random variation in microscopic scanning workflows.
* **Architectural Integrity (GAP Enforcement):** Utilizes MobileNetV2 with Global Average Pooling (GAP) layers to eliminate fully connected parameter redundancy and maintain spatial representation integrity.
* **Real-Time Quality Diagnostics:** Interactive Streamlit dashboard providing dynamic capability histograms, control bounds ($\text{UCL}/\text{LCL}$), and instant DPMO error rates.

---

## Tech Stack & Architecture

* **Core Engine & Deep Learning:** Python, PyTorch (MobileNetV2 with GAP Architecture).
* **Quality & Capability Analytics:** NumPy, pandas, Minitab-aligned $I\text{-}mR$ Control Logic & $C_{pk}/\text{DPMO}$ Calculations.
* **Visualization & Interface:** Streamlit, Plotly / Matplotlib.
* **Deployment:** Streamlit Community Cloud (CI/CD auto-deploy).

---

## Getting Started (Local Development)

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/your-username/DPMO-Clinical-Error-Translator.git](https://github.com/your-username/DPMO-Clinical-Error-Translator.git)
   cd DPMO-Clinical-Error-Translator
