# PB86: AI-Based Multiple Image Quality Assessment (X-ray and CT scan)

An AI "quality gate" that checks whether a scan is good enough before it goes to another AI model. It names the problem and decides **Good** or **Needs review**.

B.Tech final-year project in Computer Science.

> This is a student prototype. It checks image quality only and must not be used for diagnosis.

## What it checks
| X-ray | CT scan |
|---|---|
| Blur | Too much noise |
| Poor exposure / contrast | Streak lines |
| Rotated / tilted | Metal artefact |
| Anatomy cut off | Motion blur |
| Artefacts (leads, buttons) | Wrong window setting |

## Run it
You need Python 3.9 or newer.

- **Windows:** double-click `run_app.bat`
- **Mac / Linux:** run `bash run_app_mac_linux.sh`

The app opens at http://localhost:8501

## Results (patients the models never saw)
| MLP model | Average F1 | AUROC | Gate accuracy | Bad scans caught | Good scans passed |
|---|---|---|---|---|---|
| X-ray | 0.90 | 0.98 | 93% | 95% | 85% |
| CT | 0.87 | 0.97 | 91% | 96% | 75% |

- **X-ray:** 1,075 images from 712 patients (3 public sources). 178 patients were held out for testing.
- **CT:** 63 slices from 25 patients, tested with 5-fold cross-validation by patient. The CT model in the app is trained on all 25.

## Limitations
- The defects are simulated on real scans. Real rejected scans may give lower results.
- CT data is small, and metal artefacts are the weakest check (F1 0.65).
- ResNet-18 and Grad-CAM are still in progress, so the heatmap is off.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `qcore.py` | Calculates the 134 image measurements |
| `quality_engine.py` | Runs the model and the quality gate |
| `report_generator.py` | Creates the PDF report |
| `resnet18_model.py`, `explainability.py` | ResNet-18 and Grad-CAM (in progress) |
| `model/` | Trained MLP weights |
| `static/` | Example scans and result charts |
| `training/` | Code that adds the defects and trains the models |

## Datasets
- COVID-19 image collection: https://github.com/ieee8023/covid-chestxray-dataset
- Actualmed COVID X-ray dataset: https://github.com/agchung/Actualmed-COVID-chestxray-dataset
- Figure 1 COVID X-ray dataset: https://github.com/agchung/Figure1-COVID-chestxray-dataset
