# 🍇 Viticultural Suitability Modelling for France
### Climate Change Scenarios +3 °C and +5 °C by 2100

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data: WorldClim](https://img.shields.io/badge/Climate-WorldClim%20CMIP6-orange.svg)](https://worldclim.org)

> A reproducible, open-source pipeline that predicts **where grapevines could be grown in France** under current and future warming scenarios, using free geospatial datasets and scikit-learn.

---

## 🗺️ What this project does

1. Downloads open-source climate, soil, and elevation data clipped to France
2. Collects known vineyard locations (OpenStreetMap / GBIF) as training labels
3. Engineers viticultural features: growing degree days, frost-free period, soil pH, drainage
4. Trains a **Gradient Boosting Classifier** (scikit-learn) to predict suitability
5. Projects suitability onto **3 climate scenarios**: Baseline, SSP3-7.0 (+3 °C), SSP5-8.5 (+5 °C) by 2100
6. Produces **GeoTIFF raster maps** and an **interactive Folium HTML map**

---

## 📁 Project structure

```
france-viticulture/
├── data/
│   ├── raw/              # Downloaded rasters (not versioned — see .gitignore)
│   └── processed/        # Clipped, resampled layers
├── src/
│   ├── 01_download_data.py       # Download all rasters
│   ├── 02_feature_engineering.py # Clip, resample, derive features
│   ├── 03_collect_labels.py      # Get vineyard presence/absence points
│   ├── 04_train_model.py         # Train + evaluate the classifier
│   ├── 05_predict_scenarios.py   # Predict under 3 scenarios
│   └── 06_visualise.py           # Generate maps and figures
├── notebooks/
│   └── France_Viticulture_Full_Pipeline.ipynb  # End-to-end notebook
├── outputs/
│   ├── maps/             # GeoTIFF suitability rasters
│   ├── figures/          # Feature importance, AUC curves
│   └── reports/          # Interactive HTML map
├── docs/
│   └── methodology.md    # Detailed methodology notes
├── requirements.txt
└── README.md
```

---

## ⚡ Quick start

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/france-viticulture.git
cd france-viticulture
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python src/01_download_data.py        # ~15 min, ~2 GB download
python src/02_feature_engineering.py  # ~5 min
python src/03_collect_labels.py       # ~2 min
python src/04_train_model.py          # ~3 min
python src/05_predict_scenarios.py    # ~5 min
python src/06_visualise.py            # ~2 min
```

Or run everything in the Jupyter notebook:

```bash
jupyter notebook notebooks/France_Viticulture_Full_Pipeline.ipynb
```

---

## 📊 Data sources

| Layer | Source | Resolution | Variables |
|---|---|---|---|
| Climate baseline + scenarios | [WorldClim v2.1 / CMIP6](https://worldclim.org/data/cmip6_30s.html) | ~1 km | BIO1, BIO5, BIO12, BIO15 |
| Elevation | [NASA SRTM](https://www2.jpl.nasa.gov/srtm/) via `elevation` library | 30 m | DEM → slope, aspect |
| Soil | [ISRIC SoilGrids](https://soilgrids.org) | 250 m | pH, clay %, drainage class |
| Vineyard labels | [OpenStreetMap](https://overpass-turbo.eu) + [GBIF](https://gbif.org) | Point | Presence/absence |

All data is **open and freely available** — no API keys required.

---

## 🤖 Model summary

| Component | Choice | Rationale |
|---|---|---|
| Algorithm | `GradientBoostingClassifier` (sklearn) | Handles non-linear thresholds; grape suitability is not linear |
| Baseline | `LogisticRegression` | Comparison benchmark as requested |
| CV strategy | Spatial block cross-validation | Prevents spatial autocorrelation leakage |
| Evaluation | AUC-ROC, PR-AUC, confusion matrix | Imbalanced labels (rare presences) |

### Key features

- `bio1` — Annual mean temperature
- `bio5` — Max temperature of warmest month
- `bio12` — Annual precipitation
- `gdd` — Growing degree days (base 10 °C, Apr–Oct)
- `frost_free_days` — Days above 0 °C per year
- `soil_ph` — Topsoil pH (0–20 cm)
- `clay_pct` — Clay percentage
- `slope_deg` — Terrain slope in degrees
- `elevation_m` — Elevation from SRTM

---

## 🌡️ Climate scenarios

| Scenario | SSP | ~ΔT by 2100 | Description |
|---|---|---|---|
| Baseline | — | 0 °C | WorldClim historical (2000–2020) |
| Moderate warming | SSP3-7.0 | +3 °C | "Middle of the road" pathway |
| Severe warming | SSP5-8.5 | +5 °C | High fossil fuel use |

---

## 📸 Outputs

- `outputs/maps/suitability_baseline.tif` — Current suitability raster
- `outputs/maps/suitability_ssp370.tif` — +3 °C scenario
- `outputs/maps/suitability_ssp585.tif` — +5 °C scenario
- `outputs/reports/interactive_map.html` — Interactive Folium map with layer toggles
- `outputs/figures/feature_importance.png` — Top predictors
- `outputs/figures/auc_roc_curve.png` — Model performance

---

## 🧭 Methodology

See [docs/methodology.md](docs/methodology.md) for full details on:
- Spatial block cross-validation rationale
- Pseudo-absence sampling strategy
- WorldClim CMIP6 variable derivation
- Known limitations

---

## 📄 License

MIT — free to use, adapt, and publish with attribution.
