# Methodology

## Overview

This project models the probability of viticultural suitability across France using a **supervised machine learning approach** trained on known vineyard locations and projected onto future climate scenarios.

---

## Data sources

### WorldClim v2.1 (Baseline climate)
- **Resolution**: 30 arc-seconds (~1 km at mid-latitudes)
- **Period**: 1970–2000 averages
- **Variables used**:
  | Code | Description | Viticultural relevance |
  |------|-------------|----------------------|
  | BIO1 | Annual Mean Temperature | Core suitability threshold (13–21 °C optimal) |
  | BIO5 | Max Temperature of Warmest Month | Heat stress above 38 °C |
  | BIO12 | Annual Precipitation | Water availability (500–800 mm optimal) |
  | BIO15 | Precipitation Seasonality (CV) | Drought timing risk |

### WorldClim CMIP6 Projections
- **Model**: IPSL-CM6A-LR (Institut Pierre-Simon Laplace, reliable over Europe)
- **Scenarios**:
  - `SSP3-7.0` — "Middle of the road" / moderate emissions → ~+3 °C by 2100
  - `SSP5-8.5` — High fossil fuel pathway → ~+5 °C by 2100
- **Period**: 2081–2100

### NASA SRTM Elevation
- **Resolution**: ~90 m (SRTM3), resampled to 1 km
- **Variables derived**:
  - Elevation (m) — frost risk, temperature inversion zones
  - Slope (°) — drainage, cold air drainage, sun exposure
  - Aspect (°) — south-facing slopes preferred in cooler climates

### ISRIC SoilGrids (v2.0)
- **Resolution**: 250 m, resampled to 1 km
- **Depth**: 0–5 cm topsoil
- **Variables**:
  - `phh2o` — Soil pH (optimal 5.5–7.0 for Vitis vinifera)
  - `clay` — Clay content (g/kg) — drainage proxy
  - `soc` — Soil organic carbon — soil health proxy

### Training Labels
- **OpenStreetMap Overpass API**: `landuse=vineyard` polygons → centroids
- **GBIF**: *Vitis vinifera* occurrences, France, hasCoordinate=true
- Merged, deduplicated at 500 m resolution

---

## Feature Engineering

### Growing Degree Days (GDD)
Approximated from BIO1 (annual mean temperature):
```
GDD ≈ max(0, T_mean - 10) × 200
```
Where 200 is a proxy for the growing season length in days (April–October). For a fully rigorous GDD calculation, monthly Tmin/Tmax data would be needed.

### Frost-Free Days
Approximated via a sigmoid function of BIO1:
```
frost_free ≈ 365 / (1 + exp(-BIO1 / 8))
```
This captures the non-linear relationship between mean temperature and frost frequency.

---

## Pseudo-Absence Sampling

Known absence data for viticulture does not exist (no farmer says "I definitely tried and failed here"). We generate **pseudo-absences** using a spatial random approach:
- Points are sampled randomly within France's bounding box
- Points within 5 km of any known vineyard are excluded
- 3× as many absences as presences are generated (ratio 1:3)

This follows best practice for species distribution modelling (SDM), from which viticultural suitability modelling inherits many methods.

---

## Machine Learning

### Baseline model: Logistic Regression
Linear boundary in feature space. Provides an interpretable benchmark and tests whether linear relationships are sufficient.

### Main model: Gradient Boosting Classifier
- `sklearn.ensemble.GradientBoostingClassifier`
- n_estimators=300, max_depth=4, learning_rate=0.05
- Captures non-linear threshold effects (e.g., suitability collapses sharply above 38 °C)

### Class Imbalance
Handled with **SMOTE** (Synthetic Minority Over-sampling Technique) before training, since presence points are sparse relative to France's total area.

### Spatial Block Cross-Validation
Standard k-fold CV is inappropriate for spatial data — nearby points share similar climate and soil values, causing **spatial autocorrelation leakage** (optimistically biased AUC). We divide France into a spatial grid and hold out entire blocks as test folds, measuring generalisation to new geographic areas.

---

## Scenario Projection

For SSP3-7.0 and SSP5-8.5:
1. If WorldClim CMIP6 rasters are available: BIO variables are replaced directly with projected values; soil and terrain remain fixed (they do not change significantly over 80 years).
2. If CMIP6 data is unavailable: temperature bands (BIO1, BIO5) receive a simple offset (+3 °C or +5 °C). GDD and frost-free days are adjusted proportionally.

---

## Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| GDD approximated from BIO1 | Moderate | Use monthly climate data for higher accuracy |
| Pseudo-absence sampling | Could introduce bias | Spatial exclusion zone reduces false absences |
| Single CMIP6 model (IPSL-CM6A-LR) | Model uncertainty not captured | Consider ensemble of 3–5 models for publication |
| Irrigation ignored | Dry regions underestimated | Add actual irrigation extent mask |
| Soil data at 250 m → 1 km | Loses local variation | Use 250 m stack if compute allows |
| OSM vineyard coverage varies | Sparser in some regions | Combine with IGN (France) vineyard cadastre |
| Logistic Regression as "baseline" | Linear model too simplistic | Serves as lower-bound comparison |

---

## References

- Hijmans, R.J. et al. (2005). Very high resolution interpolated climate surfaces for global land areas. *International Journal of Climatology*, 25, 1965–1978.
- Fick, S.E. & Hijmans, R.J. (2017). WorldClim 2: new 1-km spatial resolution climate surfaces. *International Journal of Climatology*, 37(12), 4302–4315.
- Poggio, L. et al. (2021). SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty. *SOIL*, 7, 217–240.
- Thuiller, W. et al. (2005). Climate change threats to plant diversity in Europe. *PNAS*, 102(23), 8245–8250.
- Elith, J. & Leathwick, J.R. (2009). Species Distribution Models: Ecological Explanation and Prediction Across Space and Time. *Annual Review of Ecology, Evolution, and Systematics*, 40, 677–697.
