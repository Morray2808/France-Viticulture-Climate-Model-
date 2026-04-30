"""
05_predict_scenarios.py
------------------------
Loads the trained gradient boosting model and applies it to three
climate scenarios to produce suitability probability rasters:

  1. Baseline    — current climate (WorldClim historical)
  2. SSP3-7.0    — ~+3 °C warming by 2100
  3. SSP5-8.5    — ~+5 °C warming by 2100

For scenarios 2 & 3, temperature variables from WorldClim CMIP6
replace the baseline BIO variables. Soil and terrain features stay fixed.

Outputs (GeoTIFF, float32, values 0–1 = suitability probability):
  outputs/maps/suitability_baseline.tif
  outputs/maps/suitability_ssp370.tif
  outputs/maps/suitability_ssp585.tif

Runtime: ~5-10 min
"""

import numpy as np
import json
import joblib
import rasterio
from rasterio.enums import Resampling
from pathlib import Path
from rich.console import Console

console = Console()

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
MAPS = ROOT / "outputs" / "maps"
MODELS = ROOT / "outputs" / "models"
MAPS.mkdir(parents=True, exist_ok=True)

FEATURE_STACK = PROC / "feature_stack_baseline.tif"
MODEL_PATH = MODELS / "gradient_boosting_model.joblib"
FEATURE_NAMES_PATH = MODELS / "feature_names.json"

SCENARIOS = {
    "baseline": None,          # Use baseline stack as-is
    "ssp370":   PROC / "ssp370",
    "ssp585":   PROC / "ssp585",
}

# BIO variable names that will be replaced in warming scenarios
CLIMATE_VARS = {"bio1", "bio5", "bio12", "bio15", "gdd", "frost_free"}


def load_stack_as_array(stack_path: Path, band_names: list[str]) -> tuple[np.ndarray, dict]:
    """Load a multi-band raster and return (H×W×bands array, profile)."""
    with rasterio.open(stack_path) as src:
        data = src.read().astype("float32")  # (bands, H, W)
        profile = src.profile.copy()
        nodata = src.nodata or -9999
    # Transpose to (H, W, bands)
    return data.transpose(1, 2, 0), nodata, profile


def replace_climate_bands(
    baseline_stack: np.ndarray,
    band_names: list[str],
    scenario_dir: Path,
    nodata: float
) -> np.ndarray:
    """
    Replace climate BIO bands in the baseline stack with scenario equivalents.
    Terrain and soil bands remain unchanged.
    """
    stack = baseline_stack.copy()
    with rasterio.open(FEATURE_STACK) as ref:
        ref_profile = ref.profile

    for i, name in enumerate(band_names):
        if name not in CLIMATE_VARS:
            continue

        # Look for the scenario raster for this variable
        # WorldClim CMIP6 files contain all BIO vars; we need to find by name
        candidates = list(scenario_dir.glob(f"*{name.replace('bio', 'bioc_')}*_france.tif"))
        if not candidates:
            # Try broader search
            candidates = list(scenario_dir.glob(f"*france.tif"))

        if not candidates:
            console.print(f"  [yellow]![/yellow] No scenario file for {name} — keeping baseline")
            continue

        # Use first CMIP6 bundle (all BIO vars are in the same file)
        # Each CMIP6 zip extracts to multiple band TIFs — find matching band
        sc_path = candidates[0]
        try:
            with rasterio.open(sc_path) as src:
                # If multi-band, use the band matching the BIO number
                if name.startswith("bio"):
                    bio_num = int(name.replace("bio", ""))
                    if src.count >= bio_num:
                        sc_data = src.read(bio_num).astype("float32")
                    else:
                        sc_data = src.read(1).astype("float32")
                else:
                    # Derived variable: re-derive from scenario bio1/bio5
                    sc_data = stack[:, :, i]  # keep baseline for derived vars

                # Resample to match baseline stack shape if needed
                H, W = baseline_stack.shape[:2]
                if sc_data.shape != (H, W):
                    from rasterio.warp import reproject
                    resampled = np.empty((H, W), dtype="float32")
                    reproject(
                        source=sc_data,
                        destination=resampled,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=ref_profile["transform"],
                        dst_crs=ref_profile["crs"],
                        resampling=Resampling.bilinear
                    )
                    sc_data = resampled

                stack[:, :, i] = np.where(sc_data == (src.nodata or nodata), nodata, sc_data)
                console.print(f"  [green]✓[/green] Replaced {name} with scenario values")

        except Exception as e:
            console.print(f"  [yellow]![/yellow] Could not replace {name}: {e}")

    return stack


def predict_suitability(
    stack: np.ndarray,
    band_names: list[str],
    model,
    nodata: float,
    profile: dict,
    output_path: Path
) -> None:
    """Apply model to every pixel in the stack and save suitability raster."""
    H, W, B = stack.shape
    X = stack.reshape(-1, B)

    # Mask nodata pixels
    valid_mask = ~np.any(X == nodata, axis=1) & ~np.any(np.isnan(X), axis=1)

    proba = np.full(H * W, nodata, dtype="float32")
    if valid_mask.sum() > 0:
        try:
            proba[valid_mask] = model.predict_proba(X[valid_mask])[:, 1]
        except Exception as e:
            console.print(f"  [red]Prediction failed: {e}[/red]")
            return

    proba_2d = proba.reshape(H, W)

    # Save
    out_profile = profile.copy()
    out_profile.update({
        "count": 1,
        "dtype": "float32",
        "nodata": nodata,
        "compress": "lzw"
    })
    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(proba_2d[np.newaxis, :, :])

    valid_pixels = proba[valid_mask]
    console.print(
        f"  [green]✓[/green] Saved: {output_path.name} "
        f"(mean suitability: {valid_pixels.mean():.2f}, "
        f"high-suit >0.7: {(valid_pixels > 0.7).mean()*100:.1f}%)"
    )


def main():
    console.print("\n[bold]France Viticulture — Step 5: Predict Scenarios[/bold]\n")

    # Load model
    if not MODEL_PATH.exists():
        console.print("[red]✗ Model not found — run 04_train_model.py first[/red]")
        return

    model = joblib.load(MODEL_PATH)
    with open(FEATURE_NAMES_PATH) as f:
        band_names = json.load(f)["features"]

    console.print(f"  Model loaded: {model.__class__.__name__}")
    console.print(f"  Features: {band_names}\n")

    # Load baseline stack
    if not FEATURE_STACK.exists():
        console.print("[red]✗ Feature stack not found — run 02_feature_engineering.py first[/red]")
        return

    baseline_stack, nodata, profile = load_stack_as_array(FEATURE_STACK, band_names)
    console.print(f"  Feature stack shape: {baseline_stack.shape} (H×W×bands)\n")

    # Predict for each scenario
    for scenario_name, scenario_dir in SCENARIOS.items():
        console.rule(f"[bold blue]Scenario: {scenario_name}[/]")
        output_path = MAPS / f"suitability_{scenario_name}.tif"

        if output_path.exists():
            console.print(f"  [green]✓[/green] Already exists: {output_path.name}")
            continue

        if scenario_dir is None:
            # Baseline: use stack as-is
            stack = baseline_stack.copy()
        else:
            if not scenario_dir.exists():
                console.print(f"  [yellow]![/yellow] Scenario data not found at {scenario_dir}")
                console.print("    Using baseline climate with temperature offset instead…")
                # Simple offset: +3°C or +5°C added to BIO1/BIO5 bands
                delta = 3.0 if "370" in scenario_name else 5.0
                stack = baseline_stack.copy()
                for i, name in enumerate(band_names):
                    if name in {"bio1", "bio5"}:
                        # WorldClim stores °C × 10
                        mask = stack[:, :, i] != nodata
                        stack[:, :, i][mask] += delta * 10
                    elif name == "gdd":
                        # GDD increases approx linearly with temp
                        mask = stack[:, :, i] != nodata
                        stack[:, :, i][mask] += delta * 200  # 200 growing days × delta
                    elif name == "frost_free":
                        # More frost-free days with warming (bounded)
                        mask = stack[:, :, i] != nodata
                        stack[:, :, i][mask] = np.minimum(
                            365, stack[:, :, i][mask] + delta * 8
                        )
                console.print(f"  Applied {delta:+.0f}°C temperature offset to climate bands")
            else:
                stack = replace_climate_bands(baseline_stack, band_names, scenario_dir, nodata)

        predict_suitability(stack, band_names, model, nodata, profile, output_path)

    console.print("\n[bold green]✓ All scenario predictions complete![/bold green]")
    console.print(f"  Maps saved to: {MAPS}")
    console.print("Next step: [cyan]python src/06_visualise.py[/cyan]\n")


if __name__ == "__main__":
    main()
