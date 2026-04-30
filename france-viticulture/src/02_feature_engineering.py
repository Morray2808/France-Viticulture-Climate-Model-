"""
02_feature_engineering.py
--------------------------
Clips all raw rasters to the France bounding box, resamples to a common
1 km grid, and derives viticultural features:
  - Growing Degree Days (GDD, base 10 °C)
  - Frost-free days proxy
  - Slope and aspect from SRTM DEM
  - Soil pH rescaled, clay %

Saves processed rasters to data/processed/ and a merged feature stack
as a numpy array + metadata dict for downstream modelling.

Runtime: ~5-10 min
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, calculate_default_transform
from rasterio.mask import mask as rio_mask
import geopandas as gpd
import json
from pathlib import Path
from rich.console import Console
from scipy.ndimage import uniform_filter

console = Console()

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# Target CRS and resolution
TARGET_CRS = "EPSG:4326"
TARGET_RES = 0.00833  # ~1 km at mid-latitudes (WorldClim 30s native res)

# France bounding box
FRANCE_BBOX = (-5.5, 41.0, 10.0, 51.5)


# ── Utility functions ───────────────────────────────────────────────────────

def france_geometry():
    """Return France mainland geometry from Natural Earth data via geopandas."""
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    france = world[world["name"] == "France"].to_crs(TARGET_CRS)
    return france.geometry.values[0], france.__geo_interface__


def clip_and_resample(src_path: Path, dest_path: Path, nodata: float = -9999) -> dict:
    """Clip a raster to France bbox and resample to TARGET_RES. Returns profile."""
    if dest_path.exists():
        console.print(f"  [green]✓[/green] Already processed: {dest_path.name}")
        with rasterio.open(dest_path) as r:
            return r.profile

    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, TARGET_CRS,
            src.width, src.height,
            left=FRANCE_BBOX[0], bottom=FRANCE_BBOX[1],
            right=FRANCE_BBOX[2], top=FRANCE_BBOX[3],
            resolution=TARGET_RES
        )
        profile = src.profile.copy()
        profile.update({
            "crs": TARGET_CRS,
            "transform": transform,
            "width": width,
            "height": height,
            "nodata": nodata,
            "dtype": "float32",
            "compress": "lzw"
        })
        data = np.empty((src.count, height, width), dtype="float32")
        reproject(
            source=rasterio.band(src, 1),
            destination=data[0],
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            resampling=Resampling.bilinear
        )

    with rasterio.open(dest_path, "w", **profile) as dst:
        dst.write(data)

    console.print(f"  [green]✓[/green] Clipped & resampled → {dest_path.name} ({width}×{height}px)")
    return profile


def derive_slope_aspect(dem_path: Path, slope_path: Path, aspect_path: Path) -> None:
    """Compute slope (degrees) and aspect from a DEM using finite differences."""
    if slope_path.exists() and aspect_path.exists():
        console.print("  [green]✓[/green] Slope and aspect already derived")
        return

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype("float32")
        profile = src.profile.copy()
        res_m = 1000  # approximate 1 km pixel size

    dem[dem == profile.get("nodata", -9999)] = np.nan

    # Sobel-like gradients
    dz_dx = np.gradient(dem, axis=1) / res_m
    dz_dy = np.gradient(dem, axis=0) / res_m

    slope = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    aspect = np.degrees(np.arctan2(-dz_dy, dz_dx)) % 360

    profile.update({"dtype": "float32", "nodata": -9999})
    for arr, path in [(slope, slope_path), (aspect, aspect_path)]:
        arr = np.where(np.isnan(arr), -9999, arr).astype("float32")
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(arr[np.newaxis, :, :])

    console.print("  [green]✓[/green] Slope and aspect derived from DEM")


def derive_gdd(bio1_path: Path, gdd_path: Path, base_temp: float = 10.0) -> None:
    """
    Approximate Growing Degree Days from BIO1 (annual mean temp in °C × 10).
    GDD ≈ max(0, T_mean - T_base) × 200 days (growing season length proxy)
    For a proper calculation you'd need monthly Tmin/Tmax; this is a good proxy.
    """
    if gdd_path.exists():
        console.print("  [green]✓[/green] GDD already derived")
        return

    with rasterio.open(bio1_path) as src:
        bio1 = src.read(1).astype("float32")
        profile = src.profile.copy()

    bio1_c = bio1 / 10.0  # WorldClim stores °C × 10
    gdd = np.maximum(0, bio1_c - base_temp) * 200  # × growing season days

    gdd = np.where(bio1 == profile.get("nodata", -9999), -9999, gdd).astype("float32")
    profile.update({"nodata": -9999})

    with rasterio.open(gdd_path, "w", **profile) as dst:
        dst.write(gdd[np.newaxis, :, :])

    console.print("  [green]✓[/green] GDD derived from BIO1")


def derive_frost_free(bio1_path: Path, bio5_path: Path, ff_path: Path) -> None:
    """
    Proxy for frost-free days using BIO1 and BIO5.
    Grapes need ~200+ frost-free days. Approximation from temperature seasonality.
    """
    if ff_path.exists():
        console.print("  [green]✓[/green] Frost-free days already derived")
        return

    with rasterio.open(bio1_path) as src:
        bio1 = src.read(1).astype("float32") / 10.0
        profile = src.profile.copy()
        nodata = profile.get("nodata", -9999)

    with rasterio.open(bio5_path) as src:
        bio5 = src.read(1).astype("float32") / 10.0

    # Heuristic: frost-free ≈ 365 × sigmoid(bio1 / 8)
    frost_free = 365.0 / (1.0 + np.exp(-bio1 / 8.0))
    frost_free = np.where(bio1 == nodata / 10.0, nodata, frost_free).astype("float32")

    with rasterio.open(ff_path, "w", **profile) as dst:
        dst.write(frost_free[np.newaxis, :, :])

    console.print("  [green]✓[/green] Frost-free days proxy derived")


def stack_features(feature_paths: dict, output_path: Path) -> None:
    """Stack all feature rasters into a single multi-band GeoTIFF."""
    if output_path.exists():
        console.print(f"  [green]✓[/green] Feature stack already exists")
        return

    arrays = []
    profile = None
    band_names = []

    for name, path in feature_paths.items():
        if not path.exists():
            console.print(f"  [yellow]![/yellow] Missing layer: {name} ({path.name}) — skipping")
            continue
        with rasterio.open(path) as src:
            arrays.append(src.read(1).astype("float32"))
            band_names.append(name)
            if profile is None:
                profile = src.profile.copy()

    if not arrays:
        console.print("[red]✗ No feature layers found. Run earlier steps first.[/red]")
        return

    profile.update({"count": len(arrays), "dtype": "float32"})

    with rasterio.open(output_path, "w", **profile) as dst:
        for i, (arr, name) in enumerate(zip(arrays, band_names), 1):
            dst.write(arr, i)
            dst.update_tags(i, name=name)

    # Save band name index
    meta_path = output_path.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump({"bands": band_names, "nodata": profile.get("nodata", -9999)}, f, indent=2)

    console.print(f"  [green]✓[/green] Feature stack: {len(arrays)} bands → {output_path.name}")


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    console.print("\n[bold]France Viticulture — Step 2: Feature Engineering[/bold]\n")

    # 1. Clip WorldClim baseline variables
    console.rule("[bold blue]WorldClim Baseline[/]")
    baseline_out = PROC / "baseline"
    baseline_out.mkdir(exist_ok=True)

    bio_vars = ["bio1", "bio5", "bio12", "bio15"]
    clipped_bio = {}

    for var in bio_vars:
        src = RAW / "worldclim_baseline" / f"{var}.tif"
        dst = baseline_out / f"{var}_france.tif"
        if src.exists():
            clip_and_resample(src, dst)
            clipped_bio[var] = dst
        else:
            console.print(f"  [yellow]![/yellow] Missing: {src.name} — run 01_download_data.py first")

    # 2. Derive GDD and frost-free days
    console.rule("[bold blue]Derived Climate Features[/]")
    if "bio1" in clipped_bio:
        derive_gdd(clipped_bio["bio1"], baseline_out / "gdd_france.tif")
        derive_frost_free(
            clipped_bio.get("bio1"), clipped_bio.get("bio5"),
            baseline_out / "frost_free_france.tif"
        )

    # 3. Process SRTM elevation
    console.rule("[bold blue]Elevation & Terrain[/]")
    srtm_raw = RAW / "srtm" / "france_dem.tif"
    srtm_proc = PROC / "srtm_france_1km.tif"
    slope_path = PROC / "slope_france.tif"
    aspect_path = PROC / "aspect_france.tif"

    if srtm_raw.exists():
        clip_and_resample(srtm_raw, srtm_proc)
        derive_slope_aspect(srtm_proc, slope_path, aspect_path)
    else:
        console.print(f"  [yellow]![/yellow] SRTM not found — run 01_download_data.py")

    # 4. Process SoilGrids
    console.rule("[bold blue]Soil Properties[/]")
    soil_out = PROC / "soil"
    soil_out.mkdir(exist_ok=True)

    soil_vars = ["phh2o_0-5cm", "clay_0-5cm", "soc_0-5cm"]
    clipped_soil = {}
    for sv in soil_vars:
        src = RAW / "soilgrids" / f"{sv}.tif"
        dst = soil_out / f"{sv}_france.tif"
        if src.exists():
            clip_and_resample(src, dst)
            clipped_soil[sv] = dst
        else:
            console.print(f"  [yellow]![/yellow] Missing: {sv} — run 01_download_data.py")

    # 5. Process CMIP6 scenarios
    for scenario in ["ssp370", "ssp585"]:
        console.rule(f"[bold blue]WorldClim CMIP6 — {scenario}[/]")
        sc_out = PROC / scenario
        sc_out.mkdir(exist_ok=True)
        sc_raw = RAW / f"worldclim_{scenario}"
        if sc_raw.exists():
            for f in sc_raw.glob("*.tif"):
                clip_and_resample(f, sc_out / f"{f.stem}_france.tif")
        else:
            console.print(f"  [yellow]![/yellow] {scenario} data not found")

    # 6. Stack baseline features into a single multi-band raster
    console.rule("[bold blue]Feature Stack[/]")
    feature_paths = {
        "bio1":        baseline_out / "bio1_france.tif",
        "bio5":        baseline_out / "bio5_france.tif",
        "bio12":       baseline_out / "bio12_france.tif",
        "bio15":       baseline_out / "bio15_france.tif",
        "gdd":         baseline_out / "gdd_france.tif",
        "frost_free":  baseline_out / "frost_free_france.tif",
        "elevation":   PROC / "srtm_france_1km.tif",
        "slope":       PROC / "slope_france.tif",
        "aspect":      PROC / "aspect_france.tif",
        "soil_ph":     soil_out / "phh2o_0-5cm_france.tif",
        "clay_pct":    soil_out / "clay_0-5cm_france.tif",
        "soil_oc":     soil_out / "soc_0-5cm_france.tif",
    }
    stack_features(feature_paths, PROC / "feature_stack_baseline.tif")

    console.print("\n[bold green]✓ Feature engineering complete![/bold green]")
    console.print("Next step: [cyan]python src/03_collect_labels.py[/cyan]\n")


if __name__ == "__main__":
    main()
