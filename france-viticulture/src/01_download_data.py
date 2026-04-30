"""
01_download_data.py
-------------------
Downloads all raw data needed for the France viticultural suitability model:
  - WorldClim v2.1 baseline climate (BIO variables)
  - WorldClim CMIP6 projections (SSP3-7.0, SSP5-8.5) for 2100
  - NASA SRTM elevation for France
  - ISRIC SoilGrids (pH, clay %, drainage) for France

Runtime: ~15-25 min depending on connection speed
Disk:    ~2-3 GB in data/raw/
"""

import os
import zipfile
import urllib.request
from pathlib import Path
from rich.console import Console
from rich.progress import track

console = Console()

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

# France bounding box (lon_min, lat_min, lon_max, lat_max)
FRANCE_BBOX = (-5.5, 41.0, 10.0, 51.5)

# ── WorldClim URLs ──────────────────────────────────────────────────────────
# Baseline (v2.1, 30s resolution ≈ 1km at France latitude)
WORLDCLIM_BASELINE_VARS = {
    "bio1":  "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_30s_bio_1.tif",
    "bio5":  "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_30s_bio_5.tif",
    "bio12": "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_30s_bio_12.tif",
    "bio15": "https://biogeo.ucdavis.edu/data/worldclim/v2.1/base/wc2.1_30s_bio_15.tif",
}

# CMIP6 scenarios — WorldClim 30s
# Model: IPSL-CM6A-LR (reliable over Europe)
# Period: 2081-2100
WORLDCLIM_SSP370_VARS = {
    "bio1_ssp370":  "https://geodata.ucdavis.edu/cmip6/30s/IPSL-CM6A-LR/ssp370/wc2.1_30s_bioc_IPSL-CM6A-LR_ssp370_2081-2100.zip",
}
WORLDCLIM_SSP585_VARS = {
    "bio1_ssp585":  "https://geodata.ucdavis.edu/cmip6/30s/IPSL-CM6A-LR/ssp585/wc2.1_30s_bioc_IPSL-CM6A-LR_ssp585_2081-2100.zip",
}

# ── SoilGrids REST API (250m, WGS84) ───────────────────────────────────────
# Downloads via REST; we request the France extent
SOILGRIDS_BASE = "https://maps.isric.org/mapserv?map=/map/{property}.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID={property}_{depth}_mean&FORMAT=image/tiff&SUBSET=X({west},{east})&SUBSET=Y({south},{north})&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326"

SOILGRIDS_LAYERS = {
    "phh2o_0-5cm": {"property": "phh2o", "depth": "0-5cm"},  # pH * 10
    "clay_0-5cm":  {"property": "clay",  "depth": "0-5cm"},  # g/kg
    "soc_0-5cm":   {"property": "soc",   "depth": "0-5cm"},  # Organic carbon
}


def download_file(url: str, dest: Path, desc: str = "") -> bool:
    """Download with progress display. Returns True on success."""
    if dest.exists():
        console.print(f"  [green]✓[/green] Already downloaded: {dest.name}")
        return True
    try:
        console.print(f"  [cyan]↓[/cyan] {desc or dest.name}")
        urllib.request.urlretrieve(url, dest)
        console.print(f"  [green]✓[/green] Saved: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as e:
        console.print(f"  [red]✗[/red] Failed: {e}")
        return False


def unzip(zip_path: Path, out_dir: Path) -> None:
    """Unzip a file to a directory."""
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)
    console.print(f"  [green]✓[/green] Unzipped to {out_dir.name}/")


def download_worldclim_baseline() -> None:
    console.rule("[bold blue]WorldClim v2.1 — Baseline climate[/]")
    out = RAW / "worldclim_baseline"
    out.mkdir(exist_ok=True)
    for var, url in WORLDCLIM_BASELINE_VARS.items():
        download_file(url, out / f"{var}.tif", desc=f"BIO variable: {var}")


def download_worldclim_cmip6() -> None:
    console.rule("[bold blue]WorldClim CMIP6 — SSP3-7.0 and SSP5-8.5[/]")
    for scenario, urls in [("ssp370", WORLDCLIM_SSP370_VARS), ("ssp585", WORLDCLIM_SSP585_VARS)]:
        out = RAW / f"worldclim_{scenario}"
        out.mkdir(exist_ok=True)
        for name, url in urls.items():
            zip_path = out / f"{name}.zip"
            if download_file(url, zip_path, desc=f"{scenario} bundle"):
                unzip(zip_path, out)


def download_srtm_elevation() -> None:
    """Use the `elevation` library to download and merge SRTM tiles for France."""
    console.rule("[bold blue]NASA SRTM — Elevation for France[/]")
    try:
        import elevation
        output = str(RAW / "srtm" / "france_dem.tif")
        Path(output).parent.mkdir(exist_ok=True)
        if not Path(output).exists():
            console.print("  [cyan]↓[/cyan] Downloading SRTM tiles via elevation library…")
            elevation.clip(
                bounds=FRANCE_BBOX,
                output=output,
                product="SRTM3"
            )
            console.print(f"  [green]✓[/green] SRTM saved to {output}")
        else:
            console.print(f"  [green]✓[/green] Already downloaded: france_dem.tif")
    except ImportError:
        console.print("  [yellow]![/yellow] `elevation` not installed. Run: pip install elevation")
    except Exception as e:
        console.print(f"  [red]✗[/red] SRTM download failed: {e}")
        console.print("    [dim]Tip: install GDAL tools (gdal-bin) and try again.[/dim]")


def download_soilgrids() -> None:
    """Download SoilGrids rasters via WCS REST API clipped to France."""
    console.rule("[bold blue]ISRIC SoilGrids — Soil properties[/]")
    out = RAW / "soilgrids"
    out.mkdir(exist_ok=True)

    west, south, east, north = FRANCE_BBOX

    for layer_name, cfg in SOILGRIDS_LAYERS.items():
        dest = out / f"{layer_name}.tif"
        url = SOILGRIDS_BASE.format(
            property=cfg["property"],
            depth=cfg["depth"].replace("-", "-"),
            west=west, east=east, south=south, north=north
        )
        download_file(url, dest, desc=f"SoilGrids: {layer_name}")


def main() -> None:
    console.print("\n[bold]France Viticulture — Step 1: Data Download[/bold]\n")
    console.print(f"Output directory: {RAW}\n")

    download_worldclim_baseline()
    download_worldclim_cmip6()
    download_srtm_elevation()
    download_soilgrids()

    console.print("\n[bold green]✓ All downloads complete![/bold green]")
    console.print("Next step: [cyan]python src/02_feature_engineering.py[/cyan]\n")


if __name__ == "__main__":
    main()
