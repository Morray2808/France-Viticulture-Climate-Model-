"""
03_collect_labels.py
---------------------
Collects vineyard presence points for France from two sources:
  1. OpenStreetMap via Overpass API (landuse=vineyard polygons → centroids)
  2. GBIF (Vitis vinifera occurrences in France)

Generates pseudo-absence points using spatial random sampling
constrained outside of known vineyard areas.

Outputs:
  data/processed/labels/
    presence_points.gpkg   — known vineyard locations
    absence_points.gpkg    — pseudo-absence points
    all_labels.gpkg        — merged, ready for feature extraction

Runtime: ~2-5 min
"""

import numpy as np
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box
from pathlib import Path
from rich.console import Console
import requests
import json
import time

console = Console()

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
LABELS = PROC / "labels"
LABELS.mkdir(parents=True, exist_ok=True)

# France bounding box
FRANCE_BBOX = (-5.5, 41.0, 10.0, 51.5)
ABSENCE_RATIO = 3       # Generate 3× as many absences as presences
MIN_ABSENCE_DIST_KM = 5 # Pseudo-absences must be this far from any vineyard


# ── OpenStreetMap ───────────────────────────────────────────────────────────

def fetch_osm_vineyards() -> gpd.GeoDataFrame:
    """Query Overpass API for vineyard polygons in France, return centroids."""
    cache = LABELS / "osm_vineyards_raw.geojson"
    if cache.exists():
        console.print("  [green]✓[/green] OSM cache found — loading")
        return gpd.read_file(cache)

    console.print("  [cyan]↓[/cyan] Querying Overpass API for French vineyards…")
    query = f"""
    [out:json][timeout:120];
    (
      way["landuse"="vineyard"]({FRANCE_BBOX[1]},{FRANCE_BBOX[0]},{FRANCE_BBOX[3]},{FRANCE_BBOX[2]});
      relation["landuse"="vineyard"]({FRANCE_BBOX[1]},{FRANCE_BBOX[0]},{FRANCE_BBOX[3]},{FRANCE_BBOX[2]});
    );
    out center;
    """
    url = "https://overpass-api.de/api/interpreter"
    try:
        resp = requests.post(url, data={"data": query}, timeout=180)
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
        console.print(f"  [green]✓[/green] OSM returned {len(elements)} elements")
    except Exception as e:
        console.print(f"  [red]✗[/red] Overpass API failed: {e}")
        console.print("    Using fallback: synthetic presence points for major AOCs")
        return _fallback_aoc_points()

    points = []
    for el in elements:
        if "center" in el:
            lat, lon = el["center"]["lat"], el["center"]["lon"]
        elif el["type"] == "node":
            lat, lon = el.get("lat"), el.get("lon")
        else:
            continue
        if lat and lon:
            points.append({"geometry": Point(lon, lat), "source": "osm"})

    if not points:
        console.print("  [yellow]![/yellow] No points from OSM — using AOC fallback")
        return _fallback_aoc_points()

    gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    gdf.to_file(cache, driver="GeoJSON")
    console.print(f"  [green]✓[/green] Cached {len(gdf)} OSM vineyard centroids")
    return gdf


def _fallback_aoc_points() -> gpd.GeoDataFrame:
    """
    Fallback: hand-coded centroids for the 10 major French wine AOC regions.
    Used if OSM/GBIF APIs are unavailable.
    """
    aoc_points = [
        # (lon, lat, region)
        (2.35,  47.80,  "Loire Valley"),
        (-0.57, 44.84,  "Bordeaux"),
        (4.83,  45.75,  "Rhône Valley"),
        (4.94,  46.92,  "Burgundy"),
        (7.37,  47.74,  "Alsace"),
        (3.87,  43.61,  "Languedoc"),
        (2.90,  43.90,  "Roussillon"),
        (5.72,  43.53,  "Provence"),
        (6.24,  44.06,  "Provence East"),
        (-1.20, 43.50,  "Basque/Gascony"),
        (3.43,  44.15,  "Cévennes"),
        (4.30,  45.50,  "Auvergne"),
        (1.20,  44.20,  "Cahors"),
        (0.30,  43.90,  "Gaillac"),
        (2.00,  49.00,  "Champagne"),
    ]
    points = [{"geometry": Point(lon, lat), "source": "aoc_fallback", "region": r}
              for lon, lat, r in aoc_points]
    gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    console.print(f"  [yellow]Using {len(gdf)} AOC fallback points[/yellow]")
    return gdf


# ── GBIF ────────────────────────────────────────────────────────────────────

def fetch_gbif_vinifera(limit: int = 500) -> gpd.GeoDataFrame:
    """Fetch Vitis vinifera occurrences in France from GBIF API."""
    cache = LABELS / "gbif_vinifera_raw.geojson"
    if cache.exists():
        console.print("  [green]✓[/green] GBIF cache found — loading")
        return gpd.read_file(cache)

    console.print("  [cyan]↓[/cyan] Querying GBIF for Vitis vinifera in France…")
    url = (
        "https://api.gbif.org/v1/occurrence/search"
        "?scientificName=Vitis+vinifera"
        "&country=FR"
        "&hasCoordinate=true"
        "&hasGeospatialIssue=false"
        f"&limit={limit}"
    )
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        console.print(f"  [green]✓[/green] GBIF returned {len(results)} occurrences")
    except Exception as e:
        console.print(f"  [yellow]![/yellow] GBIF query failed: {e}")
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    points = []
    for r in results:
        lon, lat = r.get("decimalLongitude"), r.get("decimalLatitude")
        if lon and lat:
            points.append({
                "geometry": Point(lon, lat),
                "source": "gbif",
                "year": r.get("year"),
                "basis": r.get("basisOfRecord"),
            })

    if not points:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    gdf = gpd.GeoDataFrame(points, crs="EPSG:4326")
    gdf.to_file(cache, driver="GeoJSON")
    return gdf


# ── Pseudo-absences ──────────────────────────────────────────────────────────

def generate_pseudo_absences(presence_gdf: gpd.GeoDataFrame, n: int) -> gpd.GeoDataFrame:
    """
    Random pseudo-absence points within France, at least MIN_ABSENCE_DIST_KM
    from any presence point. Uses a simple bounding box accept/reject approach.
    """
    console.print(f"  Generating {n} pseudo-absence points…")

    # Buffer around presences in projected CRS (~km)
    presence_proj = presence_gdf.to_crs("EPSG:2154")  # Lambert-93 (France official)
    buffer_m = MIN_ABSENCE_DIST_KM * 1000
    exclusion_zone = presence_proj.buffer(buffer_m).unary_union

    # France rough polygon in Lambert-93
    # We'll sample within the BBOX and filter to France lat/lon range
    rng = np.random.default_rng(42)
    lon_min, lat_min, lon_max, lat_max = FRANCE_BBOX

    points = []
    max_attempts = n * 20
    attempts = 0

    while len(points) < n and attempts < max_attempts:
        lon = rng.uniform(lon_min, lon_max)
        lat = rng.uniform(lat_min, lat_max)
        pt_wgs = Point(lon, lat)
        # Project to Lambert-93 for distance check
        pt_gdf = gpd.GeoDataFrame(geometry=[pt_wgs], crs="EPSG:4326").to_crs("EPSG:2154")
        pt_lambert = pt_gdf.geometry.iloc[0]

        if not exclusion_zone.contains(pt_lambert):
            points.append({"geometry": pt_wgs, "label": 0, "source": "pseudo_absence"})
        attempts += 1

    console.print(f"  [green]✓[/green] Generated {len(points)} pseudo-absences ({attempts} attempts)")
    return gpd.GeoDataFrame(points, crs="EPSG:4326")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    console.print("\n[bold]France Viticulture — Step 3: Collect Labels[/bold]\n")

    # 1. Presence points
    console.rule("[bold blue]Vineyard Presence Points[/]")
    osm = fetch_osm_vineyards()
    gbif = fetch_gbif_vinifera(limit=300)

    osm["label"] = 1
    gbif["label"] = 1

    presence = pd.concat([osm[["geometry", "label", "source"]],
                          gbif[["geometry", "label", "source"]]], ignore_index=True)
    presence = gpd.GeoDataFrame(presence, crs="EPSG:4326")

    # Drop duplicates within 500 m
    presence_proj = presence.to_crs("EPSG:2154")
    presence_proj["x"] = presence_proj.geometry.x
    presence_proj["y"] = presence_proj.geometry.y
    presence_proj["xbin"] = (presence_proj["x"] / 500).astype(int)
    presence_proj["ybin"] = (presence_proj["y"] / 500).astype(int)
    presence = presence_proj.drop_duplicates(subset=["xbin", "ybin"]).to_crs("EPSG:4326")

    presence.to_file(LABELS / "presence_points.gpkg", driver="GPKG")
    console.print(f"  [bold green]✓ {len(presence)} unique presence points[/bold green]")

    # 2. Pseudo-absences
    console.rule("[bold blue]Pseudo-Absence Points[/]")
    n_absence = len(presence) * ABSENCE_RATIO
    absences = generate_pseudo_absences(presence, n=n_absence)
    absences.to_file(LABELS / "absence_points.gpkg", driver="GPKG")

    # 3. Merge
    all_labels = pd.concat([
        presence[["geometry", "label"]],
        absences[["geometry", "label"]]
    ], ignore_index=True)
    all_labels = gpd.GeoDataFrame(all_labels, crs="EPSG:4326")
    all_labels.to_file(LABELS / "all_labels.gpkg", driver="GPKG")

    console.print(f"\n[bold green]✓ Labels saved:[/bold green]")
    console.print(f"  Presence: {len(presence)} pts")
    console.print(f"  Absence:  {len(absences)} pts")
    console.print(f"  Total:    {len(all_labels)} pts")
    console.print("Next step: [cyan]python src/04_train_model.py[/cyan]\n")


if __name__ == "__main__":
    main()
