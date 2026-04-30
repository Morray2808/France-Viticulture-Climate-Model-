"""
06_visualise.py
----------------
Generates publication-ready figures and an interactive HTML map:

Static figures (PNG, 300 DPI):
  outputs/figures/france_suitability_comparison.png  — 3-panel map
  outputs/figures/suitability_shift_map.png          — difference maps
  outputs/figures/area_gains_losses_bar.png          — quantified shifts

Interactive HTML:
  outputs/reports/interactive_map.html               — Folium layer toggle

Runtime: ~2-5 min
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import rasterio
from rasterio.plot import plotting_extent
import geopandas as gpd
import folium
from folium.plugins import LayerControl
import branca.colormap as cm
import json
from pathlib import Path
from rich.console import Console

console = Console()

ROOT = Path(__file__).parent.parent
MAPS = ROOT / "outputs" / "maps"
FIGURES = ROOT / "outputs" / "figures"
REPORTS = ROOT / "outputs" / "reports"
FIGURES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["baseline", "ssp370", "ssp585"]
SCENARIO_LABELS = {
    "baseline": "Baseline (2000–2020)",
    "ssp370":   "SSP3-7.0 (+3 °C, 2100)",
    "ssp585":   "SSP5-8.5 (+5 °C, 2100)",
}
SCENARIO_COLORS = {
    "baseline": "#1D9E75",
    "ssp370":   "#BA7517",
    "ssp585":   "#D85A30",
}

# Suitability colormap: beige → green (low → high)
SUIT_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "viticulture",
    ["#F5F0E8", "#C0DD97", "#3B6D11", "#1D4A0A"],
    N=256
)


def load_rasters() -> dict:
    """Load all suitability rasters and France boundary."""
    rasters = {}
    for sc in SCENARIOS:
        path = MAPS / f"suitability_{sc}.tif"
        if path.exists():
            with rasterio.open(path) as src:
                data = src.read(1).astype("float32")
                nodata = src.nodata or -9999
                data = np.where(data == nodata, np.nan, data)
                rasters[sc] = {
                    "data": data,
                    "extent": plotting_extent(src),
                    "transform": src.transform,
                    "crs": src.crs,
                    "shape": data.shape,
                    "bounds": src.bounds,
                }
            console.print(f"  [green]✓[/green] Loaded {sc}: {data.shape}, "
                          f"mean={np.nanmean(data):.2f}")
        else:
            console.print(f"  [yellow]![/yellow] Missing: suitability_{sc}.tif")
    return rasters


def load_france_boundary() -> gpd.GeoDataFrame:
    """Load France boundary from Natural Earth."""
    world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    return world[world["name"] == "France"].to_crs("EPSG:4326")


def load_labels() -> gpd.GeoDataFrame:
    """Load training presence points if available."""
    path = ROOT / "data" / "processed" / "labels" / "presence_points.gpkg"
    if path.exists():
        return gpd.read_file(path)
    return None


# ── Figure 1: Three-panel comparison map ─────────────────────────────────────

def plot_scenario_comparison(rasters: dict, france: gpd.GeoDataFrame,
                              labels_gdf: gpd.GeoDataFrame = None) -> None:
    output = FIGURES / "france_suitability_comparison.png"

    fig = plt.figure(figsize=(18, 7))
    fig.patch.set_facecolor("#FAFAF7")
    gs = GridSpec(1, 3, figure=fig, wspace=0.05, hspace=0.0)

    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    vmin, vmax = 0.0, 1.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    for ax, sc in zip(axes, SCENARIOS):
        ax.set_facecolor("#D4E8F0")  # ocean colour

        if sc in rasters:
            r = rasters[sc]
            im = ax.imshow(
                r["data"],
                extent=r["extent"],
                cmap=SUIT_CMAP,
                norm=norm,
                aspect="equal",
                origin="upper",
                zorder=1,
            )

        # France boundary
        france.boundary.plot(ax=ax, color="#3D3D3A", linewidth=0.8, zorder=3)

        # Training points (presence only)
        if labels_gdf is not None and sc == "baseline":
            ax.scatter(
                labels_gdf.geometry.x, labels_gdf.geometry.y,
                c="white", s=2, linewidths=0.2, edgecolors="#3D3D3A",
                zorder=4, alpha=0.6, label="Known vineyards"
            )

        # Extent
        ax.set_xlim(-5.5, 10.0)
        ax.set_ylim(41.0, 51.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        # Panel title
        color = SCENARIO_COLORS[sc]
        ax.set_title(SCENARIO_LABELS[sc], fontsize=12, fontweight="bold",
                     color=color, pad=8)

        # Stats box
        if sc in rasters:
            d = rasters[sc]["data"]
            high = np.nansum(d > 0.7) / np.nansum(~np.isnan(d)) * 100
            med  = np.nansum((d > 0.4) & (d <= 0.7)) / np.nansum(~np.isnan(d)) * 100
            ax.text(0.03, 0.04,
                    f"High suit. (>0.7): {high:.0f}%\nMed. (0.4–0.7): {med:.0f}%",
                    transform=ax.transAxes, fontsize=8.5,
                    va="bottom", color="#3D3D3A",
                    bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8, ec="none"))

    # Shared colorbar
    cbar_ax = fig.add_axes([0.25, -0.02, 0.5, 0.025])
    sm = plt.cm.ScalarMappable(cmap=SUIT_CMAP, norm=norm)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Viticultural suitability probability", fontsize=10)
    cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0  (unsuitable)", "0.25", "0.5", "0.75", "1  (highly suitable)"])

    fig.suptitle(
        "Viticultural Suitability in France under Climate Change Scenarios",
        fontsize=14, fontweight="bold", y=1.01, color="#27270A"
    )
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


# ── Figure 2: Difference maps ─────────────────────────────────────────────────

def plot_difference_maps(rasters: dict, france: gpd.GeoDataFrame) -> None:
    output = FIGURES / "suitability_shift_map.png"
    if "baseline" not in rasters:
        console.print("  [yellow]![/yellow] Baseline not available — skipping diff map")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor("#FAFAF7")

    diff_cmap = mcolors.LinearSegmentedColormap.from_list(
        "diff", ["#A32D2D", "#F5F0E8", "#1D4A0A"], N=256
    )
    norm = mcolors.TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)

    for ax, sc in zip(axes, ["ssp370", "ssp585"]):
        ax.set_facecolor("#D4E8F0")

        if sc in rasters:
            diff = rasters[sc]["data"] - rasters["baseline"]["data"]
            im = ax.imshow(
                diff,
                extent=rasters[sc]["extent"],
                cmap=diff_cmap,
                norm=norm,
                aspect="equal",
                origin="upper",
                zorder=1,
            )
        france.boundary.plot(ax=ax, color="#3D3D3A", linewidth=0.8, zorder=3)
        ax.set_xlim(-5.5, 10.0)
        ax.set_ylim(41.0, 51.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Change vs Baseline — {SCENARIO_LABELS[sc]}", fontsize=11,
                     fontweight="bold", color=SCENARIO_COLORS[sc])

    cbar_ax = fig.add_axes([0.25, -0.02, 0.5, 0.025])
    sm = plt.cm.ScalarMappable(cmap=diff_cmap, norm=norm)
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Suitability change (scenario − baseline)", fontsize=10)

    fig.suptitle("Projected Shifts in Viticultural Suitability by 2100",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


# ── Figure 3: Area quantification bar chart ───────────────────────────────────

def plot_area_quantification(rasters: dict) -> None:
    output = FIGURES / "area_gains_losses_bar.png"
    thresholds = {"Low (0–0.4)": (0.0, 0.4), "Medium (0.4–0.7)": (0.4, 0.7), "High (0.7–1.0)": (0.7, 1.0)}

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#FAFAF7")
    ax.set_facecolor("#FAFAF7")

    bar_w = 0.25
    x = np.arange(len(thresholds))

    for j, (sc, label) in enumerate(SCENARIO_LABELS.items()):
        if sc not in rasters:
            continue
        d = rasters[sc]["data"]
        total = np.nansum(~np.isnan(d))
        vals = []
        for (t_lo, t_hi) in thresholds.values():
            pct = np.nansum((d >= t_lo) & (d < t_hi)) / total * 100
            vals.append(pct)
        ax.bar(x + j * bar_w, vals, bar_w, label=label,
               color=SCENARIO_COLORS[sc], alpha=0.85, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x + bar_w)
    ax.set_xticklabels(list(thresholds.keys()))
    ax.set_ylabel("% of France land area")
    ax.set_title("Area by Suitability Class under Each Scenario", fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


# ── Interactive Folium Map ────────────────────────────────────────────────────

def build_interactive_map(rasters: dict) -> None:
    output = REPORTS / "interactive_map.html"

    m = folium.Map(
        location=[46.5, 2.5],
        zoom_start=6,
        tiles="CartoDB positron",
        control_scale=True,
    )

    # Colormap
    colormap = cm.LinearColormap(
        colors=["#F5F0E8", "#C0DD97", "#639922", "#1D4A0A"],
        vmin=0.0, vmax=1.0,
        caption="Viticultural suitability (0 = unsuitable → 1 = highly suitable)"
    )
    colormap.add_to(m)

    # Add each scenario as an ImageOverlay layer
    for sc in SCENARIOS:
        if sc not in rasters:
            continue
        r = rasters[sc]
        data = r["data"]
        bounds_val = r["bounds"]  # rasterio BoundingBox

        # Normalise to 0-255 RGBA
        normed = np.clip(data, 0, 1)
        rgba = np.zeros((*normed.shape, 4), dtype=np.uint8)

        # Apply colormap
        cmap_fn = plt.get_cmap("RdYlGn")
        rgb = cmap_fn(normed)[:, :, :3]
        rgba[:, :, :3] = (rgb * 255).astype(np.uint8)
        rgba[:, :, 3] = np.where(np.isnan(data), 0, 200).astype(np.uint8)

        # Use PIL to save as PNG
        try:
            from PIL import Image
            import io, base64
            img = Image.fromarray(rgba, mode="RGBA")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            img_url = f"data:image/png;base64,{b64}"
        except ImportError:
            console.print("  [yellow]![/yellow] Pillow not installed — skipping raster overlay")
            img_url = None

        if img_url:
            folium.raster_layers.ImageOverlay(
                image=img_url,
                bounds=[[bounds_val.bottom, bounds_val.left],
                        [bounds_val.top, bounds_val.right]],
                opacity=0.75,
                name=SCENARIO_LABELS[sc],
                show=(sc == "baseline"),
            ).add_to(m)

    # Add known vineyards if available
    labels_path = ROOT / "data" / "processed" / "labels" / "presence_points.gpkg"
    if labels_path.exists():
        gdf = gpd.read_file(labels_path)
        vg = folium.FeatureGroup(name="Known vineyards (OSM + GBIF)", show=True)
        for _, row in gdf.head(500).iterrows():
            folium.CircleMarker(
                location=[row.geometry.y, row.geometry.x],
                radius=3,
                color="#7F4918",
                fill=True,
                fill_opacity=0.7,
                popup=row.get("source", "vineyard"),
            ).add_to(vg)
        vg.add_to(m)

    LayerControl(position="topright", collapsed=False).add_to(m)

    # Add title
    title_html = """
    <div style="position:fixed;top:12px;left:50%;transform:translateX(-50%);
         background:white;padding:10px 18px;border-radius:8px;z-index:1000;
         font-family:sans-serif;font-size:14px;font-weight:600;color:#27270A;
         box-shadow:0 2px 8px rgba(0,0,0,0.15);">
      🍇 Viticultural Suitability — France Climate Scenarios
    </div>
    """
    m.get_root().html.add_child(folium.Element(title_html))

    m.save(str(output))
    console.print(f"  [green]✓[/green] Interactive map saved: {output.name}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    console.print("\n[bold]France Viticulture — Step 6: Visualise[/bold]\n")

    console.rule("[bold blue]Loading rasters[/]")
    rasters = load_rasters()

    if not rasters:
        console.print("[red]✗ No suitability rasters found — run 05_predict_scenarios.py first[/red]")
        return

    france = load_france_boundary()
    labels_gdf = load_labels()

    console.rule("[bold blue]Static figures[/]")
    plot_scenario_comparison(rasters, france, labels_gdf)
    plot_difference_maps(rasters, france)
    plot_area_quantification(rasters)

    console.rule("[bold blue]Interactive HTML map[/]")
    build_interactive_map(rasters)

    console.print("\n[bold green]✓ All visualisations complete![/bold green]")
    console.print(f"\nOutputs:")
    for f in sorted((ROOT / "outputs").rglob("*.*")):
        size = f.stat().st_size / 1e3
        console.print(f"  {f.relative_to(ROOT)}  ({size:.0f} KB)")
    console.print()


if __name__ == "__main__":
    main()
