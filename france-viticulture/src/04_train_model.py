"""
04_train_model.py
------------------
Trains two classifiers on the extracted vineyard feature matrix:
  1. Logistic Regression (baseline, as originally requested)
  2. Gradient Boosting Classifier (main model)

Uses spatial block cross-validation to avoid autocorrelation leakage.
Saves the best model as a joblib file and produces evaluation figures.

Outputs:
  outputs/figures/auc_roc_curve.png
  outputs/figures/feature_importance.png
  outputs/figures/confusion_matrix.png
  outputs/models/gradient_boosting_model.joblib
  outputs/models/feature_names.json

Runtime: ~3-5 min
"""

import numpy as np
import pandas as pd
import json
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless rendering
import seaborn as sns

from pathlib import Path
from rich.console import Console
from rich.table import Table

import rasterio
import geopandas as gpd
from shapely.geometry import Point

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, roc_curve, average_precision_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE

console = Console()

ROOT = Path(__file__).parent.parent
PROC = ROOT / "data" / "processed"
LABELS_DIR = PROC / "labels"
MODELS = ROOT / "outputs" / "models"
FIGURES = ROOT / "outputs" / "figures"
MODELS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

FEATURE_STACK = PROC / "feature_stack_baseline.tif"
LABELS_FILE = LABELS_DIR / "all_labels.gpkg"
RANDOM_STATE = 42


# ── Feature extraction from rasters ─────────────────────────────────────────

def extract_features_at_points(
    points_gdf: gpd.GeoDataFrame,
    stack_path: Path,
    band_names: list[str]
) -> pd.DataFrame:
    """Sample multi-band raster at point locations. Returns DataFrame."""
    rows = []
    with rasterio.open(stack_path) as src:
        nodata = src.nodata or -9999
        coords = [(pt.x, pt.y) for pt in points_gdf.geometry]
        for val_tuple in src.sample(coords):
            row = {}
            for name, v in zip(band_names, val_tuple):
                row[name] = float(v) if float(v) != nodata else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def load_band_names(stack_path: Path) -> list[str]:
    """Load band names from the feature stack metadata JSON."""
    meta_path = stack_path.with_suffix(".json")
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)["bands"]
    # Fallback: read from raster tags
    with rasterio.open(stack_path) as src:
        names = []
        for i in range(1, src.count + 1):
            tag = src.tags(i).get("name", f"band_{i}")
            names.append(tag)
        return names


# ── Spatial block cross-validation ──────────────────────────────────────────

def spatial_block_split(gdf: gpd.GeoDataFrame, n_blocks: int = 5, random_state: int = 42):
    """
    Split data into spatial blocks to reduce autocorrelation leakage.
    Divides France into a regular grid; each block becomes a fold.
    Returns list of (train_idx, test_idx) tuples.
    """
    gdf_proj = gdf.to_crs("EPSG:2154")
    gdf_proj["bx"] = pd.cut(gdf_proj.geometry.x, bins=n_blocks, labels=False)
    gdf_proj["by"] = pd.cut(gdf_proj.geometry.y, bins=n_blocks, labels=False)
    gdf_proj["block"] = gdf_proj["bx"].astype(str) + "_" + gdf_proj["by"].astype(str)
    blocks = gdf_proj["block"].unique()

    folds = []
    for block in blocks[:n_blocks]:
        test_mask = gdf_proj["block"] == block
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        if len(test_idx) > 0 and len(train_idx) > 0:
            folds.append((train_idx, test_idx))

    return folds


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_roc_curves(results: dict, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"Logistic Regression": "#3B8BD4", "Gradient Boosting": "#1D9E75"}
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        auc = res["auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=colors.get(name, "gray"), lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Viticultural Suitability Model")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


def plot_feature_importance(model, feature_names: list[str], output: Path) -> None:
    if not hasattr(model, "feature_importances_"):
        console.print("  [yellow]![/yellow] Model has no feature_importances_ — skipping")
        return

    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1]
    top_n = min(12, len(feature_names))

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#1D9E75" if i < 3 else "#9FE1CB" for i in range(top_n)]
    ax.barh(
        [feature_names[i] for i in idx[:top_n]][::-1],
        [imp[i] for i in idx[:top_n]][::-1],
        color=colors[::-1]
    )
    ax.set_xlabel("Feature importance (Gini)")
    ax.set_title("Top predictors of viticultural suitability")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


def plot_confusion_matrix(y_true, y_pred, output: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["Absent", "Present"],
        yticklabels=["Absent", "Present"], ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Gradient Boosting")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    console.print(f"  [green]✓[/green] Saved: {output.name}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    console.print("\n[bold]France Viticulture — Step 4: Train Model[/bold]\n")

    # 1. Load labels
    if not LABELS_FILE.exists():
        console.print("[red]✗ Labels not found — run 03_collect_labels.py first[/red]")
        return

    labels = gpd.read_file(LABELS_FILE)
    console.print(f"  Loaded {len(labels)} label points ({labels['label'].sum():.0f} presence, "
                  f"{(labels['label'] == 0).sum()} absence)")

    # 2. Extract features
    if not FEATURE_STACK.exists():
        console.print("[red]✗ Feature stack not found — run 02_feature_engineering.py first[/red]")
        return

    band_names = load_band_names(FEATURE_STACK)
    console.print(f"  Feature bands: {band_names}")

    console.rule("[bold blue]Extracting features at label points[/]")
    X_df = extract_features_at_points(labels, FEATURE_STACK, band_names)
    y = labels["label"].values.astype(int)

    # 3. Drop rows with NaN
    valid = X_df.notna().all(axis=1)
    X_df = X_df[valid]
    y = y[valid]
    labels_clean = labels[valid].reset_index(drop=True)
    console.print(f"  After NaN removal: {len(y)} samples")

    X = X_df.values

    # 4. Handle class imbalance with SMOTE
    console.rule("[bold blue]Class Balancing (SMOTE)[/]")
    try:
        sm = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = sm.fit_resample(X, y)
        console.print(f"  SMOTE → {y_res.sum()} presence, {(y_res == 0).sum()} absence")
    except Exception as e:
        console.print(f"  [yellow]SMOTE failed ({e}), using raw class weights[/yellow]")
        X_res, y_res = X, y

    # 5. Define models
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=RANDOM_STATE
        ),
    }

    # 6. Spatial block cross-validation
    console.rule("[bold blue]Spatial Block Cross-Validation[/]")
    folds = spatial_block_split(labels_clean, n_blocks=5)
    if len(folds) < 2:
        console.print("  [yellow]Too few spatial blocks — falling back to stratified k-fold[/yellow]")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        folds = list(skf.split(X, y))

    results = {}
    for model_name, model in models.items():
        aucs = []
        all_y_true, all_y_prob = [], []

        for fold_i, (train_idx, test_idx) in enumerate(folds):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            if len(np.unique(y_te)) < 2:
                continue

            model.fit(X_tr, y_tr)
            y_prob = model.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, y_prob)
            aucs.append(auc)
            all_y_true.extend(y_te)
            all_y_prob.extend(y_prob)

        mean_auc = np.mean(aucs) if aucs else 0
        results[model_name] = {
            "auc": mean_auc,
            "y_true": np.array(all_y_true),
            "y_prob": np.array(all_y_prob),
        }
        console.print(f"  {model_name}: AUC = {mean_auc:.3f} ± {np.std(aucs):.3f}")

    # 7. Train final model on ALL data
    console.rule("[bold blue]Final Model Training[/]")
    final_model = models["Gradient Boosting"]
    final_model.fit(X_res, y_res)
    y_pred = final_model.predict(X)

    # 8. Save model
    joblib.dump(final_model, MODELS / "gradient_boosting_model.joblib")
    with open(MODELS / "feature_names.json", "w") as f:
        json.dump({"features": band_names}, f, indent=2)
    console.print(f"  [green]✓[/green] Model saved")

    # 9. Print summary table
    table = Table(title="Model Performance Summary")
    table.add_column("Model")
    table.add_column("AUC-ROC")
    table.add_column("PR-AUC")
    for name, res in results.items():
        pr_auc = average_precision_score(res["y_true"], res["y_prob"])
        table.add_row(name, f"{res['auc']:.3f}", f"{pr_auc:.3f}")
    console.print(table)

    # 10. Generate figures
    console.rule("[bold blue]Figures[/]")
    plot_roc_curves(results, FIGURES / "auc_roc_curve.png")
    plot_feature_importance(final_model, band_names, FIGURES / "feature_importance.png")
    plot_confusion_matrix(y, y_pred, FIGURES / "confusion_matrix.png")

    console.print("\n[bold green]✓ Model training complete![/bold green]")
    console.print("Next step: [cyan]python src/05_predict_scenarios.py[/cyan]\n")


if __name__ == "__main__":
    main()
