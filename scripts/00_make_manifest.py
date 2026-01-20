from pathlib import Path
import hashlib
import json
import os
import pandas as pd

KEY_CSVS = [
    "model_comparison_results.csv",
    "model_comparison_results_folds.csv",
    "naive_baselines_results.csv",
    "naive_baselines_results_folds.csv",
    "interaction_model_comparison.csv",
    "interaction_significance_tests.csv",
    "bias_retail_linkage_models.csv",
    "bias_group_accuracy_summary.csv",
    "bias_group_accuracy_pairwise.csv",
]

KEY_PLOTS = [
    "8_final_model_performance_radar.png",
    "10_models_vs_baselines.png",
    "11_bias_retail_linkage_coeffs.png",
    "12_interaction_coefficients.png",
    "13_bias_group_accuracy_summary.png",
]


def sha256_file(path: Path, max_mb: int = 20) -> str | None:
    # Avoid hashing huge files (still lists them, just no hash)
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > max_mb:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_csv_profile(path: Path) -> dict:
    out = {"exists": path.exists()}
    if not path.exists():
        return out
    try:
        df = pd.read_csv(path)
        out.update(
            {
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "columns": list(df.columns),
            }
        )
    except Exception as e:
        out["error"] = str(e)
    return out


def list_files(dir_path: Path, exts=None):
    files = []
    if not dir_path.exists():
        return files
    for p in sorted(dir_path.rglob("*")):
        if p.is_file():
            if exts is None or p.suffix.lower() in exts:
                files.append(p)
    return files


def main():
    ROOT = Path(__file__).resolve().parents[1]
    data_dir = ROOT / "data"
    scripts_dir = ROOT / "scripts"
    plots_dir = ROOT / "plots" / "final_thesis_plots"

    manifest = {
        "root": str(ROOT),
        "paths_exist": {
            "data": data_dir.exists(),
            "scripts": scripts_dir.exists(),
            "plots/final_thesis_plots": plots_dir.exists(),
        },
        "all_data_files": [],
        "all_scripts": [],
        "all_plots": [],
        "key_csv_profiles": {},
        "key_plot_exists": {},
    }

    # Inventory
    for p in list_files(data_dir, exts={".csv", ".json", ".txt"}):
        manifest["all_data_files"].append(
            {
                "name": p.name,
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    for p in list_files(scripts_dir, exts={".py"}):
        manifest["all_scripts"].append(
            {
                "name": p.name,
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    for p in list_files(plots_dir, exts={".png"}):
        manifest["all_plots"].append(
            {
                "name": p.name,
                "path": str(p),
                "bytes": p.stat().st_size,
            }
        )

    # Key checks (the stuff we cite in the thesis)
    for name in KEY_CSVS:
        manifest["key_csv_profiles"][name] = safe_csv_profile(data_dir / name)

    for name in KEY_PLOTS:
        manifest["key_plot_exists"][name] = (plots_dir / name).exists()

    out_path = data_dir / "PROJECT_MANIFEST.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved -> {out_path}")
    print("\nKey CSV presence:")
    for k, v in manifest["key_csv_profiles"].items():
        print(f"- {k}: {'OK' if v.get('exists') else 'MISSING'}", end="")
        if v.get("exists") and "rows" in v:
            print(f" | rows={v['rows']} cols={v['cols']}")
        else:
            print("")

    print("\nKey plot presence:")
    for k, ok in manifest["key_plot_exists"].items():
        print(f"- {k}: {'OK' if ok else 'MISSING'}")


if __name__ == "__main__":
    main()
