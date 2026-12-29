import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def save_eval_chart(results: dict[str, dict[str, float]], out_path: Path) -> None:
    model_keys = list(results.keys())
    labels = [
        f"{m}\n(Terbaik)" if m == min(results, key=lambda k: results[k]["test_mae"]) else f"{m}\n(Baseline)"
        for m in model_keys
    ]
    cv_mae = [results[m]["cv_mae"] for m in model_keys]
    test_mae = [results[m]["test_mae"] for m in model_keys]
    test_rmse = [results[m]["test_rmse"] for m in model_keys]
    test_r2 = [results[m]["test_r2"] for m in model_keys]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), dpi=240)
    fig.patch.set_facecolor("#F8FAFC")

    # Panel 1: Error metrik (MAE & RMSE)
    x = np.arange(len(model_keys))
    width = 0.25
    ax1 = axes[0]
    ax1.set_facecolor("#F8FAFC")
    ax1.bar(x - width, cv_mae, width, label="CV MAE", color="#94A3B8")
    ax1.bar(x, test_mae, width, label="Test MAE", color="#2563EB")
    ax1.bar(x + width, test_rmse, width, label="Test RMSE", color="#0F172A")
    ax1.set_title("Error Metrik (Lebih Rendah = Lebih Baik)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8, color="#1E293B")
    ax1.set_ylabel("Nilai Error", fontsize=8.5, color="#334155")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax1.set_ylim(0, max(test_rmse) * 1.2)

    # Panel 2: Test R2
    ax2 = axes[1]
    ax2.set_facecolor("#F8FAFC")
    bars_r2 = ax2.bar(labels, test_r2, width=0.48, color=["#94A3B8", "#0EA5E9"])
    ax2.set_title("Test R² (Lebih Tinggi = Lebih Baik)", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("R² Score", fontsize=8.5, color="#334155")
    ax2.set_ylim(0, max(test_r2) * 1.25)
    ax2.tick_params(axis="x", labelsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars_r2, test_r2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
        )

    plt.tight_layout(pad=1.2)
    plt.savefig(out_path, dpi=240, facecolor="#F8FAFC")
    plt.close(fig)


def main() -> None:
    config_path = Path("config.yaml")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    test_size = float(cfg["test_size"])
    target = cfg["target"]
    num_cols = list(cfg["numeric_features"])
    cat_cols = list(cfg["categorical_features"])
    features = num_cols + cat_cols

    # 1. Load & bersihkan duplikasi serta target kosong
    data_path = Path("data/House_Rent_Dataset.csv")
    df = pd.read_csv(data_path)
    df = df.drop_duplicates().dropna(subset=[target]).copy()

    X = df[features]
    y = df[target]

    # 2. Split train/test terlebih dahulu (mencegah data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    # 3. Preprocessor (hanya di-fit pada X_train saat training)
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    # 4. Validasi silang di train & evaluasi di test
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    models = {
        "LinearRegression": LinearRegression(),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            random_state=seed,
        ),
    }

    results: dict[str, dict[str, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        neg_mae_scores = cross_val_score(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
        )
        pipe.fit(X_train, y_train)
        preds_test = pipe.predict(X_test)

        results[name] = {
            "cv_mae": float(-neg_mae_scores.mean()),
            "test_mae": float(mean_absolute_error(y_test, preds_test)),
            "test_rmse": float(root_mean_squared_error(y_test, preds_test)),
            "test_r2": float(r2_score(y_test, preds_test)),
        }
        fitted_pipelines[name] = pipe

    # 5. Pilih model terbaik berdasarkan test_mae terendah & simpan artefak
    best_name = min(results, key=lambda k: results[k]["test_mae"])
    best_pipe = fitted_pipelines[best_name]

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    joblib.dump(best_pipe, artifacts_dir / "model_pipeline.joblib")

    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"best_model": best_name, "models": results},
            f,
            indent=2,
        )

    # 6. Simpan grafik evaluasi (sesuai Slide 4 PPT)
    save_eval_chart(results, artifacts_dir / "eval_chart.png")

    # 7. Ambil 3 contoh prediksi di test set untuk analisis kesalahan
    test_preds = best_pipe.predict(X_test)
    samples = X_test.copy()
    samples["actual_rent"] = y_test.values
    samples["pred_rent"] = np.round(test_preds, 2)
    samples["abs_error"] = np.round(
        np.abs(samples["actual_rent"] - samples["pred_rent"]), 2
    )
    samples.head(3).to_csv(artifacts_dir / "sample_predictions.csv", index=False)

    print(f"Training & evaluasi selesai. Model terbaik: {best_name}")
    print("Grafik disimpan ke: artifacts/eval_chart.png")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
