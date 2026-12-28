import json
from pathlib import Path

import joblib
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

    # 6. Ambil 3 contoh prediksi di test set untuk analisis kesalahan
    test_preds = best_pipe.predict(X_test)
    samples = X_test.copy()
    samples["actual_rent"] = y_test.values
    samples["pred_rent"] = np.round(test_preds, 2)
    samples["abs_error"] = np.round(
        np.abs(samples["actual_rent"] - samples["pred_rent"]), 2
    )
    samples.head(3).to_csv(artifacts_dir / "sample_predictions.csv", index=False)

    print(f"Training & evaluasi selesai. Model terbaik: {best_name}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
