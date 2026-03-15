import argparse
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DEFAULT_CSV_URL = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
WINE_SAMPLE = {
    "fixed acidity": 8.5,
    "volatile acidity": 0.28,
    "citric acid": 0.56,
    "residual sugar": 1.1,
    "chlorides": 0.092,
    "free sulfur dioxide": 17.0,
    "total sulfur dioxide": 60.0,
    "density": 0.9954,
    "pH": 3.30,
    "sulphates": 0.75,
    "alcohol": 10.5,
}


def _is_wine_compatible(model_uri: str) -> bool:
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        _ = model.predict(pd.DataFrame([WINE_SAMPLE]))
        return True
    except Exception:
        return False


def resolve_latest_model_uri(model_uri: str | None) -> str:
    if model_uri:
        return model_uri

    model_root = Path("mlruns/0/models")
    model_dirs = [directory for directory in model_root.glob("m-*/artifacts") if directory.is_dir()]
    if not model_dirs:
        raise FileNotFoundError(
            "No models found under mlruns/0/models. Run linear_regression.py first."
        )

    sorted_dirs = sorted(model_dirs, key=lambda directory: directory.stat().st_mtime, reverse=True)
    for directory in sorted_dirs:
        uri = str(directory)
        if _is_wine_compatible(uri):
            return uri

    raise RuntimeError(
        "No wine-compatible model found in mlruns/0/models. Run linear_regression.py to log one first."
    )


def load_wine_data(csv_url: str) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(csv_url, sep=";")
    x = data.drop(columns=["quality"])
    y = data["quality"]
    return x, y


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> tuple[float, float, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return rmse, mae, r2


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate latest logged model on Wine Quality data")
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Model URI/path. If omitted, uses latest model in mlruns/0/models/*/artifacts",
    )
    parser.add_argument(
        "--csv-url",
        default=DEFAULT_CSV_URL,
        help="Dataset URL (semicolon-separated CSV with target column 'quality')",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=None,
        help="Evaluate only the first N rows (optional)",
    )
    args = parser.parse_args()

    model_uri = resolve_latest_model_uri(args.model_uri)
    model = mlflow.pyfunc.load_model(model_uri)

    x, y = load_wine_data(args.csv_url)
    if args.head is not None:
        x = x.head(args.head)
        y = y.head(args.head)

    y_pred = model.predict(x)
    rmse, mae, r2 = evaluate_predictions(y, y_pred)

    print(f"Model URI: {model_uri}")
    print(f"Rows evaluated: {len(x)}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")
    print(f"R2:   {r2:.6f}")


if __name__ == "__main__":
    main()
