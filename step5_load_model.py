import argparse
import json
from pathlib import Path

import mlflow.pyfunc
import pandas as pd


DEFAULT_SAMPLE = {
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


def resolve_model_uri(model_uri: str | None) -> str:
    if model_uri:
        return model_uri

    model_root = Path("mlruns/0/models")
    model_dirs = [directory for directory in model_root.glob("m-*/artifacts") if directory.is_dir()]
    if not model_dirs:
        raise FileNotFoundError(
            "No models found under mlruns/0/models. Run training first (e.g., linear_regression.py)."
        )

    latest = max(model_dirs, key=lambda directory: directory.stat().st_mtime)
    return str(latest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: load a logged MLflow model and run prediction")
    parser.add_argument(
        "--model-uri",
        type=str,
        default=None,
        help="Model URI/path. If omitted, uses latest model in mlruns/0/models/*/artifacts",
    )
    parser.add_argument(
        "--sample-json",
        type=str,
        default=None,
        help="Optional JSON object for one sample row with model feature keys",
    )
    args = parser.parse_args()

    model_uri = resolve_model_uri(args.model_uri)
    sample = DEFAULT_SAMPLE.copy()

    if args.sample_json:
        user_sample = json.loads(args.sample_json)
        if not isinstance(user_sample, dict):
            raise ValueError("--sample-json must be a JSON object.")
        sample.update(user_sample)

    loaded_model = mlflow.pyfunc.load_model(model_uri)
    sample_df = pd.DataFrame([sample])
    prediction = loaded_model.predict(sample_df)

    print(f"Model URI: {model_uri}")
    print(f"Prediction: {prediction.tolist() if hasattr(prediction, 'tolist') else prediction}")


if __name__ == "__main__":
    main()
