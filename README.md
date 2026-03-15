# MLflow Lab 1

This lab teaches MLflow tracking basics using regression examples, then shows how to serve a logged model.

## What you will learn

- Difference between **Experiments** and **Runs** in MLflow
- How to log **parameters, metrics, artifacts, and models**
- How to inspect results in the **MLflow UI**
- How to load a logged model and run predictions
- How to serve a model locally and send inference requests

## Project structure

- `linear_regression.py` — main training + tracking example (ElasticNet on Wine Quality data)
- `serving.py` — examples for model logging dependency requirements with MLflow
- `linear_regression.ipynb` — notebook version of the training workflow
- `serving.ipynb` — notebook version of serving/dependency workflow
- `starter.ipynb` — starter notebook for class/lab activities

## Prerequisites

- Python 3.12+
- `uv` installed
- Internet access (to download Wine Quality CSV in `linear_regression.py`)
- Optional but useful: virtual environment activation (`source .venv/bin/activate`)

## Setup

From the project root:

```bash
uv sync
source .venv/bin/activate
```

## MLflow concepts (quick reference)

### Experiment

A container that groups related runs, for example:
- all models for the same business problem, or
- all runs for one modeling approach

### Run

One execution of your training code. A run can log:
- **Params**: hyperparameters (for example `alpha`, `l1_ratio`)
- **Metrics**: evaluation values (`rmse`, `mae`, `r2`)
- **Artifacts**: files like models, plots, requirements
- **Source metadata**: code snapshot / execution context

## Lab walkthrough (recommended order)

### 1) Run a tracked training job

```bash
uv run python linear_regression.py
```

Try custom hyperparameters:

```bash
uv run python linear_regression.py 0.2 0.7
uv run python linear_regression.py 0.8 0.3
```

What gets logged in each run:
- Params: `alpha`, `l1_ratio`
- Metrics: `rmse`, `mae`, `r2`
- Model artifact under `model/`

### 2) Open the MLflow UI

```bash
uv run mlflow ui --port 5001
```

Open in browser:
- `http://127.0.0.1:5001`

In the UI, compare runs by metrics and inspect artifacts.

### 3) Try local tracking backends

By default MLflow stores data in local `mlruns/`.

Use SQLite tracking store:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

Use a local tracking server:

```bash
uv run mlflow server --port 5001
```

Then in Python:

```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5001")
```

### 4) Explore dependency logging patterns

Run:

```bash
uv run python serving.py
```

This script demonstrates MLflow model logging with:
- default requirements
- explicit `pip_requirements`
- `extra_pip_requirements`
- requirements file (`-r ...`)
- constraints file (`-c ...`)

### 5) Load a logged model for prediction

Example pattern:

```python
import mlflow.pyfunc
import pandas as pd

model_path = "mlruns/0/<run_id>/artifacts/model"
loaded_model = mlflow.pyfunc.load_model(model_path)

sample = pd.DataFrame([
    {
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
])

print(loaded_model.predict(sample))
```

### 6) Serve a model locally and call it

Serve:

```bash
MODEL_PATH="mlruns/0/<run_id>/artifacts/model"
uv run mlflow models serve -m "$MODEL_PATH" -h 0.0.0.0 -p 5001
```

Call endpoint:

```python
import requests

sample_data = {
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

payload = {
    "columns": list(sample_data.keys()),
    "instances": [list(sample_data.values())],
}

res = requests.post("http://localhost:5001/invocations", json=payload)
print(res.json())
```

Expected response shape:

```python
{"predictions": [<float_value>]}
```

## Common issues and fixes

- `ModuleNotFoundError: pandas`
  - Install missing package: `uv add pandas`
- MLflow UI not reachable
  - Check port conflicts, then retry with another port:
    - `uv run mlflow ui --port 5002`
- No runs visible
  - Ensure your command ran in the same directory where `mlruns/` is created
- Serving request fails with schema errors
  - Ensure payload columns and order match model training features

## Suggested lab checklist

- [ ] Run `linear_regression.py` at least 3 times with different hyperparameters
- [ ] Open MLflow UI and compare RMSE/MAE/R2 across runs
- [ ] Inspect one run artifact folder and model files
- [ ] Run `serving.py` and inspect generated requirements/constraints artifacts
- [ ] Serve one model and send an inference request

## Notes

- This README is a cleaned, lab-friendly version of the provided course notes.
- If you want, you can keep the original notes in a separate file like `course_notes_raw.md` for archival.
