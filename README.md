# MLflow Lab 1

This lab walks through MLflow tracking, model loading, and serving using the project scripts in this repo.

## Setup (UV)

```bash
uv sync
source .venv/bin/activate
```

## Core lab steps

### 1) Train and log runs

```bash
uv run python linear_regression.py
uv run python linear_regression.py 0.2 0.7
uv run python linear_regression.py 0.8 0.3
```

### 2) Open tracking UI

```bash
uv run mlflow ui --port 5001
```

Open `http://127.0.0.1:5001`.

### 3) Configure tracking backend (optional)

Use SQLite in code:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

Or point to tracking server:

```bash
uv run mlflow server --port 5001
```

Then in code:

```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5001")
```

### 4) Explore dependency logging patterns

```bash
uv run python serving.py
```

### 5) Load a logged model and predict

```bash
uv run python step5_load_model.py
```

Optional explicit model path:

```bash
uv run python step5_load_model.py --model-uri "mlruns/0/models/<model_id>/artifacts"
```

### 6) Serve model and invoke endpoint

If server is already running:

```bash
uv run python step6_serve_and_call.py
```

Or start server + invoke in one command:

```bash
uv run python step6_serve_and_call.py --start-server --model-uri "mlruns/0/models/<model_id>/artifacts"
```

## Extension steps (optional)

The scripts below were added as **extensions** beyond the base lab.

### 7) Extension: compare recent runs

```bash
uv run python compare_runs.py --top-n 10 --sort-by metrics.rmse
```

### 8) Extension: evaluate latest Wine-compatible model

```bash
uv run python evaluate_latest_model.py
```

## Tiny expected outputs

- Step 5 (`step5_load_model.py`):
  - `Model URI: mlruns/0/models/.../artifacts`
  - `Prediction: [<number>]`
- Step 6 (`step6_serve_and_call.py`):
  - `Endpoint: http://127.0.0.1:5001/invocations`
  - `Response: {'predictions': [<number>]}`
- Step 7 (`compare_runs.py` extension):
  - table with `run_id`, `rmse`, `mae`, `r2`, `alpha`, `l1_ratio`
- Step 8 (`evaluate_latest_model.py` extension):
  - `Rows evaluated: <N>`
  - `RMSE: ...`, `MAE: ...`, `R2: ...`

## Notes

- `compare_runs.py` and `evaluate_latest_model.py` are marked as extension utilities.
- If `xgboost` fails on macOS with missing OpenMP, install it with:

```bash
brew install libomp
```
