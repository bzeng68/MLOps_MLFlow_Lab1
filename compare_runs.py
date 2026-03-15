import argparse
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


def format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLflow runs in an experiment")
    parser.add_argument("--experiment-id", default="0", help="MLflow experiment ID (default: 0)")
    parser.add_argument("--top-n", type=int, default=10, help="Number of runs to display")
    parser.add_argument(
        "--sort-by",
        default="metrics.rmse",
        help="Sort key, e.g. metrics.rmse, metrics.r2, attributes.start_time",
    )
    parser.add_argument(
        "--ascending",
        action="store_true",
        help="Sort ascending (default sort is descending, except rmse/mae/mse style keys)",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="Optional tracking URI override, e.g. sqlite:///mlflow.db or http://localhost:5001",
    )
    args = parser.parse_args()

    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)

    if not args.ascending and any(metric in args.sort_by.lower() for metric in ["rmse", "mae", "mse", "loss"]):
        order = "ASC"
    else:
        order = "ASC" if args.ascending else "DESC"

    client = MlflowClient()
    runs = client.search_runs(
        experiment_ids=[args.experiment_id],
        filter_string="",
        run_view_type=1,
        max_results=max(args.top_n, 1),
        order_by=[f"{args.sort_by} {order}"],
    )

    if not runs:
        print(f"No runs found in experiment {args.experiment_id}.")
        return

    headers = ["run_id", "status", "rmse", "mae", "r2", "alpha", "l1_ratio", "start_time"]
    rows: list[list[str]] = []

    for run in runs[: args.top_n]:
        info = run.info
        data = run.data
        rows.append(
            [
                info.run_id[:12],
                info.status,
                format_value(data.metrics.get("rmse")),
                format_value(data.metrics.get("mae")),
                format_value(data.metrics.get("r2")),
                format_value(data.params.get("alpha")),
                format_value(data.params.get("l1_ratio")),
                format_value(info.start_time),
            ]
        )

    col_widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]

    def fmt_row(items: list[str]) -> str:
        return " | ".join(item.ljust(col_widths[i]) for i, item in enumerate(items))

    print(f"Tracking URI: {mlflow.get_tracking_uri()}")
    print(f"Experiment ID: {args.experiment_id}")
    print(f"Sorted by: {args.sort_by} {order}")
    print()
    print(fmt_row(headers))
    print("-+-".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt_row(row))


if __name__ == "__main__":
    main()
