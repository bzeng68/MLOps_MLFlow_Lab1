import argparse
import json
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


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


def invoke(url: str, sample_data: dict) -> dict:
    payload = {
        "columns": list(sample_data.keys()),
        "instances": [list(sample_data.values())],
    }
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_until_ready(url: str, timeout_seconds: int = 45) -> None:
    start = time.time()
    while time.time() - start < timeout_seconds:
        try:
            invoke(url, DEFAULT_SAMPLE)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"Timed out waiting for model server at {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: serve a model and call /invocations")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:5001/invocations",
        help="Serving endpoint URL",
    )
    parser.add_argument(
        "--sample-json",
        type=str,
        default=None,
        help="Optional JSON object for one sample row",
    )
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start MLflow serving process before invoking",
    )
    parser.add_argument(
        "--model-uri",
        type=str,
        default=None,
        help="Required when --start-server is used. Example: mlruns/0/models/m-xxx/artifacts",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()

    sample = DEFAULT_SAMPLE.copy()
    if args.sample_json:
        user_sample = json.loads(args.sample_json)
        if not isinstance(user_sample, dict):
            raise ValueError("--sample-json must be a JSON object.")
        sample.update(user_sample)

    server_process = None
    try:
        if args.start_server:
            if not args.model_uri:
                raise ValueError("--model-uri is required with --start-server")
            command = [
                "uv",
                "run",
                "mlflow",
                "models",
                "serve",
                "-m",
                args.model_uri,
                "-h",
                args.host,
                "-p",
                str(args.port),
            ]
            server_process = subprocess.Popen(command)
            wait_until_ready(args.url)

        result = invoke(args.url, sample)
        print(f"Endpoint: {args.url}")
        print(f"Response: {result}")
    finally:
        if server_process is not None:
            server_process.terminate()
            try:
                server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_process.kill()


if __name__ == "__main__":
    main()
