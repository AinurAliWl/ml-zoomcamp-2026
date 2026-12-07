"""Invoke a running AWS Lambda container and record the actual Question 6 result."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from urllib import request

ROOT = Path(__file__).resolve().parent
INVOCATION_PATH = "/2015-03-31/functions/function/invocations"

def verify_container(base_url: str = "http://localhost:9000", root: Path = ROOT) -> dict:
    root = Path(root).resolve()
    manifest = json.loads((root / "asset_manifest.json").read_text(encoding="utf-8"))
    payload = {"image_url": manifest["sample_image"]["url"]}
    endpoint = base_url.rstrip("/") + INVOCATION_PATH
    req = request.Request(
        endpoint, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with request.urlopen(req, timeout=120) as response:
        transport_status = response.status
        envelope = json.loads(response.read().decode("utf-8"))
    assert transport_status == 200
    assert envelope.get("statusCode") == 200, envelope
    assert isinstance(envelope.get("body"), str), envelope
    prediction = json.loads(envelope["body"])
    probability = prediction["straight_probability"]
    assert isinstance(probability, (int, float)) and not isinstance(probability, bool)
    assert math.isfinite(probability) and 0 <= probability <= 1
    assert isinstance(prediction["straight"], bool)
    assert prediction["straight"] == (probability >= 0.5)

    reference_path = root / "verification_local.json"
    assert reference_path.exists(), "Run solution.py first to produce the local inference reference."
    local = json.loads(reference_path.read_text(encoding="utf-8"))
    expected = local["raw_straight_probability"]
    difference = abs(probability - expected)
    assert difference <= 0.02, f"Container/local probability difference is {difference}"

    result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "http_status": transport_status,
        "lambda_response": envelope,
        "prediction": prediction,
        "local_probability": expected,
        "absolute_difference": difference,
        "rounded_probability": f"{probability:.3f}",
    }
    (root / "container_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    answers_path = root / "answers.json"
    if answers_path.exists():
        answers = json.loads(answers_path.read_text(encoding="utf-8"))
        answers["Q6_container"] = f"{probability:.3f}"
        answers["Q6_status"] = "verified_by_container_invocation"
        answers_path.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Q6: {probability:.3f}")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:9000")
    args = parser.parse_args()
    verify_container(args.base_url)

