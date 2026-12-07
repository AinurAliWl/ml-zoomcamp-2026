"""Calculate Questions 1-5 and verify both local Lambda event formats."""
from __future__ import annotations
import json
from pathlib import Path
import platform
import re

import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image

from prepare_assets import prepare_assets

ROOT = Path(__file__).resolve().parent

def run_solution(root: Path = ROOT) -> tuple[dict, dict]:
    root = Path(root).resolve()
    assert np.__version__ == "2.3.3", "Install the pinned requirements.txt."
    assert ort.__version__ == "1.23.2", "Install the pinned requirements.txt."
    assert PIL.__version__ == "11.3.0", "Install the pinned requirements.txt."
    assets = prepare_assets(root)

    import lambda_function as lf
    assert lf.MODEL_PATH.resolve() == root / "hair_classifier_v1.onnx"
    assert lf.session.get_providers() == ["CPUExecutionProvider"]
    inputs, outputs = lf.session.get_inputs(), lf.session.get_outputs()
    assert inputs[0].name == "input" and inputs[0].shape[1:] == [3, 200, 200]
    assert outputs[0].name == "output"

    with Image.open(root / "sample.jpeg") as original:
        image_info = {"size": list(original.size), "mode": original.mode, "format": original.format}
        assert original.size == (1024, 1024) and original.mode == "RGB"
        image = original.convert("RGB")
    tensor = lf.prepare_image(image)
    assert tensor.shape == (1, 3, 200, 200) and tensor.dtype == np.float32
    first_r = float(tensor[0, 0, 0, 0])
    probability = float(lf.session.run(["output"], {"input": tensor})[0].reshape(-1)[0])
    assert np.isfinite(probability) and 0 <= probability <= 1

    manifest = json.loads((root / "asset_manifest.json").read_text())
    payload = {"image_url": manifest["sample_image"]["url"]}
    responses = {}
    for name, event in [
        ("direct", payload),
        ("api_gateway", {"body": json.dumps(payload)}),
    ]:
        response = lf.lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert isinstance(body["straight"], bool)
        assert body["straight"] == (body["straight_probability"] >= 0.5)
        assert abs(body["straight_probability"] - probability) < 0.000001
        responses[name] = response

    docker_base = re.search(
        r"^FROM\s+(\S+)", (root / "Dockerfile").read_text(), re.MULTILINE
    ).group(1)
    runtime = docker_base.split("@")[0]
    answers = {
        "Q1": outputs[0].name,
        "Q2": "200x200",
        "Q3": f"{first_r:.3f}",
        "Q4": f"{probability:.3f}",
        "Q5": runtime,
        "Q6_expected": f"{probability:.3f}",
        "Q6_container": None,
        "Q6_status": "pending_container_invocation",
    }
    # Keep a previous real container result if this script is rerun.
    container_record = root / "container_verification.json"
    if container_record.exists():
        record = json.loads(container_record.read_text())
        container_probability = record["prediction"]["straight_probability"]
        if abs(container_probability - probability) <= 0.02:
            answers["Q6_container"] = f"{container_probability:.3f}"
            answers["Q6_status"] = "verified_by_container_invocation"

    graph = {
        "inputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in inputs],
        "outputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in outputs],
        "providers": lf.session.get_providers(),
    }
    report = {
        "scope": "Direct CPU ONNX inference and local Lambda handler; no container invocation in this record.",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "Pillow": PIL.__version__,
        },
        "assets": assets,
        "image": image_info,
        "graph": graph,
        "tensor": {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "first_r": first_r},
        "raw_straight_probability": probability,
        "lambda_responses": responses,
        "docker_base": docker_base,
    }
    (root / "answers.json").write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
    (root / "verification_local.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nAnswers:")
    for key in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        print(f"{key}: {answers[key]}")
    if answers["Q6_container"] is None:
        print(f"Q6 expected: {answers['Q6_expected']} — run verify_container.py against Docker to verify.")
    else:
        print(f"Q6: {answers['Q6_container']} (verified against the container)")
    return answers, report

if __name__ == "__main__":
    run_solution()

