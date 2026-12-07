# Homework 9: Serverless Deep Learning

Machine Learning Zoomcamp 2026. The frozen hair classifier runs with ONNX
Runtime on CPU and is wrapped in the supplied AWS Lambda-compatible handler.

## Answers

| Question | Result |
| -------- | ------ |
| 1 — output node | **output** |
| 2 — target image size | **200x200** |
| 3 — first normalized R value | **-1.056** |
| 4 — local ONNX straight probability | **0.728** |
| 5 — Lambda runtime image | **public.ecr.aws/lambda/python:3.13** |
| 6 — container probability | **Expected 0.728; verify with the running container** |

The direct ONNX output is approximately **0.72769666**. The supplied handler
returns `straight_probability: 0.727697` and `straight: true`.

Questions 1–5 and both local handler event formats have been checked.
Docker was unavailable in the preparation environment, so Question 6 is marked
pending in `answers.json`. A real container invocation is recorded separately
by the verification client.

## Reference assets and preprocessing

`prepare_assets.py` downloads the ONNX file, its external weights, and the
sample JPEG from the URLs in `asset_manifest.json`, checking every SHA-256.
The ONNX pair must remain in this directory with their original names.

The sample is 1024x1024 RGB. Preprocessing uses bilinear resizing to 200x200,
float32 scaling by 255, and normalization with means `[0.485, 0.456, 0.406]`
and standard deviations `[0.229, 0.224, 0.225]`.
The final tensor has shape `(1, 3, 200, 200)`.

The graph emits the probability of **straight hair (class 1)**.
It already includes the probability conversion: do not apply another sigmoid.

The actual batch dimension symbol in the graph is `s77`; this is the dynamic
batch dimension described as `batch` in the assignment.

## Local run — Windows CMD

Python 3.13 matches the Lambda runtime. From this directory:

```bat
uv venv --python 3.13 --seed .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare_assets.py
.venv\Scripts\python.exe solution.py
.venv\Scripts\python.exe smoke_test.py
```

If another project's virtual environment is active, run `deactivate` first.
Manual activation, if desired: `.venv\Scripts\activate`.
On Linux/macOS, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

The runtime requirements are copied unchanged from the course reference.
No retraining or ONNX export is needed.

## Lambda container

After preparing the assets, start Docker Desktop and run:

```bash
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

The Dockerfile uses the reference Lambda Python 3.13 image pinned by digest.
It installs `requirements-lambda.txt` and copies the same ONNX pair.

In a second terminal from this directory:

```bat
.venv\Scripts\python.exe verify_container.py
```

This sends an actual HTTP invocation to the container, parses the JSON string
inside the response `body`, validates the probability and boolean prediction,
and compares the probability to the local result using the homework tolerance.
It saves `container_verification.json` and updates Question 6 in `answers.json`.

To invoke manually on Windows:

```bat
curl.exe -s -X POST http://localhost:9000/2015-03-31/functions/function/invocations -H "Content-Type: application/json" --data-binary @event.json
```

For Linux/macOS, use `curl` in place of `curl.exe`.
AWS deployment is optional; the graded container path runs locally.

## Notebook

```bat
.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.venv\Scripts\python.exe -m jupyterlab
```

Open `homework09.ipynb` using this environment's kernel.
Its local ONNX and handler cells are executed in the included copy.
Set `RUN_CONTAINER_CHECK = True` only after starting the Docker container.

## Files

- `homework09.ipynb`: graph inspection, preprocessing, inference, and explanations.
- `prepare_assets.py`: download and SHA-256 verification.
- `solution.py`, `answers.json`: answer calculation and status.
- `verification_local.json`: recorded local inference and handler responses.
- `verify_container.py`, `event.json`: actual container invocation.
- `lambda_function.py`, `smoke_test.py`: unchanged course handler and smoke test.
- `Dockerfile`, `requirements-lambda.txt`: unchanged Lambda container definition.
- `requirements.txt`, `requirements-notebook.txt`: runtime and notebook dependencies.
- `asset_manifest.json`, `source_manifest.json`: asset and reference-file provenance.
- `START_HERE_RU.md`: Windows walkthrough.

The downloaded model pair, sample image, and environment are excluded from Git.

## Course reference

Reference files were retrieved from course commit
`7225657574f1c53da9bbc8de7d3ab2197d404c1d`:
[2026 Homework 9](https://github.com/DataTalksClub/machine-learning-zoomcamp/tree/7225657574f1c53da9bbc8de7d3ab2197d404c1d/cohorts/2026/homework/09-serverless).
Their original checksums are recorded in `source_manifest.json`.

