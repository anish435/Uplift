# Campaign planning agent

Uplift joins the client brief, booked scopes, delivery records, outcome reports, guardrails,
and comparison assignments at each request’s cutoff. It uses a local Llama 3.2 model to
interpret creative instructions. Python verifies those instructions against source records
and calculates the budget, forecasts, comparison metrics, and test affordability.

## Run all scored requests

Use Python 3.11 or later and a running Ollama server. Put the official `dataset/` directory
beside `code/` and run these commands from the repository root on Windows.

```powershell
python -m pip install -r code/requirements.txt
ollama pull llama3.2
python code/main.py --windows-ocr --traces code/traces/scored
python code/evaluation/main.py --traces code/traces/scored
```

Ollama uses the GPU when it can load the local model there. Python, SQLite, image decoding,
and Windows OCR run on the CPU. `--ollama-url` and `--model` override the endpoint and
model. On other platforms, omit `--windows-ocr` to decode the served media without
recognizing embedded text. This can leave additional placements without visual clearance.

The agent writes `output.csv` only after every requested case has a complete plan. It saves
model batches, inspected frames, and per-case decisions as it goes. Rerun with the same cache
and trace paths to resume. Use `--interpret-cache`, `--media-cache`, and `--traces` to keep
runs apart. Clear the relevant cache if changing the underlying campaign dataset.

## Evaluate a run

The evaluator rereads the source records at the cutoff and checks case coverage, model trace
provenance, eligible scopes, settlement, financial rounding, spending caps, guardrail
thresholds, forecasts, comparison arms, and test feasibility. It writes one verdict per case
to `code/evaluation/evaluation.md` and token and API cost totals to
`code/evaluation/usage_report.md`.

Historical arm metrics use the published delivery assignments. Comparisons that mix creative
changes or lack a suitable assignment support a contrast between full variants. Uplift
withholds a booking when it cannot verify a required placement cue. The report lists those
cases for visual review. Ollama model wording can vary by model build, version, and backend.
Local inference has no per-token API charge.

To reproduce the first worked request in a scratch directory, use a different output and
trace path. The worked plans are read only by the evaluator.

```powershell
python code/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --windows-ocr --output sample.csv --traces .campaign-cache/sample
python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --expected dataset/sample_output.csv --output sample.csv --traces .campaign-cache/sample --reports .campaign-cache/sample-report
```
