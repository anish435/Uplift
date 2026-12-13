# Campaign planning agent

The first vertical slice runs HackerRank's worked Starbucks request, `case_01`. It reads the
supplied CSV and campaign brief, queries local SQLite snapshots at the cutoff, and sends frames
from the linked video to a local Ollama vision model. A second model call ranks bookings and
explains the available comparison and follow-up test. Python calculates the published metrics,
limits rollout to supported bookings, and writes the official CSV columns.

## Run the worked request

Use Python 3.11 or later and a running Ollama server with `gemma4:e4b` installed. From the repository root:

```powershell
python -m pip install -r code/requirements.txt
ollama pull gemma4:e4b
python code/main.py --requests dataset/sample_marketing_requests.csv --case case_01
python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --expected dataset/sample_output.csv
```

The agent writes `output.csv` and `code/traces/case_01.json`. The evaluator writes
`code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Pass `--output`,
`--traces`, or `--reports` to keep runs apart. Use `--ollama-url` or
`CAMPAIGN_OLLAMA_URL` for a different endpoint and `--model` or `CAMPAIGN_MODEL` for
a different Ollama model that supports structured JSON. If GPU video inference fails,
rerun with `--vision-cpu` or use `--vision-model` to select a separate vision model.

The evaluator rereads the inputs, checks the traced evidence and generated row, verifies budget,
eligibility, rate limits and both comparison arms, and compares the sample's decision with the
worked plan when given `--expected`. The agent does not load worked plans. The trace records
model samples, token counts, source rows and the final decision. Model wording may vary across
Ollama versions and model builds. Local execution incurs no per-token API charges.

This sample checks a single campaign request. The scored requests also include more specialized
scenarios, such as custom value terms, priced tests, peer benchmarking and new creative briefs.
Those paths need their own implementation and evaluation before a submission run.
