# Campaign planning agent

The first implementation runs HackerRank's worked Starbucks request, `case_01`. It reads the
supplied CSV and campaign brief, queries local SQLite snapshots at the cutoff, and inspects a
frame from the linked video. A local Ollama model ranks bookings and explains the comparison
and follow-up test. Python calculates the metrics, limits rollout to supported bookings, and
writes the official CSV columns.

## Run the worked request

Use Python 3.11 or later and a running Ollama server. From the repository root on Windows:

```powershell
python -m pip install -r code/requirements.txt
ollama pull llama3.2
python code/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --windows-ocr --model llama3.2
python code/evaluation/main.py --requests dataset/sample_marketing_requests.csv --case case_01 --expected dataset/sample_output.csv
```

The agent writes `output.csv` and `code/traces/case_01.json`. The evaluator writes
`code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Pass `--output`,
`--traces`, or `--reports` to keep runs apart. Use `--ollama-url` or
`CAMPAIGN_OLLAMA_URL` for a different endpoint and `--model` or `CAMPAIGN_MODEL` for
a different Ollama model that supports structured JSON. The sample command uses built-in
Windows OCR to read visible text from the video. On other platforms, omit `--windows-ocr`
and select an installed vision model with `--vision-model`.

The evaluator rereads the inputs, checks the traced evidence and generated row, verifies budget,
eligibility, rate limits and both comparison arms, and compares the sample's decision with the
worked plan when given `--expected`. The agent does not load worked plans. The trace records
model responses, token counts, source rows and the final decision. Model wording may vary across
Ollama versions and model builds. Local execution incurs no per-token API charges.

This sample checks a single campaign request. The scored requests also include more specialized
scenarios, such as custom value terms, priced tests, peer benchmarking and new creative briefs.
Those paths need their own implementation and evaluation before a submission run.
