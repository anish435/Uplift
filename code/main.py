"""Run the campaign agent and write the official CSV schema and per-case traces."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from evidence import ROOT, EvidenceStore, csv_rows, template_fields
from interpret import interpret_all, write_json
from media_evidence import MediaReader
from model import Ollama
from plan import plan_case


def write_output(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                if key.endswith("_json") else value for key, value in row.items()
            })
    temporary.replace(path)


def materialize(store, requests, interpretations, traces, media, workers):
    traces.mkdir(parents=True, exist_ok=True)
    modules = ("main.py", "plan.py", "evidence.py", "rules.py", "media_evidence.py", "model.py")
    version = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in modules)).hexdigest()

    def render(request):
        case_id = request["case_id"]
        intent = interpretations[case_id]
        trace_file = traces / f"{case_id}.json"
        key = hashlib.sha256(json.dumps([version, intent, media.use_ocr], sort_keys=True).encode()).hexdigest()
        if trace_file.exists():
            previous = json.loads(trace_file.read_text(encoding="utf-8"))
            if previous.get("render_key") == key and previous["request"] == request:
                return previous["decision"]
        row, trace = plan_case(request, store, intent, media)
        trace["render_key"] = key
        write_json(trace_file, trace)
        return row

    rows = {}
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(render, request): request["case_id"] for request in requests}
        for idx, future in enumerate(as_completed(futures), 1):
            case_id = futures[future]
            try:
                rows[case_id] = future.result()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                errors.append(f"{case_id}: {type(exc).__name__}: {exc}")
            if idx % 25 == 0 or idx == len(requests):
                print(f"Rendered {len(rows)}/{len(requests)} plans ({len(errors)} errors)", flush=True)
    if errors:
        raise RuntimeError("Failed to render the complete dataset:\n" + "\n".join(errors))
    return [rows[request["case_id"]] for request in requests]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument("--traces", type=Path, default=ROOT / "code/traces")
    parser.add_argument("--interpret-cache", type=Path, default=ROOT / ".campaign-cache/intent")
    parser.add_argument("--media-cache", type=Path, default=ROOT / ".campaign-cache/media")
    parser.add_argument("--ollama-url", default=os.getenv("CAMPAIGN_OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--model", default=os.getenv("CAMPAIGN_MODEL", "llama3.2"))
    parser.add_argument("--batch-size", type=int, default=5, choices=range(1, 9))
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--windows-ocr", action="store_true", help="Use Windows OCR for text visible in media")
    args = parser.parse_args()
    requests = csv_rows(args.requests or args.dataset / "marketing_requests.csv")
    selected = [request for request in requests if args.case is None or request["case_id"] == args.case]
    if not selected:
        parser.error("No request matched the filter")
    if len({row["case_id"] for row in selected}) != len(selected):
        parser.error("Request IDs must be unique")
    store = EvidenceStore(args.dataset)
    model = Ollama(args.ollama_url, args.model)
    interpretations = interpret_all(store, selected, model, args.interpret_cache, args.batch_size)
    media = MediaReader(args.dataset.resolve(), args.media_cache, args.windows_ocr)
    rows = materialize(store, selected, interpretations, args.traces, media, args.workers)
    write_output(args.output, template_fields(args.dataset), rows)
    print(f"Wrote {len(rows)} plan(s) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
