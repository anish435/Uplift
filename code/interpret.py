"""Interpret creative requests in small local-model batches and checkpoint the results."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from evidence import ROOT, EvidenceStore, csv_rows
from model import Ollama, STRING, array_schema, object_schema


PROMPT = """Extract creative intent for each supplied ad buying question. Keep the same order
and copy the exact id. Goal and performance calculations are handled by another tool.
Use kind='test' only for an explicitly requested future comparison, kind='new' for a
requested new creative, kind='edit' for a requested creative change without a test, otherwise
kind='none'. A question about a finished test alone is 'none'. Use the concrete requested
change in change (up to 12 words). If only a general new test is requested, suggest one
specific change grounded in the supplied ad copy. Use target only for an explicitly named
ad ID. Use empty strings for missing values. Do not add metrics, reasons, or approval claims.
Return one compact results list, one object per input, then stop."""

SCHEMA = object_schema(results=array_schema(object_schema(
    id=STRING,
    kind={**STRING, "enum": ["none", "test", "new", "edit"]},
    change=STRING,
    target=STRING,
)))


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def item_for(store, request):
    performance = store.performance(request)
    seen = {delivery["ad_id"] for delivery in performance["deliveries"]}
    ads = []
    if any(word in request["question"].lower() for word in
           ("test", "copy", "opening", "next creative", "refresh", "edit", "headline", "new ad")):
        ads = [[ad["ad_id"], (ad["ad_copy"] or "")[:100]] for ad in performance["ads"] if ad["ad_id"] in seen]
    return {"id": request["case_id"], "question": request["question"], "ads": ads[:5]}


def checkpoint_key(items, model_name):
    content = json.dumps([PROMPT, SCHEMA, model_name, items], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:24]


def ask_group(model, items, directory):
    key = checkpoint_key(items, model.model)
    path = directory / f"{key}.json"
    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["inputs"] == items:
                return saved["results"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    ids = [item["id"] for item in items]
    item_schema = object_schema(
        id={**STRING, "enum": ids},
        kind=SCHEMA["properties"]["results"]["items"]["properties"]["kind"],
        change=STRING,
        target=STRING,
    )
    schema = object_schema(results={**array_schema(item_schema), "minItems": len(items), "maxItems": len(items)})
    first_call = len(model.calls)
    try:
        response = model.ask("interpret_request", PROMPT, items, schema, max_tokens=85 * len(items) + 45)
        if sorted(row["id"] for row in response["results"]) != sorted(ids):
            raise ValueError("model response has missing or duplicate case IDs")
    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
        if len(items) > 1:
            print(f"Retrying {ids[0]}–{ids[-1]} in smaller batches ({type(exc).__name__})", flush=True)
            middle = len(items) // 2
            return ask_group(model, items[:middle], directory) + ask_group(model, items[middle:], directory)
        last_error = exc
        for delay in (1, 3):
            time.sleep(delay)
            try:
                response = model.ask("interpret_request", PROMPT, items, schema, max_tokens=180)
                if [row["id"] for row in response["results"]] == ids:
                    break
            except (RuntimeError, ValueError, KeyError, TypeError) as retry:
                last_error = retry
        else:
            raise RuntimeError(f"Could not interpret {ids[0]}") from last_error
    usage = model.calls[first_call:]
    results = [
        {"intent": row, "batch": key, "model_calls": usage if row["id"] == ids[0] else []}
        for row in response["results"]
    ]
    write_json(path, {"inputs": items, "results": results})
    return results


def interpret_all(store, requests, model, directory, batch_size=5):
    directory.mkdir(parents=True, exist_ok=True)
    cached = {}
    for path in directory.glob("*.json"):
        if path.stem == "results":
            continue
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            items = saved["inputs"]
            if checkpoint_key(items, model.model) != path.stem:
                continue
            results = {result["intent"]["id"]: result for result in saved["results"]}
            for item in items:
                cached[item["id"]] = item, results[item["id"]]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    index = {}
    for start in range(0, len(requests), batch_size):
        items = [item_for(store, request) for request in requests[start:start + batch_size]]
        needed = []
        for item in items:
            cached_item, result = cached.get(item["id"], (None, None))
            if item == cached_item:
                index[item["id"]] = result
            else:
                needed.append(item)
        for result in ask_group(model, needed, directory) if needed else ():
            index[result["intent"]["id"]] = result
        if (start + batch_size) % 25 == 0 or len(index) == len(requests):
            print(f"Interpreted {len(index)}/{len(requests)} requests", flush=True)
    batches = {result["batch"]: result["model_calls"] for _, result in cached.values() if result["model_calls"]}
    batches.update({entry["batch"]: entry["model_calls"] for entry in index.values() if entry["model_calls"]})
    for case_id, entry in index.items():
        index[case_id] = {**entry, "model_calls": batches.get(entry["batch"], entry["model_calls"])}
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--batch-size", type=int, default=5, choices=range(1, 9))
    args = parser.parse_args()
    store = EvidenceStore(args.dataset)
    requests = csv_rows(args.requests or args.dataset / "marketing_requests.csv")
    results = interpret_all(store, requests, Ollama(args.ollama_url, args.model), args.cache, args.batch_size)
    write_json(args.cache / "results.json", results)


if __name__ == "__main__":
    main()
