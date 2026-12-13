"""Evaluate generated campaign plans, evidence traces, and model usage."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence import ROOT, EvidenceStore, candidates, comparison_arms, csv_rows, template_fields
from media_evidence import apply_clearances, requires_inspection
from plan import allowances
from rules import allocate, can_book, projection, request_terms


def parse(row):
    decoded = {
        key: json.loads(value) if key.endswith("_json") else value
        for key, value in row.items()
    }
    decoded["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
    for name, entries in decoded.items():
        if name.endswith("_json") and (
            not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries)
        ):
            raise ValueError(f"{name} must contain an array of objects")
    return decoded


def key_of(row):
    return row["ad_variant_id"], row["scope"]["scope_id"]


def decimal_amount(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount != amount.quantize(Decimal(".01")):
        raise ValueError(f"Invalid USD amount: {value!r}")
    return amount


def expected_ids(request, brief, performance, creative, inspected):
    ids = {request["case_id"], brief["id"]}
    for name, key in (
        ("scopes", "scope_id"), ("deliveries", "delivery_id"), ("limits", "limit_id"),
        ("comparisons", "comparison_id"), ("segments", "segment_report_id"),
    ):
        ids.update(row[key] for row in performance[name])
    ids.update(row["report_id"] for row in performance["funnels"])
    for delivery in performance["deliveries"] + performance["peers"]:
        ids.add(delivery["delivery_id"])
        ids.update(delivery[kind]["report_id"] for kind in ("outcome", "secondary") if delivery[kind])
    ids.update(row["ad_id"] for row in performance["peers"])
    ids.update(row["ad"]["ad_id"] for row in inspected)
    if creative:
        ids.add(creative["ad"]["ad_id"])
    return ids


def check_decisions(request, row, grounded, terms, problems):
    budget = decimal_amount(request["budget_usd"])
    remaining = decimal_amount(row["unallocated_budget_usd"])
    scope_spend = defaultdict(Decimal)
    seen = set()
    for allocation in row["allocations_json"]:
        key = key_of(allocation)
        amount = decimal_amount(allocation["allocation_usd"])
        if key in seen or amount <= 0:
            problems.append(f"Invalid or duplicate allocation: {key}")
        seen.add(key)
        scope_spend[key[1]] += amount
        candidate = grounded.get(key)
        if not candidate or not can_book(candidate, terms):
            problems.append(f"Allocation lacks eligible, settled, guardrail-passing evidence: {key}")
            continue
        for spend, cap, label in (
            (amount, candidate["ad_cap_usd"], "ad spend or capacity"),
            (scope_spend[key[1]], candidate["scope_cap_usd"], "scope spend"),
        ):
            if cap is not None and spend > Decimal(str(cap)):
                problems.append(f"Allocation exceeds the {label} cap: {key}")
    if remaining < 0 or sum(scope_spend.values()) + remaining != budget:
        problems.append("Allocations and unallocated balance do not reconcile to the budget")
    if terms["shared_ads"]:
        shared_total = sum(decimal_amount(a["allocation_usd"]) for a in row["allocations_json"]
                           if a["ad_variant_id"] in terms["shared_ads"])
        if shared_total > decimal_amount(terms["shared_cap_usd"]):
            problems.append("Allocations exceed the latest signed shared cap")
    if terms["indivisible"]:
        if len(seen) > 1 or any(
            decimal_amount(a["allocation_usd"]) != decimal_amount(grounded[key_of(a)]["quote_usd"])
            for a in row["allocations_json"] if grounded.get(key_of(a), {}).get("quote_usd") is not None
        ):
            problems.append("A reservation is not the full quoted block")
    expected_allocations, expected_balance = allocate(request, grounded, terms)
    if row["allocations_json"] != expected_allocations or float(remaining) != expected_balance:
        problems.append("The funded split does not follow the verified ranking and booking limits")
    if not row["rationale"].strip():
        problems.append("The decision has no rationale")

    metrics = {}
    for metric in row["decision_metrics_json"]:
        key = key_of(metric)
        if key in metrics:
            problems.append(f"Duplicate decision metrics: {key}")
        metrics[key] = metric
        source = grounded.get(key)
        if not source or any(metric[name] != source[name] for name in ("primary", "secondary")):
            problems.append(f"Decision metrics do not match the cutoff reports: {key}")
            continue
        for field in ("spend_usd", "qualifying_outcomes", "secondary_numerator", "secondary_denominator"):
            if metric.get(field) != source[field]:
                problems.append(f"Underlying counts or spend disagree with delivery evidence: {key}")
                break
        projected = metric.get("projection")
        if projected is not None:
            priced = source["quote_usd"] if terms["indivisible"] else projected["spend_usd"]
            if priced is None or projected != projection(source, priced, request["objective"] == "net_value"):
                problems.append(f"Projected outcomes or net value disagree with the signed terms: {key}")
    if not seen.issubset(metrics):
        problems.append("Funded placements are missing decision metrics")


def check_reasoning(request, row, performance, creative, terms, problems):
    completed = comparison_arms(request, performance)
    analyzed = set()
    proposed = []
    for comparison in row["comparisons_json"]:
        status = comparison["status"]
        design = [comparison[field] for field in ("arms", "varied", "held_fixed")]
        if any(not isinstance(items, list) or not items
               or any(not isinstance(item, str) or not item.strip() for item in items) for items in design):
            problems.append("Comparison must identify its arms, changes, and fixed conditions")
        if status == "analyzed":
            comparison_id = comparison["comparison_id"]
            if comparison_id in analyzed:
                problems.append(f"Comparison appears twice: {comparison_id}")
            analyzed.add(comparison_id)
            arms = completed.get(comparison_id)
            reported = comparison.get("arm_metrics", [])
            filtered = [{key: arm.get(key) for key in arms[0]} for arm in reported] if arms else []
            if not arms or filtered != arms or comparison["arms"] != [arm["arm_id"] for arm in arms]:
                problems.append(f"Comparison arm measurements disagree with the published records: {comparison_id}")
            if not comparison.get("finding", "").strip():
                problems.append(f"Comparison is missing its finding: {comparison_id}")
        elif status == "proposed":
            proposed.append(comparison)
            if comparison["comparison_id"] is not None or len(comparison["arms"]) != 2 or not comparison.get("decision_rule", "").strip():
                problems.append("Proposed test must specify two arms and a decision rule")
            guardrail = request["secondary_metric"].replace("_", " ")
            if guardrail not in comparison["decision_rule"] or request["secondary_operator"] not in comparison["decision_rule"]:
                problems.append("Proposed test does not carry the client's guardrail into the switch rule")
        else:
            problems.append(f"Invalid comparison status: {status}")
    references = {item["source_id"] for item in row["evidence_refs_json"]}
    if analyzed != set(completed) or not analyzed.issubset(references):
        problems.append("A completed cutoff comparison or its citation is missing")
    estimate = allowances(request, performance, terms, row["unallocated_budget_usd"])
    if estimate and (not proposed or any(proposed[0].get(field) != expected for field, expected in estimate.items())):
        problems.append("Priced test is missing or its cost, headroom, or timing is inconsistent")
    if terms["zero_test_ad"] and proposed:
        current = [d for d in performance["deliveries"]
                   if d["ad_id"] == terms["zero_test_ad"]
                   and d["scope_id"] in {s["scope_id"] for s in performance["scopes"] if s["eligible"]}]
        if not current or any(not d["outcome"] or d["outcome"]["count"] is None for d in current) or sum(d["outcome"]["count"] for d in current) != 0:
            problems.append("A conditional creative test was proposed without a settled zero")
    frame_refs = {
        (creative["ad"]["ad_id"], frame["reference"], frame.get("segment_id", creative["ad"]["ad_id"]))
        for frame in creative["frames"]
    } if creative else set()
    for rec in row["creative_recommendations_json"]:
        intended_ad = rec["ad_variant_id"] or creative["ad"]["ad_id"] if creative else rec["ad_variant_id"]
        if creative and creative["frames"] and (intended_ad, rec["reference"], rec["source_id"]) not in frame_refs:
            problems.append("Creative change cites a frame that the agent did not inspect")
        if creative and not creative["frames"] and rec["source_id"] != creative["ad"]["ad_id"]:
            problems.append("Text recommendation does not cite the inspected catalog entry")
        if rec["source_id"] not in references or not rec["proposed_change"].strip():
            problems.append("Creative change is missing a citation or a description")
        if creative and rec.get("observed_media_text"):
            frame = next((item for item in creative["frames"] if item["reference"] == rec["reference"]), None)
            if not frame or rec["observed_media_text"] != frame["observation"]["exact_visible_text"]:
                problems.append("Creative detail disagrees with the recognized text in the cited frame")
            elif rec["element"] == "opening scene" and rec["observed_media_text"] not in rec["proposed_change"]:
                problems.append("Opening scene change omits the text read from the cited video frame")


def check_worked_example(row, expected, problems):
    actual = {key_of(a): decimal_amount(a["allocation_usd"]) for a in row["allocations_json"]}
    worked = {key_of(a): decimal_amount(a["allocation_usd"]) for a in expected["allocations_json"]}
    if actual != worked or row["unallocated_budget_usd"] != expected["unallocated_budget_usd"]:
        problems.append("Funded placements, amounts or balance differ from the worked plan")
    metrics = {key_of(metric): metric for metric in row["decision_metrics_json"]}
    for known in expected["decision_metrics_json"]:
        actual_metric = metrics.get(key_of(known))
        if not actual_metric:
            problems.append(f"Worked-plan metric evidence is missing: {key_of(known)}")
            continue
        for kind in ("primary", "secondary"):
            want, got = known[kind], actual_metric[kind]
            expected_value, value = want["value"], got["value"]
            values_match = (
                value is None and expected_value is None
                or value is not None and expected_value is not None
                and math.isclose(value, expected_value, rel_tol=0, abs_tol=.011)
            )
            if not values_match or any(got.get(field) != want.get(field) for field in ("status", "meets_limit")):
                problems.append(f"{kind} result differs from the worked plan: {key_of(known)}")
    expected_comparisons = {(c["status"], c["comparison_id"]) for c in expected["comparisons_json"]}
    actual_comparisons = {(c["status"], c["comparison_id"]) for c in row["comparisons_json"]}
    if not expected_comparisons.issubset(actual_comparisons):
        problems.append("A comparison from the worked plan is missing")
    for creative in expected["creative_recommendations_json"]:
        if not any(rec["ad_variant_id"] == creative["ad_variant_id"]
                   and rec["reference"] == creative["reference"] for rec in row["creative_recommendations_json"]):
            problems.append("No creative recommendation matches the worked plan's ad and timestamp")


def evaluate(store, request, row, trace, expected, interpreted):
    problems = []
    brief, performance = store.brief(request), store.performance(request)
    tools = {event["name"]: event["result"] for event in trace["tools"]}
    creative = tools.get("inspect_creative")
    inspected = tools.get("inspect_clearance", [])
    if trace["request"] != request or tools.get("retrieve_brief") != brief:
        problems.append("Trace does not contain the correct request and campaign brief")
    if tools.get("query_performance") != performance:
        problems.append("Traced evidence disagrees with a fresh read at the cutoff")
    if trace["decision"] != row:
        problems.append("The published row does not match the traced decision")
    batch = interpreted.get(trace.get("inference_batch"), {})
    if tools.get("interpret_request") is None or tools["interpret_request"] != batch.get(request["case_id"]):
        problems.append("Creative intent does not match a recorded model response for this case")
    terms = request_terms(request)
    if tools.get("request_terms") != terms:
        problems.append("Traced booking terms differ from the request")
    cited = {reference["source_id"] for reference in row["evidence_refs_json"]}
    allowed = expected_ids(request, brief, performance, creative, inspected)
    if not cited or cited - allowed:
        problems.append(f"Empty or invalid evidence citations: {sorted(cited - allowed)}")
    funded = {key_of(allocation) for allocation in row["allocations_json"]}
    required = {request["case_id"], brief["id"], *(scope_id for _, scope_id in funded)}
    for delivery in performance["deliveries"]:
        if (delivery["ad_id"], delivery["scope_id"]) in funded:
            required.add(delivery["delivery_id"])
            required.update(delivery[name]["report_id"] for name in ("outcome", "secondary") if delivery[name])
    if required - cited:
        problems.append(f"Missing citations for funded decisions: {sorted(required - cited)}")
    grounded = candidates(request, performance)
    by_pair = {(item["ad"]["ad_id"], item["scope_id"]): item for item in inspected}
    limits = {(record["ad_id"], record["scope_id"]): record for record in performance["limits"]
              if requires_inspection(record["reason"])}
    catalog = {ad["ad_id"]: ad for ad in performance["ads"]}
    if set(by_pair) != set(limits):
        problems.append("A signed creative placement was neither inspected nor accounted for")
    else:
        for pair, item in by_pair.items():
            source = catalog[pair[0]]
            if (item["approved_requirement"] != limits[pair]["reason"]
                or any(item["ad"][key] != source[key] for key in ("ad_copy", "cta", "media_path"))
                or item["ad"]["media_path"] and not item["frames"]):
                problems.append(f"Creative evidence does not match the served ad or signed approval: {pair}")
    apply_clearances(grounded, by_pair)
    check_decisions(request, row, grounded, terms, problems)
    check_reasoning(request, row, performance, creative, terms, problems)
    if expected:
        check_worked_example(row, expected, problems)
    withheld = [f"{pair[0]}/{pair[1]}" for pair, item in grounded.items()
                if item.get("clearance", {}).get("status") == "unverified"]
    return problems, withheld


def write_reports(report_dir, verdicts, calls):
    report_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(not issues for _, issues, _, _ in verdicts)
    visual_review = sum(bool(withheld) for _, _, _, withheld in verdicts)
    report = ["# Campaign agent evaluation", "", f"{passed}/{len(verdicts)} cases passed.", "",
              f"{visual_review} cases withheld at least one placement because its signed visual cue was unverified.", "",
              "| Case | Verdict | Checks or findings |", "| --- | --- | --- |"]
    for case_id, issues, worked, withheld in verdicts:
        summary = ". ".join(issues) if issues else "Evidence trace, allocations, metrics, and comparison structure verified"
        if not issues and worked:
            summary += ". Allocations, metrics, comparisons, and creative timestamp agree with the worked plan"
        if withheld:
            summary += f". Visual cue unverified for {', '.join(withheld)}"
        report.append(f"| {case_id} | {'FAIL' if issues else 'PASS'} | {summary.replace('|', '/')} |")
    report.extend(["", "Verdicts cover the local checks listed above. Subjective creative quality requires human review."])
    (report_dir / "evaluation.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")

    by_model = defaultdict(lambda: [0, 0, 0])
    for call in calls:
        model = by_model[call["provider"], call["model"]]
        model[0] += 1
        model[1] += call["input_tokens"]
        model[2] += call["output_tokens"]
    usage = ["# Model usage", "", f"Requests evaluated: {len(verdicts)}", "",
             "| Provider | Model | Calls | Input tokens | Output tokens | Estimated API cost |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for (provider, model), (count, input_tokens, output_tokens) in sorted(by_model.items()):
        usage.append(f"| {provider} | {model} | {count} | {input_tokens} | {output_tokens} | $0.00 |")
    total = sum(call["input_tokens"] + call["output_tokens"] for call in calls)
    usage.extend(["", f"- Total tokens: {total}", f"- Tokens per request: {total / len(verdicts):.2f}",
                  "- Estimated total API cost: $0.00", "- Estimated API cost per request: $0.00",
                  "- The Ollama model runs locally. The estimate covers API charges.",
                  "- Usage is counted once per accepted interpretation batch."])
    (report_dir / "usage_report.md").write_text("\n".join(usage) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument("--traces", type=Path, default=ROOT / "code/traces")
    parser.add_argument("--reports", type=Path, default=ROOT / "code/evaluation")
    parser.add_argument("--expected", type=Path, help="Optional worked sample CSV, used by the evaluator only")
    args = parser.parse_args()
    requests = {
        row["case_id"]: row for row in csv_rows(args.requests or args.dataset / "marketing_requests.csv")
        if args.case is None or row["case_id"] == args.case
    }
    if not requests:
        parser.error("No request matched the filter")
    with args.output.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != template_fields(args.dataset):
            parser.error("Output header differs from the supplied template")
        rows = list(reader)
    plans = {row["case_id"]: row for row in rows}
    if set(plans) != set(requests) or len(plans) != len(rows):
        parser.error("Output case coverage differs from the requested cases or contains duplicates")
    examples = {row["case_id"]: row for row in csv_rows(args.expected)} if args.expected else {}
    store = EvidenceStore(args.dataset)
    verdicts, calls = [], []
    traces, read_errors = {}, {}
    for case_id, request in requests.items():
        try:
            traces[case_id] = json.loads((args.traces / f"{case_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            read_errors[case_id] = str(exc)
    interpreted = defaultdict(dict)
    seen_batches = set()
    for trace in traces.values():
        batch_id = trace.get("inference_batch")
        if batch_id in seen_batches or not trace.get("model_calls"):
            continue
        seen_batches.add(batch_id)
        for call in trace.get("model_calls", []):
            calls.append(call)
            if call.get("stage") != "interpret_request":
                continue
            try:
                model_results = json.loads(call["response"])["results"]
                interpreted[batch_id].update((item["id"], item) for item in model_results)
            except (ValueError, KeyError, TypeError):
                continue
    for case_id, request in requests.items():
        withheld = []
        try:
            if case_id in read_errors:
                raise ValueError(read_errors[case_id])
            expected = parse(examples[case_id]) if case_id in examples else None
            issues, withheld = evaluate(store, request, parse(plans[case_id]), traces[case_id], expected, interpreted)
        except (OSError, ValueError, TypeError, KeyError, InvalidOperation) as exc:
            issues = [f"Invalid output or trace: {exc}"]
        verdicts.append((case_id, issues, case_id in examples, withheld))
    write_reports(args.reports, verdicts, calls)
    failed = sum(bool(issues) for _, issues, _, _ in verdicts)
    print(f"{len(verdicts) - failed}/{len(verdicts)} cases passed. Reports: {args.reports}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
