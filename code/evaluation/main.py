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
from evidence import ROOT, EvidenceStore, can_fund, candidates, comparison_arms, csv_rows, template_fields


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


def expected_ids(request, brief, performance, creative):
    ids = {request["case_id"], brief["id"]}
    for name, key in (
        ("scopes", "scope_id"), ("deliveries", "delivery_id"), ("limits", "limit_id"),
        ("comparisons", "comparison_id"), ("segments", "segment_report_id"),
    ):
        ids.update(row[key] for row in performance[name])
    for delivery in performance["deliveries"]:
        ids.update(delivery[kind]["report_id"] for kind in ("outcome", "secondary") if delivery[kind])
    if creative:
        ids.add(creative["ad"]["ad_id"])
    return ids


def check_decisions(request, row, grounded, problems):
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
        if not candidate or not can_fund(candidate):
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
    if not seen.issubset(metrics):
        problems.append("Funded placements are missing decision metrics")


def check_reasoning(request, row, performance, creative, problems):
    completed = comparison_arms(request, performance)
    analyzed = set()
    for comparison in row["comparisons_json"]:
        status = comparison["status"]
        design = [comparison[field] for field in ("arms", "varied", "held_fixed")]
        if any(not isinstance(items, list) or not items
               or any(not isinstance(item, str) or not item.strip() for item in items) for items in design):
            problems.append("Comparison must identify its arms, changes, and fixed conditions")
        if status == "analyzed":
            comparison_id = comparison["comparison_id"]
            analyzed.add(comparison_id)
            arms = completed.get(comparison_id)
            if not arms or comparison.get("arm_metrics") != arms or comparison["arms"] != [arm["arm_id"] for arm in arms]:
                problems.append(f"Comparison arm measurements disagree with the published records: {comparison_id}")
            if not comparison.get("finding", "").strip():
                problems.append(f"Comparison is missing its finding: {comparison_id}")
        elif status == "proposed":
            if comparison["comparison_id"] is not None or len(comparison["arms"]) != 2 or not comparison.get("decision_rule", "").strip():
                problems.append("Proposed test must specify two arms and a decision rule")
        else:
            problems.append(f"Invalid comparison status: {status}")
    references = {item["source_id"] for item in row["evidence_refs_json"]}
    if not analyzed.issubset(references):
        problems.append("Analyzed comparisons are missing source IDs")
    frame_refs = {
        (creative["ad"]["ad_id"], frame["reference"], frame.get("segment_id", creative["ad"]["ad_id"]))
        for frame in creative["frames"]
    } if creative else set()
    for rec in row["creative_recommendations_json"]:
        if (rec["ad_variant_id"], rec["reference"], rec["source_id"]) not in frame_refs:
            problems.append("Creative change cites a frame that the agent did not inspect")
        if rec["source_id"] not in references or not rec["proposed_change"].strip():
            problems.append("Creative change is missing a citation or a description")
        if creative and creative["method"] == "windows_ocr":
            frame = next((item for item in creative["frames"] if item["reference"] == rec["reference"]), None)
            if frame and frame.get("at"):
                quote = frame["observation"]["exact_visible_text"]
                if quote and quote not in rec["proposed_change"]:
                    problems.append("Creative change omits the text read from the cited video frame")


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


def evaluate(store, request, row, trace, expected):
    problems = []
    brief, performance = store.brief(request), store.performance(request)
    tools = {event["name"]: event["result"] for event in trace["tools"]}
    creative = tools.get("inspect_creative")
    if trace["request"] != request or tools.get("retrieve_brief") != brief:
        problems.append("Trace does not contain the correct request and campaign brief")
    if tools.get("query_performance") != performance:
        problems.append("Traced evidence disagrees with a fresh read at the cutoff")
    if trace["decision"] != row:
        problems.append("The published row does not match the traced decision")
    stages = {call["stage"] for call in trace["model_calls"]}
    if "plan" not in stages or creative and creative["method"] == "ollama" and "inspect_creative" not in stages:
        problems.append("Trace is missing a required model call")
    cited = {reference["source_id"] for reference in row["evidence_refs_json"]}
    allowed = expected_ids(request, brief, performance, creative)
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
    check_decisions(request, row, candidates(request, performance), problems)
    check_reasoning(request, row, performance, creative, problems)
    if expected:
        check_worked_example(row, expected, problems)
    return problems


def write_reports(report_dir, verdicts, calls):
    report_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(not issues for _, issues, _ in verdicts)
    report = ["# Campaign agent evaluation", "", f"{passed}/{len(verdicts)} cases passed.", "",
              "| Case | Verdict | Checks or findings |", "| --- | --- | --- |"]
    for case_id, issues, worked in verdicts:
        summary = "; ".join(issues) if issues else "Evidence trace, allocations, metrics, and comparison structure verified"
        if not issues and worked:
            summary += ". Allocations, metrics, comparisons, and creative timestamp agree with the worked plan"
        report.append(f"| {case_id} | {'FAIL' if issues else 'PASS'} | {summary.replace('|', '/')} |")
    report.extend(["", "Free-text claims and visually inferred details still require review."])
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
                  "- The Ollama model runs locally. The estimate covers API charges."])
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
    for case_id, request in requests.items():
        try:
            trace = json.loads((args.traces / f"{case_id}.json").read_text(encoding="utf-8"))
            calls.extend(trace["model_calls"])
            expected = parse(examples[case_id]) if case_id in examples else None
            issues = evaluate(store, request, parse(plans[case_id]), trace, expected)
        except (OSError, ValueError, TypeError, KeyError, InvalidOperation) as exc:
            issues = [f"Invalid output or trace: {exc}"]
        verdicts.append((case_id, issues, case_id in examples))
    write_reports(args.reports, verdicts, calls)
    failed = sum(bool(issues) for _, issues, _ in verdicts)
    print(f"{len(verdicts) - failed}/{len(verdicts)} cases passed. Reports: {args.reports}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
