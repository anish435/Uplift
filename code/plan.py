"""Construct a campaign plan from cutoff evidence and model-interpreted creative intent."""

import re
from collections import defaultdict
from decimal import Decimal, ROUND_FLOOR

from evidence import OPERATORS, candidates, comparison_arms
from media_evidence import CREATIVE_ORDER, apply_clearances, facts_by_variant
from model import timestamp
from rules import allocate, can_book, projection, request_terms, test_inventory, usd


def cite_sources(request, brief, performance):
    sources = {}

    def cite(source, detail):
        sources[source] = {"source_id": source, "detail": detail}

    cite(request["case_id"], f"Cutoff {request['as_of']}. Available rollout budget ${request['budget_usd']}. "
         f"Guardrail {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%.")
    cite(brief["id"], "Campaign brief and qualifying outcome definition.")
    for row in performance["scopes"]:
        room = f"${row['max_spend_usd']:g} cap" if row["max_spend_usd"] is not None else "no listed scope cap"
        cite(row["scope_id"], f"{row['region'] or row['country']}, {row['audience']}, {row['channel']}. "
             f"{'Eligible' if row['eligible'] else 'Ineligible'} for the current request. {room}.")
    for row in performance["deliveries"] + performance["peers"]:
        cite(row["delivery_id"], f"{row['ad_id']} served in {row['scope_id']} on {row['delivery_date']}. "
             f"${row['spend_usd']:.2f} spend, {row['impressions']} impressions and {row['clicks']} clicks.")
        if row.get("brand"):
            cite(row["ad_id"], f"{row['brand']} peer catalog copy: {row['ad_copy'] or '(unavailable)'}")
        for name in ("outcome", "secondary"):
            report = row[name]
            if not report:
                continue
            if name == "outcome":
                measured = str(report["count"]) if report["count"] is not None else None
            else:
                measured = f"{report['numerator']}/{report['denominator']}" if report["numerator"] is not None else None
            detail = measured if measured is not None else (
                f"pending until {report['settles_on']}" if report["settles_on"] else "unavailable"
            )
            cite(report["report_id"], f"{report.get('event') or report['metric']}: {detail}.")
    for row in performance["funnels"]:
        detail = row["count"] if row["count"] is not None else "unavailable at cutoff"
        cite(row["report_id"], f"{row['delivery_id']} funnel event {row['event']}: {detail}.")
    for row in performance["limits"]:
        cite(row["limit_id"], row["reason"])
    return sources, cite


def analyzed_tests(request, performance, cite):
    descriptions = defaultdict(list)
    for row in performance["comparisons"]:
        descriptions[row["comparison_id"]].append(row)
    ads = {ad["ad_id"]: ad for ad in performance["ads"]}
    deliveries = {d["delivery_id"]: d for d in performance["deliveries"]}
    segments = defaultdict(list)
    for row in performance["segments"]:
        segments[row["delivery_id"]].append(row)
    output = []
    for test, results in comparison_arms(request, performance).items():
        rows = descriptions[test]
        arms = []
        for summary in results:
            variants = [ads[deliveries[d]["ad_id"]] for d in summary["delivery_ids"] if d in deliveries]
            windows = [segment for d in summary["delivery_ids"] for segment in segments[d]]
            arms.append({
                **summary, "ad_variant_ids": sorted({ad["ad_id"] for ad in variants}),
                "served_window_ms": [min(s["segment_start_ms"] for s in windows), max(s["segment_end_ms"] for s in windows)]
                if windows else None,
            })
        variants = [ads[ad_id] for arm in arms for ad_id in arm["ad_variant_ids"]]
        varied = list(dict.fromkeys(row["changed_element"] for row in rows if row["changed_element"]))
        if len({variant["ad_copy"] for variant in variants}) > 1:
            varied.append("The served body copy differs.")
        if len({variant["cta"] for variant in variants}) > 1:
            varied.append("The catalog CTA differs.")
        if len({variant["media_path"] for variant in variants}) > 1:
            varied.append("The served media asset differs.")
        if len({tuple(arm["served_window_ms"] or ()) for arm in arms}) > 1:
            varied.append("The served playback window differs.")
        findings = []
        for arm in arms:
            primary, secondary = arm["primary"], arm["secondary"]
            result = {True: "passes", False: "fails", None: secondary["status"]}[secondary["meets_limit"]]
            metric_value = f"{primary['value']:g} {primary['unit']}" if primary["value"] is not None else primary["status"]
            rate = (f"{secondary['value']:g}% ({arm['secondary_numerator']}/{arm['secondary_denominator']})"
                    if secondary["value"] is not None else secondary["status"])
            window = arm["served_window_ms"]
            clip = f", served {timestamp(window[0])}–{timestamp(window[1])}" if window else ""
            findings.append(f"{arm['arm_id']} ({', '.join(arm['ad_variant_ids'])}{clip}): "
                            f"${arm['spend_usd']:g} spend, {arm['qualifying_outcomes']} qualifying outcomes, "
                            f"{metric_value}, guardrail {rate} ({result}).")
        changes_count = sum(len({variant[key] for variant in variants}) > 1 for key in ("ad_copy", "cta", "media_path"))
        changes_count += len({tuple(arm["served_window_ms"] or ()) for arm in arms}) > 1
        randomized = all(bool(re.search(r"random|randomly", row["assignment_method"] or "", re.I)) for row in rows)
        same_design = changes_count <= 1 and randomized and not any(
            re.search(r"not random|not assigned|not comparable|overlap|unequal prior|self.select", row["assignment_method"] or "", re.I)
            for row in rows
        )
        findings.append(
            "Use the arm contrast for this assigned audience and placement."
            if same_design else "Use this as a full-variant comparison. It cannot isolate a single creative change."
        )
        output.append({
            "status": "analyzed", "comparison_id": test, "arms": [arm["arm_id"] for arm in arms],
            "varied": varied or ["The recorded variants differ."],
            "held_fixed": list(dict.fromkeys(row["held_fixed"] for row in rows if row["held_fixed"]))
            or ["The published design lists no verified fixed conditions."],
            "finding": " ".join(findings), "arm_metrics": arms,
        })
        cite(test, "Published design, assignment method, and both arm delivery references.")
    return output


def assess_benchmark(request, performance):
    explicit = set(performance["requested_delivery_ids"])
    known = performance["peers"] + [d for d in performance["deliveries"] if d["delivery_id"] in explicit]
    scopes = {s["scope_id"]: s for s in performance["scopes"]}
    local = [d for d in performance["deliveries"] if scopes[d["scope_id"]]["eligible"]]
    assessments = []
    for peer in known:
        scope = scopes.get(peer["scope_id"], peer)
        mismatches = []
        for field in ("region", "audience", "platform", "channel", "language"):
            if local and scope.get(field) not in {scopes[d["scope_id"]].get(field) for d in local}:
                mismatches.append(field)
        if not peer["outcome"] or peer["outcome"]["count"] is None:
            mismatches.append("settled qualifying outcome")
        if not peer["secondary"] or peer["secondary"]["numerator"] is None:
            mismatches.append("settled guardrail")
        same_window = any(d["delivery_date"] == peer["delivery_date"] for d in local)
        if not same_window:
            mismatches.append("delivery window")
        if scope.get("eligible") == 0:
            mismatches.append("current booking eligibility")
        label = peer.get("brand", peer["ad_id"])
        ctr = 100 * peer["clicks"] / peer["impressions"] if peer["impressions"] else None
        engagement = f" observed CTR {ctr:.2f}%." if ctr is not None else " has no defined CTR."
        conclusion = (f"Do not set a client benchmark from it because {', '.join(mismatches)} differ or are unsupported."
                      if mismatches else "Use the comparable historical rate as context and retain the client guardrail.")
        assessments.append(f"{label} {peer['delivery_id']}{engagement} {conclusion}")
    missing = explicit - {d["delivery_id"] for d in known}
    for ref in sorted(missing):
        assessments.append(f"No usable {ref} extract was visible for this campaign at {request['as_of']}.")
    return assessments


def metric_rows(request, by_pair, allocations, terms):
    booking_prices = {(row["ad_variant_id"], row["scope"]["scope_id"]): row["allocation_usd"] for row in allocations}
    output = []
    for (ad, scope), item in by_pair.items():
        row = {
            "ad_variant_id": ad, "scope": {"scope_id": scope}, "primary": item["primary"],
            "secondary": item["secondary"], "spend_usd": item["spend_usd"],
            "qualifying_outcomes": item["qualifying_outcomes"],
            "secondary_numerator": item["secondary_numerator"],
            "secondary_denominator": item["secondary_denominator"],
        }
        if item["settles_on"]:
            row["settles_on"] = item["settles_on"]
        if item["unit_contribution_usd"] is not None and item["measured_spend_usd"]:
            row["net_value_per_historical_dollar"] = round(item["primary"]["value"] / item["measured_spend_usd"], 4) if item["primary"]["value"] is not None else None
            row["unit_contribution_after_incentive_usd"] = item["unit_contribution_usd"]
        price = item["quote_usd"] if terms["indivisible"] else booking_prices.get((ad, scope))
        wants_forecast = terms["indivisible"] or re.search(r"\bproject|\bforecast|\bexpected|\bextrapolat", request["question"], re.I)
        if price is not None and wants_forecast and item["primary"]["status"] == "confirmed":
            row["projection"] = projection(item, price, request["objective"] == "net_value")
        if item.get("clearance"):
            row["creative_clearance"] = item["clearance"]["status"]
        output.append(row)
    return output


def comparison_rule(request):
    objective = {
        "cost_per_outcome": f"lowers the cost per {request['success_event'].replace('_', ' ')}",
        "max_confirmed_outcomes": f"increases {request['success_event'].replace('_', ' ')} at equal spend",
        "net_value": "increases net contribution after media and applicable incentives",
    }[request["objective"]]
    guardrail = request["secondary_metric"].replace("_", " ")
    return (f"Switch only after both arms have settled if the treatment {objective} "
            f"and {guardrail} is {request['secondary_operator']} {request['secondary_limit_pct']}%.")


def allowances(request, performance, terms, balance):
    limit_id, slots = test_inventory(performance["limits"], request, balance)
    if slots:
        feasible = [slot for slot in slots if all(slot[k] for k in ("fits_inventory", "fits_budget", "fits_deadline"))]
        selected = max(feasible, key=lambda slot: slot["maximum_per_arm_by_deadline"]) if feasible else None
        nearest = selected or min(slots, key=lambda slot: (not slot["fits_deadline"], slot["estimated_cost_usd"]))
        return {
            "estimated_cost_usd": nearest["estimated_cost_usd"], "available_for_test_usd": balance,
            "fits_budget": nearest["fits_budget"], "fits_deadline": nearest["fits_deadline"],
            "test_slots": slots, "selected_slot": selected["slot"] if selected else None, "source_id": limit_id,
        }
    if terms["test_media_per_arm_usd"] is None:
        return {}
    fee, per_arm = usd(terms["test_setup_usd"]), usd(terms["test_media_per_arm_usd"])
    available = usd(balance)
    total = 2 * per_arm + fee
    return {
        "estimated_cost_usd": float(total), "available_for_test_usd": balance,
        "fits_budget": total <= available, "media_per_arm_usd": float(per_arm),
        "setup_fee_usd": float(fee), "max_affordable_per_arm_usd": float(usd(max(Decimal(0), available - fee) / 2)),
        "shortfall_usd": float(max(Decimal(0), total - available)),
    }


def follow_up(request, performance, by_pair, allocations, intent, terms, balance, observations, reader, cite):
    question = request["question"]
    legal_pairs = [(row["ad_variant_id"], row["scope"]["scope_id"]) for row in allocations]
    zero_ad = terms["zero_test_ad"]
    if zero_ad and not any(
        pair[0] == zero_ad and item["eligible"] and item["qualifying_outcomes"] == 0
        for pair, item in by_pair.items()
    ):
        return [], [], None, "Defer the requested follow-up. No eligible current cohort has a confirmed zero."
    estimates = allowances(request, performance, terms, balance)
    test_requested = bool(
        zero_ad or terms["draft_test"] or estimates or intent["kind"] == "test"
        or re.search(r"propose (?:one |a )?(?:follow-up|single|controlled)|controlled (?:follow-up|test)|"
                     r"future test|next A/B|A/B test|testable sentence|one follow-up", question, re.I)
    )
    debate = bool((test_requested or intent["kind"] in ("new", "edit") or CREATIVE_ORDER.search(question))
                  and not re.search(r"only analyze the completed|do not (?:propose|run|suggest) a test", question, re.I))
    if not debate and not observations:
        return [], [], None, ""

    model_target = intent.get("target", "")
    target = zero_ad or (model_target if re.fullmatch(r"ad_\d+", model_target) and model_target in question else None)
    selected = next((pair for pair in legal_pairs if pair[0] == target), None)
    if zero_ad:
        selected = next((pair for pair, item in by_pair.items()
                         if pair[0] == zero_ad and item["eligible"] and item["qualifying_outcomes"] == 0), selected)
    if not selected and legal_pairs:
        selected = legal_pairs[0]
    if not selected and not observations:
        selected = next((pair for pair, item in by_pair.items() if item["eligible"]), None)
    if not selected:
        return [], [], None, "Defer the placement-specific creative test until the required asset cue can be verified." if debate else ""

    ad_id, scope = selected
    ad = next(row for row in performance["ads"] if row["ad_id"] == ad_id)
    delivery_ids = set(by_pair[selected]["delivery_ids"])
    segments = [row for row in performance["segments"] if row["delivery_id"] in delivery_ids]
    observed = observations.get(selected) or reader.inspect(ad, segments)
    frame = max(observed["frames"], key=lambda item: item.get("cta_clicks", 0) or 0, default=None)
    note = by_pair[selected].get("clearance")
    reference = frame["reference"] if frame else (ad["ad_copy"] or ad["cta"] or ad_id)[:180]
    source_id = frame.get("segment_id", ad_id) if frame else ad_id
    citation = f"Catalog copy: {ad['ad_copy'] or '(unavailable)'}. CTA: {ad['cta'] or '(none listed)'}."
    if ad["media_path"]:
        citation += f" Inspected source asset {ad['media_path']}."
    if note:
        citation += " " + note["detail"]
    cite(ad_id, citation)
    if frame and source_id != ad_id:
        read_text = frame["observation"]["exact_visible_text"]
        cite(source_id, f"Sampled frame {frame['at']} in observed segment {frame['reference']}. "
             f"CTA clicks {frame.get('cta_clicks')}. {f'Readable text: {read_text}' if read_text else ''}")

    draft = (terms["draft_test"] or intent.get("change", "")).strip()
    generic = re.search(r"opening|opening shot|opener|earlier", question, re.I) and frame and "at" in frame
    text = frame["observation"]["exact_visible_text"] if frame else ""
    if generic and text:
        element = "opening scene"
        change = f"Test opening with the existing {reference} scene showing “{text}”."
    elif draft:
        element = "opening or message" if generic else "creative message"
        change = draft.rstrip(" .?") + "."
    elif note and note["status"] == "approved":
        element = "approved placement cue"
        change = "Keep the verified cue and the associated CTA. " + note["detail"]
    elif performance["peers"] and any(word in question.lower() for word in ("peer creative", "borrow", "idea")):
        peer = performance["peers"][0]
        element = "offer qualification"
        change = (
            f"Test explaining the client’s verified offer earlier. The peer copy reads “{peer['ad_copy']}”. "
            "Preserve the client’s own offer terms and CTA."
        )
    else:
        element = "first line of copy"
        outcome = request["success_event"].replace("_", " ")
        change = (f"Test leading with the concrete step needed for {outcome}. Keep the current offer and CTA."
                  if debate else "Keep the approved copy and CTA for this placement.")
    is_new = (
        intent["kind"] == "new" and not test_requested and not zero_ad and not observations
        and bool(re.search(r"\b(?:new|fresh) (?:ad|creative|concept)|\bfrom scratch\b", question, re.I))
    )
    if is_new:
        offer = ad["ad_copy"] or "Use the approved offer from the campaign brief."
        change = f"{change} Base the headline and body on the approved message “{offer}”. Use CTA “{ad['cta'] or 'the current placement action'}”."
    recommend = {"ad_variant_id": None if is_new else ad_id, "element": element,
                 "reference": reference, "proposed_change": change, "source_id": source_id}
    if frame and text:
        recommend["observed_media_text"] = text
    if not test_requested:
        return [recommend], [], observed, ""
    comparison = {
        "status": "proposed", "comparison_id": None, "arms": [f"Current {element}", "Single change to " + element],
        "varied": [element], "held_fixed": ["eligible audience", "placement", "offer", "destination", "CTA", "equal spend per arm"],
        "decision_rule": comparison_rule(request), **estimates,
    }
    if terms["draft_test"]:
        comparison["approval_status"] = "awaiting approval"
    if estimates.get("test_slots") and not estimates["selected_slot"]:
        comparison["feasibility_note"] = "No signed slot meets all constraints. Release test budget or extend the results deadline before reserving."
    return [recommend], [comparison], observed, ""


def requested_math(request, performance, by_pair, allocations):
    question = request["question"]
    if not allocations:
        return []
    booked = [(r["ad_variant_id"], r["scope"]["scope_id"]) for r in allocations]
    messages = []
    for pair in booked:
        data = by_pair[pair]
        count, spend = data["qualifying_outcomes"], data["measured_spend_usd"]
        numerator, denominator = data["secondary_numerator"], data["secondary_denominator"]
        rate = data["secondary"]
        label = f"{data['region']} {pair[0]}"
        if spend and re.search(r"per \$100|per hundred dollars", question, re.I):
            messages.append(f"{label} delivered {100 * count / spend:.2f} qualifying outcomes per $100 observed.")
        if denominator and re.search(r"percentage.point (?:gap|cushion)|how close", question, re.I):
            cushion = rate["limit"] - rate["value"] if rate["operator"] in ("<=", "<") else rate["value"] - rate["limit"]
            messages.append(f"{label} has {cushion:.2f} percentage points of room on the guardrail.")
        if denominator and re.search(r"(?:one additional|a second|one of the currently verified|one more)", question, re.I):
            new_numerator = numerator + (1 if rate["operator"] in ("<", "<=") else -1)
            if 0 <= new_numerator <= denominator:
                stressed = 100 * new_numerator / denominator
                passes = OPERATORS[rate["operator"]](stressed, rate["limit"])
                messages.append(f"One adverse event in the same {label} cohort yields "
                                f"{new_numerator}/{denominator} ({stressed:.2f}%) and {'passes' if passes else 'fails'} the guardrail.")
        if denominator and "largest number" in question.lower() and rate["operator"] in ("<=", "<"):
            allowed = (Decimal(str(rate["limit"])) * denominator / 100).to_integral_value(rounding=ROUND_FLOOR)
            if rate["operator"] == "<" and allowed * 100 == Decimal(str(rate["limit"])) * denominator:
                allowed -= 1
            messages.append(f"{label} can tolerate up to {allowed} events in {denominator} reviews.")
        if denominator and re.search(r"translate .*attendance rates|no.show counts into attendance", question, re.I):
            messages.append(f"{label} attendance was {denominator - numerator}/{denominator} ({100 * (denominator - numerator) / denominator:.2f}%).")
        if data["unit_contribution_usd"] is not None and re.search(r"one credited order .*reversed", question, re.I):
            messages.append(f"Reversing one qualifying {label} outcome would reduce observed contribution by "
                            f"${data['unit_contribution_usd']:.2f}.")
        if re.search(r"order starts|form.submission|install chart", question, re.I):
            for funnel in performance["funnels"]:
                if (funnel["delivery_id"] in data["delivery_ids"] and funnel["count"]
                    and re.search(r"start|submission|install", funnel["event"], re.I)):
                    messages.append(f"{label} recorded {funnel['count']} {funnel['event'].replace('_', ' ')} "
                                    f"at {funnel['report_id']}. It had {count} qualifying outcomes ({100 * count / funnel['count']:.2f}% of that count).")
                    break
    if re.search(r"combined historical|one cost.per.download figure|combined cohort", question, re.I) and len(booked) > 1:
        rows = [by_pair[pair] for pair in booked]
        total = sum(r["qualifying_outcomes"] for r in rows)
        spend = sum(r["measured_spend_usd"] for r in rows)
        if total:
            messages.append(f"The booked historical cohorts total {total} outcomes from ${spend:.2f} spend "
                            f"(${spend / total:.2f} per outcome).")
        denominator = sum(r["secondary_denominator"] or 0 for r in rows)
        numerator = sum(r["secondary_numerator"] or 0 for r in rows)
        if denominator:
            messages.append(f"The pooled guardrail is {numerator}/{denominator} ({100 * numerator / denominator:.2f}%).")
    return messages


def summarize_decision(request, performance, allocations, balance, by_pair, terms, metrics, deferred):
    picks = {(row["ad_variant_id"], row["scope"]["scope_id"]): row["allocation_usd"] for row in allocations}
    parts = []
    for pair, amount in picks.items():
        item = by_pair[pair]
        primary = item["primary"]
        units = f"${primary['value']:,.2f}" if primary["unit"] == "USD" else f"{primary['value']:g}"
        secondary = item["secondary"]
        parts.append(f"Book ${amount:,.2f} for {item['region'] or pair[1]} {pair[0]} "
                     f"({units} observed {primary['name'].replace('_', ' ')} and {secondary['value']:g}% "
                     f"{secondary['name'].replace('_', ' ')}).")
    for pair, item in by_pair.items():
        secondary = item["secondary"]
        region = item["region"] or pair[1]
        if pair in picks:
            continue
        if item.get("blocked_reason"):
            parts.append(f"{region} {pair[0]} is withheld. {item['blocked_reason']}")
        elif item["eligible"] and secondary["status"] == "pending" and item["settles_on"]:
            date = max(item["settles_on"])
            timing = ", after the decision deadline" if request["decision_deadline"] and date > request["decision_deadline"] else ""
            parts.append(f"{region} {pair[0]} is pending until {date}{timing}. Reconsider only if the guardrail clears.")
        elif item["eligible"] and secondary["meets_limit"] is False:
            parts.append(f"{region} {pair[0]} misses the {secondary['limit']:g}% guardrail at {secondary['value']:g}%.")
        elif item["eligible"] and item["ad_cap_usd"] == 0:
            parts.append(f"{region} {pair[0]} has zero new booking capacity.")
        elif item["eligible"] and item["qualifying_outcomes"] is not None and item["qualifying_outcomes"] < terms["minimum_outcomes"]:
            parts.append(f"{region} {pair[0]} has {item['qualifying_outcomes']} confirmed outcomes, below the {terms['minimum_outcomes']} required.")
    if terms["shared_ads"]:
        parts.append(f"The ${terms['shared_cap_usd']:,.2f} shared cap effective {terms['shared_cap_effective']} "
                     f"covers {', '.join(terms['shared_ads'])}.")
    if terms["indivisible"]:
        for row in metrics:
            estimate = row.get("projection")
            if estimate:
                worth = (f" and ${estimate['net_value_usd']:,.2f} net contribution"
                         if "net_value_usd" in estimate else "")
                parts.append(f"The ${estimate['spend_usd']:,.2f} {row['ad_variant_id']} quote projects "
                             f"{estimate['qualifying_outcomes']} whole outcomes{worth}.")
    parts.extend(assess_benchmark(request, performance))
    parts.extend(requested_math(request, performance, by_pair, allocations))
    if deferred:
        parts.append(deferred)
    if balance:
        if picks and all(
            item["ad_cap_usd"] is not None and picks.get(pair, 0) >= item["ad_cap_usd"]
            for pair, item in by_pair.items() if can_book(item, terms)
        ):
            parts.append(f"Leave ${balance:,.2f} unallocated because supported bookings reached their caps.")
        else:
            parts.append(f"Leave ${balance:,.2f} unallocated under the current evidence and booking limits.")
    return " ".join(parts)


def plan_case(request, store, intent_record, reader):
    brief = store.brief(request)
    performance = store.performance(request)
    by_pair = candidates(request, performance)
    terms = request_terms(request)
    observations = facts_by_variant(performance, reader)
    apply_clearances(by_pair, observations)
    rollout, balance = allocate(request, by_pair, terms)
    sources, cite = cite_sources(request, brief, performance)
    for (ad_id, _), observation in observations.items():
        cite(ad_id, f"Checked {observation['ad']['media_path'] or 'catalog copy'}, "
             f"CTA {observation['ad']['cta']}, and the served media evidence against {observation['limit_id']}.")
        for frame in observation["frames"]:
            if frame.get("segment_id"):
                cite(frame["segment_id"], f"Served segment {frame['reference']}. "
                     f"Readable text: {frame['observation']['exact_visible_text'] or '(none detected)'}.")
    comparisons = analyzed_tests(request, performance, cite)
    creative_recs, proposed, selected_creative, deferred = follow_up(
        request, performance, by_pair, rollout, intent_record["intent"], terms, balance, observations, reader, cite,
    )
    comparisons.extend(proposed)
    metrics = metric_rows(request, by_pair, rollout, terms)
    row = {
        "case_id": request["case_id"], "allocations_json": rollout, "unallocated_budget_usd": balance,
        "decision_metrics_json": metrics, "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons, "evidence_refs_json": list(sources.values()),
        "rationale": summarize_decision(request, performance, rollout, balance, by_pair, terms, metrics, deferred),
    }
    trace = {
        "request": request,
        "tools": [{"name": name, "result": result} for name, result in (
            ("retrieve_brief", brief), ("query_performance", performance),
            ("request_terms", terms), ("interpret_request", intent_record["intent"]),
            ("inspect_clearance", list(observations.values())), ("inspect_creative", selected_creative),
        )],
        "inference_batch": intent_record["batch"], "model_calls": intent_record["model_calls"],
        "decision": row,
    }
    return row, trace
