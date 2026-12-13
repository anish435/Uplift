"""Retrieve and calculate request-scoped evidence from the supplied files."""

import csv
import operator
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from rules import signed_contribution


ROOT = Path(__file__).resolve().parents[1]
TABLES = (
    "case_scopes", "delivery_report", "ads", "outcome_reports",
    "secondary_reports", "ad_limits", "ab_tests", "video_segment_metrics",
)
OPERATORS = {"<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def template_fields(dataset):
    with (dataset / "output.csv").open(encoding="utf-8-sig", newline="") as source:
        return next(csv.reader(source))


class EvidenceStore:
    def __init__(self, dataset):
        self.dataset = dataset.resolve()
        self.briefs = {}
        for path in sorted((self.dataset / "campaign_briefs").glob("*.md")):
            brief = path.read_text(encoding="utf-8")
            for line in brief.splitlines():
                if "Campaign ID" in line:
                    campaign_id = line.split("`")[1]
                    self.briefs[campaign_id] = {"id": path.name, "text": brief}
                    break

    def brief(self, request):
        return self.briefs[request["campaign_id"]]

    def performance(self, request):
        case_id, campaign, cutoff, outcome, secondary = (
            request[key] for key in ("case_id", "campaign_id", "as_of", "success_event", "secondary_metric")
        )
        with closing(sqlite3.connect(":memory:", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            for table in TABLES:
                uri = (self.dataset / f"{table}.sqlite").as_uri() + "?mode=ro"
                connection.execute(f"ATTACH DATABASE ? AS {table}", (uri,))

            def query(sql, *params):
                return [dict(row) for row in connection.execute(sql, params)]

            scopes = query("SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id", case_id)
            deliveries = query(
                """SELECT d.* FROM delivery_report d
                   JOIN case_scopes s USING (scope_id) JOIN ads a USING (ad_id)
                   WHERE s.case_id=? AND a.campaign_id=? AND a.ad_source='campaign'
                     AND d.delivery_date<=? ORDER BY d.delivery_id""",
                case_id, campaign, cutoff,
            )
            explicit_ids = set(re.findall(r"\bdelivery_\d+\b", request["question"], re.I))
            peer_requested = bool(re.search(r"\b(?:peer|benchmark|competitor)\b", request["question"], re.I))
            peers = []
            if explicit_ids or peer_requested:
                peers = query(
                    """SELECT d.*, a.ad_copy, a.cta, a.media_path, a.brand,
                              s.country, s.region, s.audience, s.platform, s.channel, s.language
                       FROM delivery_report d JOIN case_scopes s USING (scope_id) JOIN ads a USING (ad_id)
                       WHERE a.campaign_id=? AND a.ad_source='peer' AND d.delivery_date<=?
                       ORDER BY d.delivery_date DESC, d.delivery_id""",
                    campaign, cutoff,
                )
                peers = ([d for d in peers if d["delivery_id"] in explicit_ids] if explicit_ids else peers[:2])
            delivery_ids = [delivery["delivery_id"] for delivery in deliveries + peers]
            slots = ",".join("?" for _ in delivery_ids)
            outcomes = query(
                f"""SELECT * FROM outcome_reports WHERE delivery_id IN ({slots})
                    AND event=? AND stage='outcome' AND reported_on<=? ORDER BY reported_on, report_id""",
                *delivery_ids, outcome, cutoff,
            )
            secondaries = query(
                f"""SELECT * FROM secondary_reports WHERE delivery_id IN ({slots})
                    AND metric=? AND reported_on<=? ORDER BY reported_on, report_id""",
                *delivery_ids, secondary, cutoff,
            )
            funnels = query(
                f"""SELECT * FROM outcome_reports WHERE delivery_id IN ({slots})
                    AND stage='funnel' AND reported_on<=? ORDER BY reported_on, report_id""",
                *delivery_ids, cutoff,
            )
            limits = query(
                """SELECT l.* FROM ad_limits l JOIN case_scopes s USING (scope_id)
                   WHERE s.case_id=? AND l.reported_on<=? AND l.effective_on<=?
                   ORDER BY l.effective_on, l.reported_on, l.limit_id""",
                case_id, cutoff, cutoff,
            )
            comparisons = query(
                f"""SELECT * FROM ab_tests WHERE delivery_id IN ({slots}) AND reported_on<=?
                    ORDER BY comparison_id, arm_id, delivery_id""",
                *delivery_ids, cutoff,
            )
            segments = query(
                f"""SELECT * FROM video_segment_metrics WHERE delivery_id IN ({slots}) AND reported_on<=?
                    ORDER BY reported_on, segment_report_id""",
                *delivery_ids, cutoff,
            )
            ads = query(
                "SELECT * FROM ads WHERE campaign_id=? AND ad_source='campaign' ORDER BY ad_id",
                campaign,
            )

        by_delivery = {delivery["delivery_id"]: delivery for delivery in deliveries + peers}
        for name, reports in (("outcome", outcomes), ("secondary", secondaries)):
            latest = {report["delivery_id"]: report for report in reports}
            for delivery_id, delivery in by_delivery.items():
                delivery[name] = latest.get(delivery_id)
        latest_segments = {
            (segment["delivery_id"], segment["segment_start_ms"], segment["segment_end_ms"]): segment
            for segment in segments
        }
        return {
            "scopes": scopes, "deliveries": deliveries, "ads": ads,
            "limits": list({(r["ad_id"], r["scope_id"]): r for r in limits}.values()),
            "comparisons": comparisons, "segments": list(latest_segments.values()),
            "peers": peers, "funnels": list({
                (report["delivery_id"], report["event"]): report for report in funnels
            }.values()),
            "requested_delivery_ids": sorted(explicit_ids),
        }


def report_status(reports, value_column, denominator_column=None):
    measured = [
        report for report in reports
        if report and report[value_column] is not None
        and (not denominator_column or report[denominator_column] > 0)
    ]
    if measured and len(measured) == len(reports):
        status = "confirmed"
    elif measured:
        status = "partial_window"
    elif any(report and report["settles_on"] for report in reports):
        status = "pending"
    else:
        status = "unavailable"
    return measured, status


def summarize(request, deliveries, signed_value=None):
    objective = request["objective"]
    outcome, primary_status = report_status([d["outcome"] for d in deliveries], "count")
    outcome_ids = {report["delivery_id"] for report in outcome}
    spend = round(sum(d["spend_usd"] for d in deliveries), 2)
    measured_spend = round(sum(d["spend_usd"] for d in deliveries if d["delivery_id"] in outcome_ids), 2)
    count = sum(report["count"] for report in outcome) if outcome else None
    cost = measured_spend / count if count else None
    unit_contribution = None
    if objective == "cost_per_outcome":
        primary_value, unit = cost, "USD"
    elif objective == "max_confirmed_outcomes":
        primary_value, unit = count, "count"
    elif objective == "net_value":
        value = signed_value if signed_value is not None else request.get("outcome_value_usd")
        incentive = request.get("incentive_cost_usd")
        if value not in (None, ""):
            unit_contribution = Decimal(str(value)) - Decimal(str(incentive or 0))
        primary_value = (
            float(count * unit_contribution - Decimal(str(measured_spend)))
            if unit_contribution is not None and count is not None else None
        )
        unit = "USD"
    else:
        raise ValueError(f"Unsupported objective: {objective}")
    if primary_value is None and primary_status == "confirmed":
        primary_status = "unavailable"
    secondary, secondary_status = report_status(
        [d["secondary"] for d in deliveries], "numerator", "denominator"
    )
    numerator = sum(report["numerator"] for report in secondary) if secondary else None
    denominator = sum(report["denominator"] for report in secondary) if secondary else None
    rate = 100 * numerator / denominator if denominator else None
    op, limit = request["secondary_operator"], float(request["secondary_limit_pct"])
    return {
        "primary": {
            "name": objective, "value": round(primary_value, 4) if primary_value is not None else None,
            "unit": unit, "status": primary_status,
        },
        "secondary": {
            "name": request["secondary_metric"], "value": round(rate, 4) if rate is not None else None,
            "unit": "percent", "status": secondary_status, "operator": op, "limit": limit,
            "meets_limit": OPERATORS[op](rate, limit) if secondary_status == "confirmed" else None,
        },
        "spend_usd": spend, "measured_spend_usd": measured_spend, "qualifying_outcomes": count,
        "secondary_numerator": numerator, "secondary_denominator": denominator,
        "cost_per_outcome": cost,
        "unit_contribution_usd": float(unit_contribution) if unit_contribution is not None else None,
        "settles_on": sorted({r["settles_on"] for d in deliveries for r in (d["outcome"], d["secondary"])
                              if r and r["settles_on"]}),
    }


def candidates(request, performance):
    groups = defaultdict(list)
    scopes = {scope["scope_id"]: scope for scope in performance["scopes"]}
    limits = {(row["ad_id"], row["scope_id"]): row for row in performance["limits"]}
    for delivery in performance["deliveries"]:
        groups[delivery["ad_id"], delivery["scope_id"]].append(delivery)
    results = {}
    for (ad_id, scope_id), deliveries in sorted(groups.items()):
        limit = limits.get((ad_id, scope_id), {})
        metrics = summarize(request, deliveries, signed_contribution(request, limit, ad_id))
        scope = scopes[scope_id]
        caps = [scope["max_spend_usd"], limit.get("max_spend_usd")]
        capacity = limit.get("remaining_capacity")
        cost = metrics["cost_per_outcome"]
        if capacity is not None and (capacity == 0 or cost is not None):
            caps.append(capacity * (cost or 0))
        results[ad_id, scope_id] = {
            **metrics, "eligible": bool(scope["eligible"]), "region": scope["region"],
            "scope_cap_usd": scope["max_spend_usd"],
            "ad_cap_usd": min((cap for cap in caps if cap is not None), default=None),
            "delivery_ids": [delivery["delivery_id"] for delivery in deliveries],
            "limit_id": limit.get("limit_id"), "limit_reason": limit.get("reason", ""),
            "quote_usd": limit.get("max_spend_usd"),
        }
    return results


def comparison_arms(request, performance):
    groups = defaultdict(lambda: defaultdict(list))
    deliveries = {d["delivery_id"]: d for d in performance["deliveries"] + performance.get("peers", [])}
    limits = {(row["ad_id"], row["scope_id"]): row for row in performance["limits"]}
    for row in performance["comparisons"]:
        groups[row["comparison_id"]][row["arm_id"]].append(deliveries[row["delivery_id"]])
    return {
        comparison_id: [
            {"arm_id": arm_id, "delivery_ids": [delivery["delivery_id"] for delivery in arm_deliveries],
             **summarize(request, arm_deliveries, signed_contribution(
                 request, limits.get((arm_deliveries[0]["ad_id"], arm_deliveries[0]["scope_id"]), {}),
                 arm_deliveries[0]["ad_id"],
             ))}
            for arm_id, arm_deliveries in arms.items()
        ]
        for comparison_id, arms in groups.items() if len(arms) >= 2
    }
