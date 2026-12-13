"""Read documentary booking terms and apply exact budget and forecast arithmetic."""

import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_DOWN
from math import ceil


MONEY_PATTERN = r"\$([\d,]+(?:\.\d{1,2})?)"
AD_PATTERN = r"ad_\d+"


def usd(value):
    return Decimal(str(value).replace(",", "")).quantize(Decimal(".01"), rounding=ROUND_DOWN)


def request_terms(request):
    question = request["question"]
    minimum = re.search(r"(?:require|at least)\s+(?:at least\s+)?(\d+)\s+confirmed outcomes", question, re.I)
    cohort_zero = re.search(r"(ad_\d+) only if the current cohort has a settled count of zero", question, re.I)
    group = re.search(r"shared cap covers (.*?) together", question, re.I)
    dated_caps = [
        (effective, usd(amount)) for effective, amount in re.findall(
            r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) " + MONEY_PATTERN, question, re.I
        ) if effective <= request["as_of"]
    ]
    priced_arm = re.search(MONEY_PATTERN + r"(?: of media)?[ -](?:for )?(?:each|per)[ -]arm", question, re.I)
    fee = re.search(MONEY_PATTERN + r" setup fee", question, re.I)
    cap = max(dated_caps, default=None)
    draft = re.search(r"draft creative question is [‘“\"](.+?)[’”\"]", question, re.I)
    return {
        "minimum_outcomes": int(minimum[1]) if minimum else 1,
        "zero_test_ad": cohort_zero[1] if cohort_zero else None,
        "shared_ads": sorted(set(re.findall(AD_PATTERN, group[1]))) if group and cap else [],
        "shared_cap_usd": float(cap[1]) if cap else None,
        "shared_cap_effective": cap[0] if cap else None,
        "indivisible": bool(re.search(r"full-budget alternatives|no partial blocks|at most one complete block", question, re.I)),
        "test_media_per_arm_usd": float(usd(priced_arm[1])) if priced_arm else None,
        "test_setup_usd": float(usd(fee[1])) if fee else 0.0,
        "draft_test": draft[1] if draft else None,
    }


def signed_contribution(request, limit, ad_id):
    phrase = re.search(r"contribution is " + MONEY_PATTERN + r" per qualifying", limit.get("reason", ""), re.I)
    if phrase:
        return float(usd(phrase[1]))
    signed = re.search(
        r"signed contribution terms published and effective on (\d{4}-\d{2}-\d{2}) are ([^.]+(?:\.\d+[^.]*)*)",
        request["question"], re.I,
    )
    if signed and signed[1] <= request["as_of"]:
        for amount, term_ad in re.findall(MONEY_PATTERN + r"(?: per qualifying \w+)? for (" + AD_PATTERN + ")", signed[2], re.I):
            if term_ad == ad_id:
                return float(usd(amount))
    return None


def project(candidate, amount):
    historical_spend = usd(candidate["measured_spend_usd"])
    historical_count = candidate["qualifying_outcomes"]
    if not historical_spend or historical_count is None:
        return None
    return int(usd(amount) * historical_count / historical_spend)


def projection(candidate, price, net_value):
    units = project(candidate, price)
    if units is None:
        return None
    result = {"spend_usd": float(usd(price)), "qualifying_outcomes": units, "status": "projected"}
    contribution = candidate.get("unit_contribution_usd")
    if net_value and contribution is not None:
        result["net_value_usd"] = float(usd(contribution) * units - usd(price))
    return result


def can_book(candidate, rules):
    return (
        candidate["eligible"] and candidate["primary"]["status"] == "confirmed"
        and candidate["qualifying_outcomes"] is not None
        and candidate["qualifying_outcomes"] >= rules["minimum_outcomes"]
        and candidate["secondary"]["meets_limit"] is True
        and (candidate["ad_cap_usd"] is None or candidate["ad_cap_usd"] > 0)
        and candidate.get("blocked_reason") is None
        and (candidate["primary"]["name"] != "net_value" or (candidate["primary"]["value"] or 0) > 0)
    )


def allocate(request, candidates, terms):
    """Allocate the next dollar by confirmed marginal yield, or choose one quoted block."""
    limit = usd(request["budget_usd"])
    left = limit
    shared = set(terms["shared_ads"])
    group_left = usd(terms["shared_cap_usd"]) if shared else limit
    scope_spend = defaultdict(Decimal)
    bookings = []
    net = request["objective"] == "net_value"
    ranked = []
    for pair, candidate in candidates.items():
        if not can_book(candidate, terms):
            continue
        observed = candidate["measured_spend_usd"]
        marginal = (
            candidate["primary"]["value"] / observed if net and observed
            else candidate["qualifying_outcomes"] / observed if observed else 0
        )
        if terms["indivisible"]:
            quote = candidate["quote_usd"]
            if quote is None or quote > limit:
                continue
            projected = projection(candidate, quote, net)
            if not projected or not projected.get("net_value_usd" if net else "qualifying_outcomes", 0) > 0:
                continue
            marginal = projected["net_value_usd" if net else "qualifying_outcomes"]
        ranked.append((-marginal, -candidate["qualifying_outcomes"], pair))
    for _, _, pair in sorted(ranked):
        if not left:
            break
        ad_id, scope_id = pair
        candidate = candidates[pair]
        scope_cap = candidate["scope_cap_usd"]
        ad_cap = candidate["ad_cap_usd"]
        scope_room = usd(scope_cap) - scope_spend[scope_id] if scope_cap is not None else limit
        max_spend = min(left, scope_room, usd(ad_cap) if ad_cap is not None else limit,
                        group_left if ad_id in shared else limit)
        if terms["indivisible"]:
            amount = usd(candidate["quote_usd"])
            if amount > max_spend:
                continue
        else:
            amount = max_spend
        if amount <= 0:
            continue
        booking = {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": float(amount)}
        bookings.append(booking)
        left -= amount
        scope_spend[scope_id] += amount
        if ad_id in shared:
            group_left -= amount
        if terms["indivisible"]:
            break
    return bookings, float(left)


def test_inventory(limits, request, balance):
    """Read described slot prices, capacity and full-day review terms from signed limits."""
    for record in limits:
        note = record["reason"]
        if not re.search(r"per arm per day", note, re.I):
            continue
        lag = re.search(r"allow (\d+|one|two|three|four|five) more days?", note, re.I)
        start = date.fromisoformat(request["as_of"])
        deadline = date.fromisoformat(request["decision_deadline"])
        days = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        review_days = (int(lag[1]) if lag[1].isdigit() else days[lag[1].lower()]) if lag else None
        slots = []
        for name, cost, description in re.findall(r"([A-Za-z]+) costs " + MONEY_PATTERN + r" total, ([^.]+)", note, re.I):
            minimum = re.search(r"needs (\d+)(?: assigned users)? per arm", description, re.I)
            rate = re.search(r"(\d+) per arm per day", description, re.I)
            stock = re.search(r"(\d+) (?:available|approved unique users) per arm", description, re.I)
            if not (minimum and rate and stock and review_days is not None):
                continue
            min_users, per_day, capacity = int(minimum[1]), int(rate[1]), int(stock[1])
            delivery_days = ceil(min_users / per_day)
            settles = start + timedelta(days=delivery_days + review_days)
            max_users = min(capacity, max(0, (deadline - start).days - review_days) * per_day)
            slots.append({
                "slot": name, "estimated_cost_usd": float(usd(cost)), "minimum_per_arm": min_users,
                "capacity_per_arm": capacity, "maximum_per_arm_by_deadline": max_users,
                "delivery_days": delivery_days, "review_days": review_days,
                "earliest_settled_date": settles.isoformat(), "fits_inventory": capacity >= min_users,
                "fits_budget": usd(cost) <= usd(balance), "fits_deadline": settles <= deadline,
            })
        if slots:
            return record["limit_id"], slots
    return None, []
