"""Aggregate OCR and judge measurements without including manuscript text."""

import unicodedata
from collections import Counter, defaultdict

from .book import BookError


def words(text: str) -> list[str]:
    return unicodedata.normalize("NFC", text).split()


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


def ocr_errors(reference: str, recognized: str) -> dict:
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        raise BookError("Install the evaluation extra to measure OCR error rates.") from None
    expected, actual = words(reference), words(recognized)
    chars, output = " ".join(expected), " ".join(actual)
    return {"character_edits": Levenshtein.distance(chars, output), "reference_characters": len(chars),
            "word_edits": Levenshtein.distance(expected, actual), "reference_words": len(expected)}


def error_rates(counts: dict) -> dict:
    return {**counts, "cer": ratio(counts.get("character_edits", 0), counts.get("reference_characters", 0)),
            "wer": ratio(counts.get("word_edits", 0), counts.get("reference_words", 0))}


def _matching(expected: list[dict], observed: list[dict], matches) -> dict[int, int]:
    candidates = [[index for index, actual in enumerate(observed) if matches(item, actual)] for item in expected]
    assigned = {}

    def assign(index, seen):
        for observed_index in candidates[index]:
            if observed_index in seen:
                continue
            seen.add(observed_index)
            if observed_index not in assigned or assign(assigned[observed_index], seen):
                assigned[observed_index] = index
                return True
        return False

    for index in range(len(expected)):
        assign(index, set())
    return assigned


def _locations_match(expected: list[dict], observed: list[dict]) -> bool:
    if len(expected) != len(observed):
        return False
    matched = _matching(expected, observed, lambda wanted, actual: all(
        actual.get(field) == value for field, value in wanted.items()))
    return len(matched) == len(expected)


def _exact(expected: dict, observed: dict) -> bool:
    has_location = bool(expected.get("locations") or "target" in expected)
    if "target" in expected:
        span = observed.get("target_range", {})
        if span.get("approximate", True) or [span.get("start"), span.get("end")] != expected["target"]:
            return False
    if "locations" in expected:
        locations = observed.get("locations", [])
        locations = [location for location in locations if location.get("contains_evidence", True)]
        if not _locations_match(expected["locations"], locations):
            return False
    return has_location


def _unit_scores(expected: list[dict], observed: list[dict], checked: bool, by_type):
    gold = Counter(item["category"] for item in expected)
    predictions = Counter(item["category"] for item in observed)
    exact = _matching(expected, observed, lambda wanted, actual:
                      wanted["category"] == actual["category"] and _exact(wanted, actual))
    for item in expected:
        by_type[item["category"]]["gold_with_location"] += bool(item.get("locations") or "target" in item)
    for index in exact.values():
        by_type[expected[index]["category"]]["exact_location_matches"] += 1
    for category in gold.keys() | predictions.keys():
        measure = by_type[category]
        matched = min(gold[category], predictions[category])
        measure["gold"] += gold[category]
        if checked:
            measure["checked_gold"] += gold[category]
        measure["true_positives"] += matched
        measure["false_negatives"] += gold[category] - matched
        measure["false_positives"] += predictions[category] - matched


def _accuracy(counts: Counter) -> dict:
    true, false, missed = (counts[key] for key in ("true_positives", "false_positives", "false_negatives"))
    return {"gold": counts["gold"], "checked_gold": counts["checked_gold"],
            "gold_coverage": ratio(counts["checked_gold"], counts["gold"]),
            "true_positives": true, "false_positives": false, "false_negatives": missed,
            "precision": ratio(true, true + false), "recall": ratio(true, true + missed),
            "gold_with_location": counts["gold_with_location"],
            "exact_location_matches": counts["exact_location_matches"],
            "exact_location_recall": ratio(counts["exact_location_matches"], counts["gold_with_location"])}


def judge_scores(gold: dict, findings: dict, statuses: dict) -> dict:
    totals = Counter()
    by_type = defaultdict(Counter)
    for identifier, expected in gold.items():
        state = statuses.get(identifier, "missing")
        totals[state] += 1
        checked = state in {"verified", "flagged"}
        observed = findings.get(identifier, []) if checked else []
        _unit_scores(expected, observed, checked, by_type)
        if not expected:
            totals["clean_units"] += 1
            totals["checked_clean_units"] += checked
            totals["false_alarm_units"] += bool(observed)
    counts = Counter()
    for measure in by_type.values():
        counts.update(measure)
    checked = totals["verified"] + totals["flagged"]
    return {**_accuracy(counts), "annotated_units": len(gold), "checked_units": checked,
            "coverage": ratio(checked, len(gold)), "abstentions": len(gold) - checked,
            "status_counts": {state: totals[state] for state in
                              ("verified", "flagged", "uncertain", "unverified", "stale", "skipped", "missing")},
            "clean_units": totals["clean_units"], "checked_clean_units": totals["checked_clean_units"],
            "false_alarm_units": totals["false_alarm_units"],
            "false_alarm_rate": ratio(totals["false_alarm_units"], totals["checked_clean_units"]),
            "by_category": {key: _accuracy(measure) for key, measure in sorted(by_type.items())}}
