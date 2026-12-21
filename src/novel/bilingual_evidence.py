"""Validate bilingual findings against exact manuscript strings and scan spans."""

from .ocr_evidence import digest, text_hash
from .ocr_judge import JudgeError

CATEGORIES = frozenset({"negation", "omission", "addition", "tense", "speaker", "pronoun", "name", "kinship", "quantity",
                        "idiom", "tone", "structure", "style", "source_suspect", "other"})


def _range(text: str, quote: str | None, start=None, end=None, *, insertion: bool = False) -> dict:
    if start is not None or end is not None:
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(text) or
                (start == end and not insertion) or not isinstance(quote, str) or text[start:end] != quote):
            raise JudgeError("invalid_bilingual_evidence_offsets")
        return {"start": start, "end": end, "quote": quote, "approximate": False}
    if quote is None or quote == "" and insertion:
        return {"start": 0, "end": len(text), "quote": text, "approximate": True}
    if not isinstance(quote, str) or not quote:
        raise JudgeError("invalid_bilingual_evidence_quote")
    first = text.find(quote)
    if first < 0:
        raise JudgeError("bilingual_evidence_quote_not_found")
    if text.find(quote, first + 1) >= 0:
        return {"start": 0, "end": len(text), "quote": text, "approximate": True}
    return {"start": first, "end": first + len(quote), "quote": quote, "approximate": False}


def _locations(source: dict, evidence: dict) -> list[dict]:
    locations = []
    for span in source.get("source_spans", []):
        left = max(evidence["start"], span["segment_start"])
        right = min(evidence["end"], span["segment_end"])
        supports = left < right
        locations.append({**span, "contains_evidence": supports,
                          "evidence_start": left if supports else None, "evidence_end": right if supports else None})
    return locations


def structural_issue(source: dict | None, target: dict | None, category: str, evidence: str, signature: str) -> dict:
    identifier = (source or target)["id"]
    bengali = source["text"] if source else ""
    english = (target or {}).get("english") or ""
    found = {"start": 0, "end": len(bengali), "quote": bengali, "approximate": True}
    return {"id": digest([identifier, category])[:20], "subject": digest([signature, category]), "passage_id": identifier,
            "category": category, "severity": "high", "evidence": evidence, "source_range": found,
            "target_range": _range(english, None), "replacement": None,
            "locations": _locations(source, found) if source else [], "page_ids": (source or {}).get("page_ids", []),
            "bengali": bengali, "english": english, "judge": None, "ocr_request": False}


def validate_verdict(result: dict, source: dict, target: dict, signature: str, judge: dict) -> tuple[str, list[dict]]:
    passage_id = source["id"]
    if not isinstance(result, dict) or result.get("id") != passage_id:
        raise JudgeError("wrong_bilingual_passage_id")
    verdict, findings = result.get("verdict"), result.get("findings")
    if (verdict not in ("pass", "flag", "uncertain") or not isinstance(findings, list) or len(findings) > 20 or
            (verdict == "pass" and findings) or (verdict == "flag" and not findings)):
        raise JudgeError("invalid_bilingual_verdict")
    english = target["english"]
    issues = []
    for row in findings:
        if not isinstance(row, dict):
            raise JudgeError("invalid_bilingual_finding")
        category, severity = row.get("category"), row.get("severity")
        evidence, replacement = row.get("evidence"), row.get("replacement")
        if (category not in tuple(CATEGORIES) or severity not in ("low", "medium", "high") or
                not isinstance(evidence, str) or not 0 < len(evidence.strip()) <= 1000 or
                (replacement is not None and (not isinstance(replacement, str) or len(replacement) > 1000))):
            raise JudgeError("invalid_bilingual_finding")
        src = _range(source["text"], row.get("source_quote"), row.get("source_start"), row.get("source_end"))
        dst = _range(english, row.get("target_quote"), row.get("target_start"), row.get("target_end"),
                     insertion=category == "omission")
        request = category == "source_suspect"
        if request or verdict == "uncertain" or dst["approximate"] or replacement == dst["quote"]:
            replacement = None
        key = digest([passage_id, category, src["start"], src["end"], dst["start"], dst["end"]])[:20]
        issues.append({"id": key, "subject": digest([signature, key, replacement]), "passage_id": passage_id,
                       "category": category, "severity": severity, "evidence": evidence, "source_range": src,
                       "target_range": dst, "replacement": replacement, "locations": _locations(source, src),
                       "page_ids": source["page_ids"], "bengali": source["text"], "english": english, "judge": judge,
                       "source_sha256": source["source_sha256"], "english_sha256": text_hash(english), "ocr_request": request})
    if any(issue["ocr_request"] for issue in issues):
        verdict = "uncertain"
        for issue in issues:
            issue["replacement"] = None
    return verdict, issues
