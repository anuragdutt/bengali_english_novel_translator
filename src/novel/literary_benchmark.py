"""Compare literary proposals against their unchanged, hash-bound baselines."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .book import BookError, book_lock, read_json, text_hash, write_json
from .layout import comparison_text

def _reference(path: Path) -> dict:
    try:
        ref = read_json(path)
    except ValueError:
        raise BookError("Invalid literary benchmark reference JSON.") from None
    if not isinstance(ref, dict) or ref.get("version") != 1 or not isinstance(ref.get("passages"), dict) or not ref["passages"]:
        raise BookError("A literary benchmark requires version 1 and a nonempty passages object.")
    for row in ref["passages"].values():
        if not isinstance(row, dict) or not isinstance(row.get("original_sha256"), str):
            raise BookError("Each literary reference needs the original English SHA-256.")
        checks = row.get("checks")
        if not isinstance(checks, list) or not checks:
            raise BookError("Every literary reference passage needs at least one criterion.")
        for check in checks:
            if not isinstance(check, dict) or check.get("category") not in ("glossary", "register", "fidelity", "fluency"):
                raise BookError("Invalid literary benchmark category.")
            for key in ("require_any", "forbid_any"):
                terms = check.get(key, [])
                if not isinstance(terms, list) or any(not isinstance(term, str) or not term.strip() for term in terms):
                    raise BookError("Literary benchmark phrases must be nonempty strings.")
            if not check.get("require_any") and not check.get("forbid_any"):
                raise BookError("A literary criterion needs required or prohibited phrases.")
    return ref["passages"]


def _normal(text: str) -> str:
    return comparison_text(text).casefold()


def _matches(text: str, phrases: list[str]) -> bool:
    return any(re.search(r"(?<!\w)" + re.escape(_normal(phrase)) + r"(?!\w)", text) for phrase in phrases)


def _score(text: str, check: dict) -> bool:
    required = check.get("require_any", [])
    return (not required or _matches(text, required)) and not _matches(text, check.get("forbid_any", []))


def _variant(rows: list[dict], annotations: dict) -> dict:
    counts = defaultdict(Counter)
    passages = []
    for item in rows:
        identifier = item["passage_id"]
        reference = annotations.get(identifier)
        if not reference or reference["original_sha256"] != item["original_sha256"]:
            continue
        if item["status"] == "unverified":
            passages.append({"id": identifier, "status": "unverified"})
            continue
        original = _normal(item["original"])
        revised = _normal(item.get("revised") or item["original"])
        scores = []
        for check in reference["checks"]:
            category = check["category"]
            before, after = _score(original, check), _score(revised, check)
            counts[category].update({"criteria": 1, "original_passed": int(before), "revised_passed": int(after),
                                     "improvements": int(after and not before), "regressions": int(before and not after)})
            scores.append({"category": category, "original": before, "revised": after})
        passages.append({"id": identifier, "status": item["status"], "criteria": scores})
    totals = Counter()
    for measures in counts.values():
        totals.update(measures)
    provenance = rows[0]["author"]
    return {"model_id": provenance["model_id"], "revision": provenance["revision"],
            "prompt_version": provenance["prompt_version"], "max_new_tokens": provenance["max_new_tokens"],
            "modes": rows[0]["modes"], "matched_references": len(passages),
            "evaluated": sum(row["status"] != "unverified" for row in passages),
            "unverified": sum(row["status"] == "unverified" for row in passages),
            "totals": dict(totals), "by_category": {key: dict(value) for key, value in sorted(counts.items())},
            "passages": passages}


def benchmark_refinements(root: Path, reference: Path) -> int:
    annotations = _reference(reference)
    with book_lock(root):
        try:
            with (root / "review" / "literary-proposals.jsonl").open(encoding="utf-8") as stream:
                proposals = [json.loads(line) for line in stream if line.strip()]
        except FileNotFoundError:
            raise BookError("Generate literary proposals before benchmarking them.") from None
        except ValueError:
            raise BookError("Invalid literary proposal records. Refresh the literary review.") from None
        groups = defaultdict(dict)
        for row in proposals:
            identifier = row["passage_id"]
            annotation = annotations.get(identifier)
            if not annotation or annotation["original_sha256"] != row["original_sha256"]:
                continue
            if row["original_sha256"] != text_hash(row["original"]):
                raise BookError("A literary proposal does not match its recorded English hash.")
            provenance = row["author"]
            key = (provenance["model_id"], provenance["revision"], provenance["prompt_version"],
                   provenance["max_new_tokens"], row["modes"]["context"], row["modes"]["glossary"])
            groups[key][identifier] = row
        report = {"version": 1, "method": "hash-bound phrase criteria, casefolded NFC with collapsed whitespace",
                  "reference_passages": len(annotations),
                  "variants": [_variant(list(rows.values()), annotations) for _, rows in sorted(groups.items())]}
        output = root / "review" / "literary-evaluation.json"
        if reference == output:
            raise BookError("Use a reference file separate from the literary evaluation report.")
        write_json(output, report)
    print(f"Literary evaluation: {output}")
    for variant in report["variants"]:
        modes = variant["modes"]
        print(f"Context {modes['context']}, glossary {modes['glossary']} · "
              f"{variant['evaluated']}/{len(annotations)} passages evaluated, "
              f"{variant['totals'].get('improvements', 0)} improved criteria, "
              f"{variant['totals'].get('regressions', 0)} regressed criteria.")
    return int(not any(row["evaluated"] for row in report["variants"]))
