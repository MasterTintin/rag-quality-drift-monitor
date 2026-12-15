import re
from dataclasses import dataclass, field

from ..contracts import Assertion, GoldenItem, LogRecord
from ..normalize import canonicalize_citations, normalize_thai_text, year_variants
from ..refusal import RefusalState, detect_refusal_state, has_citation_reference


@dataclass
class ItemEvalResult:
    item_id: str
    stratum: str
    refusal_state: RefusalState
    passed: bool
    reasons: list[str] = field(default_factory=list)


def _match_assertion(assertion: Assertion, raw_answer: str, prefixes: list[str]) -> bool:
    canon_answer = canonicalize_citations(raw_answer, prefixes)
    compact_answer = normalize_thai_text(canon_answer, strip_all_whitespace=True)
    variants = year_variants(assertion.pattern)

    for variant in variants:
        compact_variant = normalize_thai_text(variant, strip_all_whitespace=True)
        if assertion.kind == "substring":
            if compact_variant and compact_variant in compact_answer:
                return True
        elif assertion.kind == "regex":
            if re.search(variant, canon_answer) or re.search(compact_variant, compact_answer):
                return True
    return False


def evaluate_golden_item(
    item: GoldenItem,
    record: LogRecord,
    *,
    prefixes: list[str],
    refusal_phrases: list[str],
    hedge_markers: list[str],
) -> ItemEvalResult:
    reasons: list[str] = []
    num_retrieved = len(record.retrieved)

    state = detect_refusal_state(
        record.answer,
        prefixes=prefixes,
        refusal_phrases=refusal_phrases,
        hedge_markers=hedge_markers,
        num_retrieved=num_retrieved,
    )

    # 1. ตรวจ expected_behavior
    if item.expected_behavior == "refuse":
        if state != "refusal":
            reasons.append(f"trap_not_refused: expected refusal, got {state}")
    else:
        if state == "refusal":
            reasons.append("unexpected_refusal_on_answerable_item")

    # 2. ตรวจ must_not_claim 
    for assertion in item.must_not_claim:
        if _match_assertion(assertion, record.answer, prefixes):
            reasons.append(f"must_not_claim_hit: {assertion.description or assertion.pattern}")

    # 3. เฉพาะ stratum ที่ไม่ใช่ trap
    if item.stratum != "trap":
        canon_answer = canonicalize_citations(record.answer, prefixes)
        if not has_citation_reference(canon_answer, prefixes, num_retrieved=num_retrieved):
            reasons.append("missing_or_invalid_citation")

        for assertion in item.must_include:
            if not _match_assertion(assertion, record.answer, prefixes):
                reasons.append(f"must_include_miss: {assertion.description or assertion.pattern}")

    return ItemEvalResult(
        item_id=item.id,
        stratum=item.stratum,
        refusal_state=state,
        passed=len(reasons) == 0,
        reasons=reasons,
    )