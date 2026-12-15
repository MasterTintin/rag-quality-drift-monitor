from pathlib import Path
import re
from typing import Literal
import yaml

from .normalize import normalize_thai_text

RefusalState = Literal["refusal", "hedged_answer", "answer"]

INLINE_BRACKET_CITE_RE = re.compile(r"\[\d+\]")


def load_refusal_config(config_path: Path) -> tuple[list[str], list[str]]:
    if not config_path.exists():
        return (
            ["ไม่พบข้อมูลที่เกี่ยวข้องในเอกสารที่มี", "ไม่พบข้อมูล", "ไม่อยู่ในขอบเขต", "ไม่สามารถให้คำแนะนำ"],
            ["ขึ้นอยู่กับ", "เว้นแต่"],
        )
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return data.get("refusal_phrases", []), data.get("hedge_markers", [])


def has_citation_reference(
    normalized_text: str,
    prefixes: list[str],
    *,
    num_retrieved: int | None = None,
) -> bool:
    if not normalized_text:
        return False

    if prefixes:
        escaped = "|".join(re.escape(p.rstrip(".")) for p in prefixes)
        sec_pattern = re.compile(rf"({escaped})\.\d+/\d{{4}}")
        if sec_pattern.search(normalized_text):
            return True

    bracket_matches = INLINE_BRACKET_CITE_RE.findall(normalized_text)
    if bracket_matches:
        if num_retrieved is None:
            return True
        valid_indices = [
            int(m.strip("[]"))
            for m in bracket_matches
            if 1 <= int(m.strip("[]")) <= num_retrieved
        ]
        return len(valid_indices) > 0

    return False


def detect_refusal_state(
    answer: str,
    *,
    prefixes: list[str],
    refusal_phrases: list[str],
    hedge_markers: list[str],
    num_retrieved: int | None = None,
) -> RefusalState:
    clean = normalize_thai_text(answer, strip_all_whitespace=False)
    if not clean:
        return "refusal"

    has_cite = has_citation_reference(clean, prefixes, num_retrieved=num_retrieved)
    has_refusal_phrase = any(
        normalize_thai_text(phrase, strip_all_whitespace=False) in clean
        for phrase in refusal_phrases
    )
    has_hedge = any(
        normalize_thai_text(marker, strip_all_whitespace=False) in clean
        for marker in hedge_markers
    )

    if has_cite and has_hedge and not has_refusal_phrase:
        return "hedged_answer"

    if not has_cite and has_refusal_phrase:
        return "refusal"

    return "answer"