import re
import unicodedata

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

TONE_BEFORE_UPPER_VOWEL_RE = re.compile(r"([\u0E48-\u0E4B])([\u0E31\u0E34-\u0E37\u0E47])")


def normalize_thai_text(text: str, *, strip_all_whitespace: bool = False) -> str:
    if not text:
        return ""
    # 1. NFC + Thai-specific fix-ups
    out = unicodedata.normalize("NFC", text)
    out = out.replace("\u0e4d\u0e32", "\u0e33")
    out = TONE_BEFORE_UPPER_VOWEL_RE.sub(r"\2\1", out)

    # 2. Strip zero-width characters
    out = ZERO_WIDTH_RE.sub("", out)

    # 3. Thai digits -> ASCII
    out = out.translate(THAI_DIGITS)

    # 4. Whitespace handling
    if strip_all_whitespace:
        out = re.sub(r"\s+", "", out)
    else:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def canonicalize_citations(text: str, prefixes: list[str]) -> str:
    """แปลงรูปแบบเช่น 'ทจ. 39/2564' ให้เป็น 'ทจ.39/2564' แบบมาตรฐาน"""
    out = normalize_thai_text(text, strip_all_whitespace=False)
    if not prefixes:
        return out
    escaped = "|".join(re.escape(p.rstrip(".")) for p in prefixes)
    pattern = re.compile(rf"({escaped})\.\s*(\d+)\s*/\s*(\d{{4}})")
    return pattern.sub(r"\1.\2/\3", out)


def year_variants(pattern: str) -> list[str]:
    """
    ขยาย pattern ที่เป็นปี พ.ศ. (25xx) <-> ค.ศ. (20xx) เฉพาะเมื่อมีบริบทบ่งชี้ว่าเป็นปี
    (เช่น พ.ศ., ปี, หรือหลังเครื่องหมาย / ในรหัสประกาศ)
    """
    variants = {pattern}

    def _swap_be_to_ce(match: re.Match) -> str:
        prefix, year_str = match.group(1), match.group(2)
        ce_year = int(year_str) - 543
        return f"{prefix}{ce_year}"

    def _swap_ce_to_be(match: re.Match) -> str:
        prefix, year_str = match.group(1), match.group(2)
        be_year = int(year_str) + 543
        return f"{prefix}{be_year}"

    be_anchored = re.compile(r"(พ\.ศ\.\s*|ปี\s*|/)(25\d{2})\b")
    ce_anchored = re.compile(r"(ค\.ศ\.\s*|ปี\s*|/)(20\d{2})\b")

    if be_anchored.search(pattern):
        variants.add(be_anchored.sub(_swap_be_to_ce, pattern))
    if ce_anchored.search(pattern):
        variants.add(ce_anchored.sub(_swap_ce_to_be, pattern))

    return list(variants)